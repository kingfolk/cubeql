"""Opt-in saved-snapshot MCP lifecycle profiling; never encodes documents.

RSS is sampled summed per-process resident memory, not physical/private memory or
an exact peak. Pipeline request timing includes dispatch offsets and transport.
"""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time

import repository_collect as rc
import repository_eval as ev
import repository_mcp as mcp

CYCLES = 3
DISPATCH_GAP_S = .05


def process_table():
    result = subprocess.run(['ps','-axo','pid=,ppid=,rss='], capture_output=True,
                            text=True, timeout=2, check=True)
    return parse_process_table(result.stdout)


def parse_process_table(raw):
    result = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 3:
            raise ValueError('unexpected POSIX process table row')
        pid, parent, kib = map(int, fields)
        if pid <= 0 or parent < 0 or kib < 0 or pid in result:
            raise ValueError('invalid or duplicate process table row')
        result[pid] = {'pid':pid,'parent_pid':parent,'rss_bytes':kib*1024}
    return result


def tree_members(table, root_pid):
    if root_pid not in table:
        return []
    selected = {root_pid}
    while True:
        added = {pid for pid, row in table.items() if row['parent_pid'] in selected} - selected
        if not added:
            return [table[pid] for pid in sorted(selected)]
        selected.update(added)


class Sampler:
    def __init__(self, pid, interval_ms, limit_bytes):
        self.pid, self.interval_s, self.limit_bytes = pid, interval_ms/1000, limit_bytes
        self.started = time.monotonic()
        self.samples, self.error, self.exceeded = [], None, False
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def _run(self):
        try:
            while not self.stop_event.is_set():
                members = tree_members(process_table(), self.pid)
                total = sum(row['rss_bytes'] for row in members)
                self.samples.append({'elapsed_ms':(time.monotonic()-self.started)*1000,
                                     'members':members,'summed_rss_bytes':total})
                if total > self.limit_bytes:
                    self.exceeded = True
                    # Only terminate our own server. Session close reaps its private descendants.
                    try:
                        os.kill(self.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    return
                self.stop_event.wait(self.interval_s)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            self.error = str(error)
            try:
                os.kill(self.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=3)
        if self.thread.is_alive():
            raise ValueError('RSS sampler did not stop')
        return {'nominal_interval_ms':self.interval_s*1000,'rss_limit_bytes':self.limit_bytes,
                'samples':self.samples,'sampler_error':self.error,'budget_exceeded':self.exceeded,
                'max_sampled_summed_rss_bytes':max((s['summed_rss_bytes'] for s in self.samples),default=None)}


class PipelineSession(mcp.JSONLineSession):
    def pipeline(self, calls, gap_s=DISPATCH_GAP_S):
        """At most four tool calls, one bounded deadline, match replies by RPC ID."""
        if not isinstance(calls,list) or not 1 <= len(calls) <= 4:
            raise mcp.MCPError('pipeline requires one through four calls')
        if isinstance(gap_s,bool) or not isinstance(gap_s,(int,float)) or not math.isfinite(gap_s) or not 0 <= gap_s <= .1:
            raise mcp.MCPError('pipeline gap must be finite in 0..0.1 seconds')
        # Validate all payloads before dispatching any work or advancing IDs.
        prepared = []
        for i, (name, arguments) in enumerate(calls):
            if not isinstance(name,str) or not name or not isinstance(arguments,dict):
                raise mcp.MCPError('pipeline tool/arguments invalid')
            rid = self.next_id+i
            try:
                payload = (json.dumps({'jsonrpc':'2.0','id':rid,'method':'tools/call',
                                       'params':{'name':name,'arguments':arguments}},
                                      separators=(',',':'),allow_nan=False)+'\n').encode()
            except (TypeError,ValueError) as error:
                raise mcp.MCPError('pipeline arguments must be finite JSON') from error
            if len(payload)>mcp.FRAME_LIMIT:
                raise mcp.MCPError('pipeline frame exceeds bound')
            prepared.append((rid,name,payload))
        if not self._request_lock.acquire(timeout=self.timeout_s):
            self._poison('pipeline serialization deadline exceeded')
        try:
            if self.closed or self.poisoned:
                raise mcp.MCPError('MCP session closed or poisoned')
            # Allocate actual IDs only after obtaining the shared session lock.
            locked = []
            for i, (_, name, payload) in enumerate(prepared):
                message = json.loads(payload)
                rid = self.next_id+i
                message['id'] = rid
                encoded = (json.dumps(message,separators=(',',':'),allow_nan=False)+'\n').encode()
                if len(encoded)>mcp.FRAME_LIMIT:
                    raise mcp.MCPError('pipeline frame exceeds bound')
                locked.append((rid,name,encoded))
            prepared = locked
            started = time.monotonic(); deadline = started+self.timeout_s
            self.next_id += len(prepared)
            records = {}
            for i,(rid,name,payload) in enumerate(prepared):
                sent = time.monotonic()
                self._write(payload,deadline)
                records[rid]={'id':rid,'tool':name,'dispatch_offset_ms':(sent-started)*1000,
                              '_sent':sent}
                if i == 0 and gap_s:
                    time.sleep(gap_s)
            pending = set(records)
            while pending:
                message=self._next_message(deadline)
                if message.get('jsonrpc')!='2.0':
                    self._poison('pipeline response is not JSON-RPC 2.0')
                if 'method' in message and 'id' not in message:
                    continue
                rid=message.get('id')
                if type(rid) is not int or rid not in pending:
                    self._poison('unexpected or duplicate pipeline response ID')
                if ('result' in message)==('error' in message):
                    self._poison('pipeline response must contain result or error')
                record=records[rid]
                record['request_wall_ms']=(time.monotonic()-record.pop('_sent'))*1000
                record['response']=message
                self.records.append({'id':rid,'method':'tools/call','tool':record['tool'],
                                     'elapsed_ms':record['request_wall_ms'],'pipelined':True})
                pending.remove(rid)
            return [records[rid] for rid,_,_ in prepared]
        finally:
            self._request_lock.release()


def inputs(binary,repacker,snapshot,encoder_config):
    return {'mcp':rc._profile_fingerprints(binary,encoder_config,None),
            'repacker':rc._fingerprint_path(repacker),'snapshot_sha256':rc.sha256_file(snapshot),
            'producer_sha256':{Path(m.__file__).name:rc.sha256_file(m.__file__) for m in (rc,ev,mcp)},
            'runner_sha256':rc.sha256_file(__file__)}


def run(binary,repacker,snapshot,expected_sha256,output,encoder_config=None,text_only=False,
        timeout_s=180,interval_ms=50,rss_limit_bytes=6*1024**3,query='TriviallyUnrollable'):
    mcp._positive_timeout(timeout_s)
    for value,name in [(interval_ms,'interval_ms'),(rss_limit_bytes,'rss_limit_bytes')]:
        if type(value) is not int or value<=0:
            raise ValueError(name+' must be a positive integer')
    if not 10<=interval_ms<=1000:
        raise ValueError('sample interval must be 10..1000 ms')
    if not isinstance(expected_sha256,str) or not re.fullmatch('[0-9a-f]{64}',expected_sha256):
        raise ValueError('expected SHA-256 must be lowercase 64-digit hex')
    if not isinstance(query,str) or not query.strip() or len(query.encode())>8192:
        raise ValueError('query must be nonblank and within 8192 UTF-8 bytes')
    if type(text_only) is not bool or (text_only and encoder_config):
        raise ValueError('text-only cannot use an encoder config')
    if os.name!='posix':
        raise ValueError('POSIX process visibility is required')
    process_table() # Reject unavailable process visibility before launch/output creation.
    binary,repacker,snapshot=[Path(p).resolve(strict=True) for p in (binary,repacker,snapshot)]
    encoder_config=Path(encoder_config).resolve(strict=True) if encoder_config else None
    before=inputs(binary,repacker,snapshot,encoder_config)
    if before['snapshot_sha256']!=expected_sha256:
        raise ValueError('saved snapshot SHA-256 mismatch')
    output=Path(output).absolute(); output.mkdir(parents=True,exist_ok=False)
    ev._write_new(output/'inputs-before.json',before)
    plan={'format_version':1,'cycles':CYCLES,'dispatch_gap_ms':DISPATCH_GAP_S*1000,
          'request_timeout_s':timeout_s,'sample_interval_ms':interval_ms,'sampled_summed_rss_limit_bytes':rss_limit_bytes,
          'query':query,'text_only':text_only,'expected_snapshot_sha256':expected_sha256,
          'intent':'metadata-only identity changes, same source/vectors; no document encoding or quality scoring'}
    ev._write_new(output/'plan.json',plan)
    session=sampler=None; memory=None; responses=[]
    try:
        candidate=output/'candidate.arrow'; target=output/'reload.arrow'
        preparation=rc.execute([str(repacker),str(snapshot),'--output',str(candidate)],output,'repack',timeout_s=timeout_s)
        ev._write_new(output/'repack-execution.json',preparation)
        if preparation['status']!='ok':
            raise ValueError('snapshot repack failed; retained execution evidence')
        repacked=ev._load(output/'repack.stdout')
        if repacked.get('payload_equal') is not True or repacked['source_snapshot_id']==repacked['candidate_snapshot_id']:
            raise ValueError('repack did not establish unchanged payload with distinct identity')
        command=[str(binary),str(snapshot),'--reload-index',str(target)]
        if encoder_config:
            command+=['--encoder-config',str(encoder_config)]
        if text_only:
            command+=['--text-only']
        started=time.monotonic()
        session=PipelineSession(command,output,'mcp',timeout_s=timeout_s)
        sampler=Sampler(session.proc.pid,interval_ms,rss_limit_bytes);sampler.start()
        session.request('initialize',{'protocolVersion':'2025-11-25','capabilities':{},'clientInfo':{'name':'cubeql-scale-profile','version':'1'}})
        session.notify('notifications/initialized',{})
        startup_ms=(time.monotonic()-started)*1000
        tools=session.request('tools/list',{})
        if not {'snapshot_status','reload_snapshot'}.issubset({t['name'] for t in tools['tools']}):
            raise ValueError('status/reload tools not discovered')
        def call(name,args):
            raw=session.request('tools/call',{'name':name,'arguments':args})
            responses.append({'tool':name,'result':raw})
            return mcp._tool_result(raw)
        initial=call('snapshot_status',{})
        if initial['snapshot_id']!=repacked['source_snapshot_id'] or initial['chunks']!=repacked['rows']:
            raise ValueError('active snapshot does not match preserved source')
        strategy='lexical' if text_only else 'semantic'
        call('search_code',{'query':query,'strategy':strategy,'top_k':1,'candidate_k':100})
        groups=[]; active=initial['snapshot_id']
        for cycle in range(CYCLES):
            use_candidate=cycle%2==0
            selected=candidate if use_candidate else snapshot
            expected=repacked['candidate_snapshot_id'] if use_candidate else repacked['source_snapshot_id']
            temporary=output/'publish.tmp';temporary.write_bytes(selected.read_bytes());os.replace(temporary,target)
            calls=[('reload_snapshot',{'expected_snapshot_id':active}),('snapshot_status',{}),
                   ('search_code',{'query':query,'strategy':'symbol','top_k':1,'candidate_k':100}),
                   ('search_code',{'query':query,'strategy':strategy,'top_k':1,'candidate_k':100})]
            group=session.pipeline(calls)
            values=[]
            for record in group:
                response=record['response']
                if 'error' in response:
                    raise ValueError('pipeline returned JSON-RPC error')
                values.append(mcp._tool_result(response['result']))
            if values[0]['changed'] is not True or any(v['snapshot_id']!=expected for v in values):
                raise ValueError('pipeline did not observe completed changed generation')
            if values[1]['chunks']!=initial['chunks'] or values[1]['embedding_config']!=initial['embedding_config']:
                raise ValueError('repacked snapshot changed source shape/embedding configuration')
            groups.append({'cycle':cycle,'expected_snapshot_id':expected,'rpc':group})
            active=expected
        final=call('snapshot_status',{})
        if final['snapshot_id']!=active:
            raise ValueError('final status inconsistent with completed reload')
        memory=sampler.stop();sampler=None
        session.close()
        if memory['budget_exceeded'] or memory['sampler_error'] or not memory['samples']:
            raise ValueError('RSS sampling failed or exceeded declared sampled budget')
        if session.proc.returncode!=0 or any('cleanup_error' in r for r in session.records):
            raise ValueError('MCP process/descendant cleanup failed')
        traces=[]
        for line in (output/'mcp.stderr').read_text().splitlines():
            if line.startswith('{'):
                traces.append(mcp._strict_json(line))
        finished=[r for r in traces if r.get('event')=='request_finished']
        if len(finished)!=2+CYCLES*4+1:
            raise ValueError('incomplete worker completion traces')
        for cycle,group in enumerate(groups):
            window=finished[2+cycle*4:6+cycle*4]
            if window[0]['method']!='reload_snapshot' or any(r.get('error') for r in window):
                raise ValueError('unexpected worker admission/error ordering; retained raw traces')
            group['worker_completions']=window
        after=inputs(binary,repacker,snapshot,encoder_config)
        ev._write_new(output/'inputs-after.json',after)
        if before!=after:
            raise ValueError('source/model/binary/producer identity changed')
        ev._write_new(output/'responses.json',responses)
        ev._write_new(output/'memory.json',memory)
        summary={'format_version':1,'status':'passed','startup_request_ms':startup_ms,'mcp_pid':session.proc.pid,
                 'initial_status':initial,'final_status':final,'repack':repacked,'groups':groups,
                 'max_sampled_summed_rss_bytes':memory['max_sampled_summed_rss_bytes'],
                 'sample_count':len(memory['samples']),'rpc_records':session.records,
                 'limitations':['Metadata-only lifecycle switches; no document encoding, relevance, agent-adoption or changed-source validation.',
                                'Summed per-process RSS may double-count shared pages; samples miss peaks and are not private/physical memory.',
                                'Sampler process/dispatch overhead is not isolated. Three cycles are not independent performance samples.',
                                'Probe dispatch is delayed 50 ms after reload; client-observed reload wall includes that intentional delayed read. Actual worker queue_ms/elapsed_ms are retained; no production P95/SLA or speedup claim.']}
        ev._write_new(output/'summary.json',summary)
        members={p.relative_to(output).as_posix():rc.sha256_file(p) for p in sorted(output.rglob('*')) if p.is_file()}
        ev._write_new(output/'manifest.json',{'format_version':1,'files':members})
        return summary
    except Exception as error:
        if sampler:
            memory=sampler.stop()
        if session:
            session.close()
        ev._write_new(output/'failure.json',{'error':str(error),'memory':memory,'responses':responses,
                                           'rpc_records':session.records if session else []})
        raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['binary','repacker','snapshot','expected-sha256','output']:
        parser.add_argument('--'+key,required=True)
    parser.add_argument('--encoder-config')
    parser.add_argument('--text-only',action='store_true')
    parser.add_argument('--timeout',type=float,default=180)
    parser.add_argument('--sample-interval-ms',type=int,default=50)
    parser.add_argument('--rss-limit-mib',type=int,default=6144)
    parser.add_argument('--query',default='TriviallyUnrollable')
    args=parser.parse_args(argv)
    try:
        result=run(args.binary,args.repacker,args.snapshot,args.expected_sha256,args.output,args.encoder_config,
                   args.text_only,args.timeout,args.sample_interval_ms,args.rss_limit_mib*1024**2,args.query)
        print(json.dumps({'status':result['status'],'sample_count':result['sample_count'],'output':args.output}))
        return 0
    except (OSError,ValueError,subprocess.SubprocessError) as error:
        print(f'mcp_scale_profile: {error}',file=sys.stderr)
        return 2

if __name__=='__main__':
    raise SystemExit(main())
