"""Controlled saved-snapshot comparison of blocking reload and prepared commit.

Runs synchronous then background, three alternating switches per fresh process. No
relevance scoring, document encoding, independent trials or physical-memory claims.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import mcp_scale_profile as scale
import repository_collect as rc
import repository_eval as ev
import repository_mcp as mcp

CYCLES = 3


def fingerprint(binary, snapshot, candidate, encoder_config):
    return {
        'mcp': rc._profile_fingerprints(binary, encoder_config, None),
        'snapshot_sha256': rc.sha256_file(snapshot),
        'candidate_sha256': rc.sha256_file(candidate),
        'producers': {Path(module.__file__).name: rc.sha256_file(module.__file__)
                      for module in (scale, rc, ev, mcp)},
        'runner_sha256': rc.sha256_file(__file__),
    }


def validate_receipt(receipt):
    if not isinstance(receipt, dict) or receipt.get('payload_equal') is not True:
        raise ValueError('native same-payload repack receipt required')
    for key in ['source_snapshot_id', 'candidate_snapshot_id', 'payload_blake3']:
        if not isinstance(receipt.get(key), str) or not re.fullmatch('blake3:[0-9a-f]{64}', receipt[key]):
            raise ValueError('invalid repack identity')
    if receipt['source_snapshot_id'] == receipt['candidate_snapshot_id']:
        raise ValueError('comparison requires distinct content identities')
    if type(receipt.get('rows')) is not int or receipt['rows'] <= 0:
        raise ValueError('invalid repack row count')


def _values(records):
    values = []
    for record in records:
        if 'error' in record['response']:
            raise ValueError('JSON-RPC failure')
        values.append(mcp._tool_result(record['response']['result']))
    return values


def _phase(binary, snapshot, candidate, receipt, output, mode, encoder_config,
           text_only, query, timeout_s, interval_ms, rss_limit_bytes):
    output.mkdir()
    target = output/'reload.arrow'
    command = [str(binary), str(snapshot), '--reload-index', str(target)]
    if encoder_config:
        command += ['--encoder-config', str(encoder_config)]
    if text_only:
        command += ['--text-only']
    session = sampler = None
    memory = None
    calls = []
    try:
        started = time.monotonic()
        session = scale.PipelineSession(command, output, 'mcp', timeout_s=timeout_s)
        sampler = scale.Sampler(session.proc.pid, interval_ms, rss_limit_bytes)
        sampler.start()
        session.request('initialize', {'protocolVersion':'2025-11-25','capabilities':{},
                        'clientInfo':{'name':'cubeql-background-profile','version':'1'}})
        session.notify('notifications/initialized', {})
        startup_ms = (time.monotonic()-started)*1000
        catalog = session.request('tools/list', {})
        required = {'snapshot_status','reload_snapshot','prepare_snapshot','preparation_status','commit_preparation'}
        if not required <= {tool['name'] for tool in catalog['tools']}:
            raise ValueError('background tools missing')

        def call(name, args):
            raw = session.request('tools/call', {'name':name,'arguments':args})
            calls.append({'tool':name,'arguments':args,'result':raw})
            return mcp._tool_result(raw)

        initial = call('snapshot_status', {})
        source_id = receipt['source_snapshot_id']
        candidate_id = receipt['candidate_snapshot_id']
        if initial['snapshot_id'] != source_id or initial['chunks'] != receipt['rows']:
            raise ValueError('initial source does not match native receipt')
        strategy = 'lexical' if text_only else 'semantic'
        query_args = {'query':query,'strategy':strategy,'top_k':1,'candidate_k':100}
        symbol_args = dict(query_args, strategy='symbol')
        baseline = call('search_code', query_args)
        symbol_baseline = call('search_code', symbol_args)
        if not baseline['hits'] or not symbol_baseline['hits']:
            raise ValueError('fixed query must produce nonempty semantic/text and symbol probes')
        active = source_id
        groups = []
        for cycle in range(CYCLES):
            selected = candidate if cycle % 2 == 0 else snapshot
            expected = candidate_id if cycle % 2 == 0 else source_id
            temp = output/'publish.tmp'
            temp.write_bytes(selected.read_bytes())
            os.replace(temp, target)
            begin = (time.monotonic()-sampler.started)*1000
            probes = []
            if mode == 'background':
                preparing = call('prepare_snapshot', {'expected_snapshot_id':active})
                token = preparing['preparation_id']
                deadline = time.monotonic()+timeout_s
                while True:
                    remaining = deadline-time.monotonic()
                    if remaining <= 0:
                        raise ValueError('background preparation deadline exceeded')
                    session.timeout_s = remaining
                    records = session.pipeline([
                        ('preparation_status', {'preparation_id':token}),
                        ('search_code', symbol_args), ('search_code', query_args)], gap_s=0)
                    status, symbol, semantic = _values(records)
                    probes.append(records)
                    if status['active_snapshot_id'] != active or any(v['snapshot_id'] != active for v in (symbol, semantic)):
                        raise ValueError('preparation changed active snapshot before commit')
                    if symbol['hits'] != symbol_baseline['hits'] or semantic['hits'] != baseline['hits']:
                        raise ValueError('same-payload preparation changed returned rows/scores')
                    if status['state'] == 'ready':
                        if status['candidate_snapshot_id'] != expected:
                            raise ValueError('prepared candidate identity mismatch')
                        break
                    if status['state'] != 'preparing':
                        raise ValueError('background preparation did not become ready: '+str(status))
                    time.sleep(min(.1, max(0, deadline-time.monotonic())))
                session.timeout_s = timeout_s
                name = 'commit_preparation'
                args = {'preparation_id':token,'expected_snapshot_id':active}
            else:
                name = 'reload_snapshot'
                args = {'expected_snapshot_id':active}
            commit_begin = (time.monotonic()-sampler.started)*1000
            rpc = session.pipeline([(name,args),('snapshot_status',{}),
                                    ('search_code',symbol_args),('search_code',query_args)])
            switched, status, symbol, semantic = _values(rpc)
            if switched['snapshot_id'] != expected or switched['changed'] is not True:
                raise ValueError('switch did not change to expected candidate')
            # Concurrent RMCP admission need not follow client send order. Probes may see
            # either complete generation; the final serial status must see the committed one.
            if any(value['snapshot_id'] not in (active, expected) for value in (status,symbol,semantic)):
                raise ValueError('probe observed an unexpected generation')
            if symbol['hits'] != symbol_baseline['hits'] or semantic['hits'] != baseline['hits']:
                raise ValueError('same-payload switch changed rows/scores')
            final = call('snapshot_status', {})
            if (final['snapshot_id'] != expected or final['embedding_config'] != initial['embedding_config']
                    or final['chunks'] != initial['chunks']):
                raise ValueError('committed snapshot/config/shape mismatch')
            groups.append({'cycle':cycle,'previous_snapshot_id':active,'expected_snapshot_id':expected,
                           'begin_ms':begin,'commit_begin_ms':commit_begin,
                           'end_ms':(time.monotonic()-sampler.started)*1000,
                           'preparation_probes':probes,'switch_rpc':rpc})
            active = expected
        memory = sampler.stop()
        sampler = None
        session.close()
        if memory['budget_exceeded'] or memory['sampler_error'] or not memory['samples']:
            raise ValueError('RSS sampling failed or exceeded declared sampled budget')
        if session.proc.returncode != 0 or any('cleanup_error' in row for row in session.records):
            raise ValueError('server/descendant cleanup failed')
        traces = [mcp._strict_json(line) for line in (output/'mcp.stderr').read_text().splitlines()
                  if line.startswith('{')]
        finished = [row for row in traces if row.get('event') == 'request_finished']
        switches = [row for row in finished if row['method'] in ('reload_snapshot','commit_preparation')]
        if len(switches) != CYCLES or any(row.get('error') for row in finished):
            raise ValueError('incomplete/failed worker completion trace')
        for group, trace in zip(groups,switches):
            group['switch_worker_completion'] = trace
        ev._write_new(output/'memory.json',memory)
        ev._write_new(output/'calls.json',calls)
        summary = {'format_version':1,'status':'passed','mode':mode,'startup_request_ms':startup_ms,
                   'mcp_pid':session.proc.pid,'initial_status':initial,'final_status':final,
                   'groups':groups,'worker_completions':finished,'rpc_records':session.records,
                   'sample_count':len(memory['samples']),
                   'max_sampled_summed_rss_bytes':memory['max_sampled_summed_rss_bytes']}
        ev._write_new(output/'summary.json', summary)
        return summary
    except Exception as error:
        if sampler:
            memory = sampler.stop()
        if session:
            session.close()
        ev._write_new(output/'failure.json',{'error':str(error),'memory':memory,'calls':calls,
                                           'rpc_records':session.records if session else []})
        raise


def run(binary, snapshot, candidate, receipt_path, expected_sha256, expected_candidate_sha256,
        output, encoder_config=None, text_only=False, timeout_s=180, interval_ms=50,
        rss_limit_bytes=6*1024**3, query='TriviallyUnrollable'):
    mcp._positive_timeout(timeout_s)
    if type(interval_ms) is not int or not 10 <= interval_ms <= 1000:
        raise ValueError('sample interval must be 10..1000 ms')
    if type(rss_limit_bytes) is not int or rss_limit_bytes <= 0:
        raise ValueError('sampled RSS budget must be a positive integer')
    if type(text_only) is not bool or (text_only and encoder_config):
        raise ValueError('text-only cannot use an encoder')
    if not isinstance(query,str) or not query.strip() or len(query.encode()) > 8192:
        raise ValueError('query must contain 1..8192 nonblank UTF-8 bytes')
    for digest in (expected_sha256,expected_candidate_sha256):
        if not isinstance(digest,str) or not re.fullmatch('[0-9a-f]{64}',digest):
            raise ValueError('expected SHA-256 must be lowercase 64-digit hex')
    if os.name != 'posix':
        raise ValueError('POSIX process visibility required')
    scale.process_table()
    binary,snapshot,candidate,receipt_path = [Path(p).resolve(strict=True) for p in
                                             (binary,snapshot,candidate,receipt_path)]
    encoder_config = Path(encoder_config).resolve(strict=True) if encoder_config else None
    receipt = ev._load(receipt_path)
    validate_receipt(receipt)
    before = fingerprint(binary,snapshot,candidate,encoder_config)
    if before['snapshot_sha256'] != expected_sha256 or before['candidate_sha256'] != expected_candidate_sha256:
        raise ValueError('saved source/candidate SHA-256 mismatch')
    output = Path(output).absolute()
    output.mkdir(parents=True,exist_ok=False)
    ev._write_new(output/'inputs-before.json',before)
    ev._write_new(output/'repack-receipt.json',receipt)
    ev._write_new(output/'plan.json',{'format_version':1,'order':['synchronous','background'],
        'cycles_per_process':CYCLES,'request_or_preparation_timeout_s':timeout_s,
        'dispatch_gap_ms':50,'poll_gap_ms':100,'sample_interval_ms':interval_ms,
        'sampled_summed_rss_limit_bytes':rss_limit_bytes,'query':query,'text_only':text_only,
        'target_commit_worker_ms':500,'claim':'target only; three cycles are not independent or an SLA',
        'payload_validation':'retained native repack receipt plus expected SHA-256 inputs; no document encoding'})
    try:
        results = [_phase(binary,snapshot,candidate,receipt,output/mode,mode,encoder_config,
                          text_only,query,timeout_s,interval_ms,rss_limit_bytes)
                   for mode in ('synchronous','background')]
        after = fingerprint(binary,snapshot,candidate,encoder_config)
        ev._write_new(output/'inputs-after.json',after)
        if before != after:
            raise ValueError('source/candidate/model/binary/producer identity changed')
        summary = {'format_version':1,'status':'passed','runs':results,
            'limitations':['Fixed order, fresh process per arm, three non-independent switches; no causal speedup, P95 or SLA claim.',
                'Background arm dispatches extra old-generation probes; CPU contention/workloads differ.',
                'Summed process RSS double-counts shared pages, misses transients; not physical/private/exact peak memory.',
                'Sample window spans startup and transitions; phase boundaries are approximate and sampler overhead is included.',
                'Same source/vectors; no changed-source, relevance, held-out, human-review or agent-benefit validation.']}
        ev._write_new(output/'summary.json',summary)
        members = {p.relative_to(output).as_posix():rc.sha256_file(p) for p in sorted(output.rglob('*')) if p.is_file()}
        ev._write_new(output/'manifest.json',{'format_version':1,'files':members})
        return summary
    except Exception as error:
        ev._write_new(output/'failure.json',{'error':str(error)})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['binary','snapshot','candidate','repack-receipt','expected-sha256','expected-candidate-sha256','output']:
        parser.add_argument('--'+key,required=True)
    parser.add_argument('--encoder-config')
    parser.add_argument('--text-only',action='store_true')
    parser.add_argument('--query',default='TriviallyUnrollable')
    args = parser.parse_args(argv)
    try:
        result = run(args.binary,args.snapshot,args.candidate,args.repack_receipt,args.expected_sha256,
                     args.expected_candidate_sha256,args.output,args.encoder_config,args.text_only,query=args.query)
        print(json.dumps({'status':result['status'],'output':args.output}))
        return 0
    except (OSError,ValueError,subprocess.SubprocessError) as error:
        print(f'mcp_background_profile: {error}',file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
