"""Verify archived consistency without extraction, model execution or large Arrow assets."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import tarfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def reject_constant(value):
    raise ValueError('nonfinite JSON constant: '+value)


def parse(data):
    return json.loads(data,parse_constant=reject_constant)


def need(condition,message):
    if not condition:
        raise ValueError(message)


def verify(root):
    root = Path(root)
    for line in (root/'SHA256SUMS').read_text().splitlines():
        expected,name = line.split('  ',1)
        need(Path(name).name == name, 'unsafe checksum name')
        need(digest((root/name).read_bytes()) == expected, 'checksum mismatch: '+name)
    inventory = parse((root/'evidence-members.json').read_bytes())['files']
    with tarfile.open(root/'evidence.tar.gz','r:gz') as tar:
        entries = tar.getmembers()
        need(len(entries) <= 256 and len({e.name for e in entries}) == len(entries),'duplicate/excess archive members')
        need({e.name for e in entries} == set(inventory),'archive inventory mismatch')
        need(sum(e.size for e in entries) <= 32*1024**2,'archive exceeds declared bound')
        need(all(e.isfile() and 0 <= e.size <= 16*1024**2 for e in entries),'non-regular/oversized archive member')
        files = {e.name:tar.extractfile(e).read() for e in entries}
    for name,data in files.items():
        need(digest(data) == inventory[name],'member hash mismatch: '+name)
    load = lambda name:parse(files[name])
    excluded = parse((root/'excluded-assets.json').read_bytes())['run_manifest_files']
    build = load('local/build-receipt.json')
    for name,expected in build['compiled_overlay_sha256'].items():
        need(digest(files['build-overlay/'+name]) == expected,'compiled overlay identity mismatch')
    observed = load('local/observations.json')
    need(observed == parse((root/'observations.json').read_bytes()),'observation projection mismatch')
    need(load('local/measurement-plan.json') == parse((root/'measurement-plan.json').read_bytes()),'plan projection mismatch')
    native = load('prior-repack/repack.stdout')
    need(native['payload_equal'] is True and native['rows'] == 27289,'native receipt condition mismatch')
    need(load('prior-repack/inputs-before.json') == load('prior-repack/inputs-after.json'),'prior native input identity changed')

    def tool_result(raw):
        need(raw.get('isError') is False,'tool failed')
        value = raw['structuredContent']
        need('error' not in value,'structured tool error')
        texts = [row['text'] for row in raw['content'] if row['type'] == 'text']
        need(len(texts) == 1 and parse(texts[0]) == value,'text/structured disagreement')
        return value

    full_runs = None
    for run_name in ['small-attempt2','full-attempt1']:
        prefix = 'runs/'+run_name+'/'
        manifest = load(prefix+'manifest.json')['files']
        present = {name[len(prefix):] for name in files if name.startswith(prefix)}-{'manifest.json'}
        omitted = {name[len(prefix):] for name in excluded if name.startswith(prefix)}
        need(present.isdisjoint(omitted) and present|omitted == set(manifest),'run manifest partition mismatch')
        for name,expected in manifest.items():
            if name in present:
                need(digest(files[prefix+name]) == expected,'run file checksum mismatch')
            else:
                need(excluded[prefix+name]['sha256'] == expected,'excluded digest mismatch')
        before,after = load(prefix+'inputs-before.json'),load(prefix+'inputs-after.json')
        need(before == after,'input identity changed')
        need(before['mcp']['binary']['sha256'] == build['binary_sha256'],'binary receipt mismatch')
        for name,expected in before['producers'].items():
            need(digest(files['producers/'+name]) == expected,'producer identity mismatch: '+name)
        need(digest(files['producers/mcp_background_profile.py']) == before['runner_sha256'],'runner identity mismatch')
        summary = load(prefix+'summary.json')
        need(summary['status'] == 'passed','run not passed')
        need(summary['runs'] == [load(prefix+mode+'/summary.json') for mode in ['synchronous','background']], 'arm summaries disagree')
        plan = load(prefix+'plan.json')
        need(plan['cycles_per_process'] == 3 and plan['target_commit_worker_ms'] == 500,'condition changed')
        if run_name == 'full-attempt1':
            need(load(prefix+'repack-receipt.json') == native,'retained native receipt mismatch')
            declared = load('local/measurement-plan.json')
            need(before['snapshot_sha256'] == declared['source_sha256'] and before['candidate_sha256'] == declared['candidate_sha256'],'fixed Arrow identity mismatch')
            full_runs = summary['runs']
        for arm in summary['runs']:
            mode = arm['mode']; stage = prefix+mode+'/'
            incoming = [parse(line) for line in files[stage+'mcp.stdin'].splitlines()]
            outgoing = [parse(line) for line in files[stage+'mcp.stdout'].splitlines()]
            requests = {row['id']:row for row in incoming if 'id' in row}
            replies = {row['id']:row for row in outgoing if 'id' in row}
            need(len(requests) == sum('id' in row for row in incoming),'duplicate input RPC ID')
            need(len(replies) == sum('id' in row for row in outgoing),'duplicate output RPC ID')
            need(set(requests) == set(replies),'unanswered/unexpected RPC ID')
            need(all(row.get('jsonrpc') == '2.0' and 'error' not in row for row in replies.values()),'RPC failure')
            tools = {rid:req['params'] for rid,req in requests.items() if req['method'] == 'tools/call'}
            results = {rid:tool_result(replies[rid]['result']) for rid in tools}
            completions = [parse(line) for line in files[stage+'mcp.stderr'].splitlines() if line.startswith(b'{')]
            finished = [row for row in completions if row.get('event') == 'request_finished']
            need(finished == arm['worker_completions'],'completion projection mismatch')
            need([row['request_id'] for row in finished] == list(range(1,len(tools)+1)),'worker sequence incomplete')
            need(Counter(row['method'] for row in finished) == Counter(req['name'] for req in tools.values()),'worker/RPC counts disagree')
            need(all(row['error'] is None and row['queue_ms'] >= 0 and row['elapsed_ms'] >= 0 for row in finished),'worker error/time invalid')
            claimed = set()
            switches = [row for row in finished if row['method'] in ('reload_snapshot','commit_preparation')]
            need(len(switches) == 3,'switch count mismatch')
            searches = [value for rid,value in results.items() if tools[rid]['name'] == 'search_code']
            baselines = {value['strategy']:value['hits'] for value in searches[:2]}
            need(len(baselines) == 2 and all(baselines.values()),'empty/invalid query baseline')
            need(all(value['hits'] == baselines[value['strategy']] for value in searches),'same-payload hits changed')
            for group,switch in zip(arm['groups'],switches):
                need(group['switch_worker_completion'] == switch,'switch trace mismatch')
                need(group['begin_ms'] <= group['commit_begin_ms'] <= group['end_ms'],'invalid phase times')
                for batch in group['preparation_probes']+[group['switch_rpc']]:
                    for record in batch:
                        rid = record['id']
                        need(rid not in claimed and record['response'] == replies[rid] and record['tool'] == tools[rid]['name'],'raw pipeline projection mismatch')
                        need(record['request_wall_ms'] >= 0 and record['dispatch_offset_ms'] >= 0,'invalid pipeline times')
                        claimed.add(rid)
                switched = results[group['switch_rpc'][0]['id']]
                need(switched['snapshot_id'] == group['expected_snapshot_id'] and switched['previous_snapshot_id'] == group['previous_snapshot_id'] and switched['changed'] is True,'switch identity mismatch')
                need(0 <= switched['reload_ms'] <= switch['elapsed_ms'],'commit elapsed mismatch')
                for batch in group['preparation_probes']:
                    status = results[batch[0]['id']]
                    need(status['active_snapshot_id'] == group['previous_snapshot_id'] and status['state'] in ('preparing','ready'),'preparation changed active snapshot')
                    need(all(results[row['id']]['snapshot_id'] == group['previous_snapshot_id'] for row in batch[1:]),'old-generation probe mismatch')
                if mode == 'background':
                    need(group['preparation_probes'] and status['state'] == 'ready' and status['candidate_snapshot_id'] == group['expected_snapshot_id'],'candidate not ready')
            remaining = [rid for rid in tools if rid not in claimed]
            calls = load(stage+'calls.json')
            need(len(remaining) == len(calls),'serial call coverage mismatch')
            for rid,call in zip(remaining,calls):
                need(call == {'tool':tools[rid]['name'],'arguments':tools[rid]['arguments'],'result':replies[rid]['result']},'serial call projection mismatch')
            need(arm['initial_status'] == results[remaining[0]],'initial status mismatch')
            need(arm['final_status']['snapshot_id'] == arm['groups'][-1]['expected_snapshot_id'],'final active identity mismatch')
            memory = load(stage+'memory.json');samples = memory['samples']
            need(samples and memory['sampler_error'] is None and memory['budget_exceeded'] is False,'sampling failed')
            for sample in samples:
                members = sample['members'];pids = {row['pid']:row for row in members}
                need(len(pids) == len(members),'duplicate sampled PID')
                need(sum(row['rss_bytes'] for row in members) == sample['summed_rss_bytes'],'RSS sum mismatch')
                need(all(row['rss_bytes'] >= 0 for row in members),'negative RSS')
                for pid in pids:
                    seen = set(); current = pid
                    while current != arm['mcp_pid']:
                        need(current in pids and current not in seen,'sample ancestry escapes server')
                        seen.add(current);current = pids[current]['parent_pid']
            gaps = [b['elapsed_ms']-a['elapsed_ms'] for a,b in zip(samples,samples[1:])]
            need(gaps and min(gaps) > 0,'sample clock not increasing')
            peak = max(row['summed_rss_bytes'] for row in samples)
            need(peak == memory['max_sampled_summed_rss_bytes'] == arm['max_sampled_summed_rss_bytes'],'RSS maximum mismatch')
            need(len(samples) == arm['sample_count'],'sample count mismatch')
            if run_name == 'full-attempt1':
                obs = observed['runs'][mode]
                need(obs['worker_switch_ms'] == [row['elapsed_ms'] for row in switches],'observed commit mismatch')
                need(obs['target_under_500ms_per_switch'] == [row['elapsed_ms'] < 500 for row in switches],'target projection mismatch')
                need(obs['max_sampled_summed_rss_bytes'] == peak and obs['samples'] == len(samples),'observed memory mismatch')
                need(obs['sample_gap_ms'] == {'min':min(gaps),'median':statistics.median(gaps),'max':max(gaps)},'sample gaps projection mismatch')
    need('runs/small-attempt1/failure.json' in files and 'runs/small-attempt1/summary.json' not in files,'initial failure not preserved')
    events = [parse(line) for line in files['local/encoder-events.jsonl'].splitlines()]
    need(all(row['event'] == 'ready' or row.get('role') == 'query' for row in events),'document/unknown encoder activity')
    for arm in full_runs:
        rows = [row for row in events if row['parent_pid'] == arm['mcp_pid']]
        need(len({row['pid'] for row in rows}) == 1 and sum(row['event']=='ready' for row in rows) == 1,'encoder reloaded or not logged')
        semantic = sum(row.get('embedding_execution') is not None and row['method'] == 'search_code'
                       and row.get('strategy') == 'semantic' for row in arm['worker_completions'])
        need(sum(row['event']=='result' for row in rows) == semantic,'encoder query count mismatch')
    need(observed['encoder']['ready_count'] == 2 and observed['encoder']['query_count'] == sum(row['event']=='result' for row in events) and observed['encoder']['document_count'] == 0,'encoder projection mismatch')
    return {'status':'passed','archive_members':len(files),'successful_runs':2,'retained_failed_runs':1,
            'scope':'archived consistency only; no extraction, rerun, large-payload rederivation or runtime attestation'}


if __name__ == '__main__':
    print(json.dumps(verify(Path(__file__).resolve().parent)))
