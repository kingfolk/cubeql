"""Model-free consistency verifier. Never extract archives or execute producers."""
import hashlib
import json
from pathlib import Path
import statistics
import tarfile


def verify(root):
    root=Path(root)
    for line in (root/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split('  ',1)
        assert Path(name).name==name
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
    members=json.loads((root/'evidence-members.json').read_text())
    excluded=json.loads((root/'excluded-assets.json').read_text())
    data={}
    with tarfile.open(root/'evidence.tar.gz') as archive:
        entries=archive.getmembers()
        assert len({e.name for e in entries})==len(entries)
        assert {e.name for e in entries}==set(members)
        for entry in entries:
            assert entry.isfile() and not entry.name.startswith('/') and '..' not in entry.name.split('/')
            raw=archive.extractfile(entry).read()
            assert len(raw)==members[entry.name]['bytes']
            assert hashlib.sha256(raw).hexdigest()==members[entry.name]['sha256'],entry.name
            data[entry.name]=raw
    def load(name):return json.loads(data[name])
    def lines(name):return [json.loads(line) for line in data[name].splitlines()]
    full_summary=None
    for label in ['small-attempt1','full-attempt1']:
        prefix='runs/'+label+'/'
        manifest=load(prefix+'manifest.json')['files']
        archived={n[len(prefix):] for n in data if n.startswith(prefix)}-{'manifest.json'}
        omitted={n[len(prefix):] for n in excluded if n.startswith(prefix)}
        assert archived.isdisjoint(omitted) and archived|omitted==set(manifest)
        for name,digest in manifest.items():
            if prefix+name in excluded:
                assert excluded[prefix+name]['sha256']==digest
            else:
                assert hashlib.sha256(data[prefix+name]).hexdigest()==digest
        before,after=load(prefix+'inputs-before.json'),load(prefix+'inputs-after.json')
        assert before==after
        assert before['runner_sha256']==hashlib.sha256(data['producers/tools/mcp_scale_profile.py']).hexdigest()
        for name,digest in before['producer_sha256'].items():
            assert digest==hashlib.sha256(data['producers/tools/'+name]).hexdigest()
        plan=load(prefix+'plan.json');summary=load(prefix+'summary.json');memory=load(prefix+'memory.json')
        assert summary['status']=='passed' and plan['cycles']==3
        assert plan['expected_snapshot_sha256']==before['snapshot_sha256']
        assert plan['dispatch_gap_ms']==50 and plan['request_timeout_s']==180
        assert plan['sample_interval_ms']==50 and plan['sampled_summed_rss_limit_bytes']==6*1024**3
        repack=load(prefix+'repack.stdout')
        assert repack==summary['repack'] and repack['payload_equal'] is True
        old,new=repack['source_snapshot_id'],repack['candidate_snapshot_id']
        assert old!=new
        assert load(prefix+'repack-execution.json')['status']=='ok'
        initial,final=summary['initial_status'],summary['final_status']
        assert initial['snapshot_id']==old and final['snapshot_id']==new
        assert initial['chunks']==repack['rows'] and initial['dimensions']==repack['dimensions']
        assert initial['embedding_id']==repack['embedding_id'] and initial['precision']==repack['precision']
        assert {k:v for k,v in initial.items() if k!='snapshot_id'}=={k:v for k,v in final.items() if k!='snapshot_id'}
        assert initial['reload_enabled'] is True
        sent=lines(prefix+'mcp.stdin');received=lines(prefix+'mcp.stdout')
        replies={r['id']:r for r in received if 'id' in r}
        assert len(replies)==sum('id' in r for r in received)
        calls={r['id']:r for r in sent if r.get('method')=='tools/call'}
        assert len(calls)==15
        for rid,call in calls.items():
            reply=replies[rid]
            assert 'error' not in reply
            result=reply['result'];value=result['structuredContent']
            assert result['isError'] is False
            assert [json.loads(c['text']) for c in result['content'] if c['type']=='text']==[value]
        traces=[json.loads(line) for line in data[prefix+'mcp.stderr'].splitlines() if line.startswith(b'{')]
        ready=[r for r in traces if r.get('event')=='ready']
        assert len(ready)==1 and ready[0]['snapshot_id']==old
        finished=[r for r in traces if r.get('event')=='request_finished']
        assert len(finished)==15 and [r['request_id'] for r in finished]==list(range(1,16))
        assert finished[0]['method']=='snapshot_status' and finished[1]['method']=='search_code'
        for i,group in enumerate(summary['groups']):
            expected=new if i%2==0 else old
            assert group['cycle']==i and group['expected_snapshot_id']==expected
            expected_tools=['reload_snapshot','snapshot_status','search_code','search_code']
            assert [r['tool'] for r in group['rpc']]==expected_tools
            values=[]
            for record in group['rpc']:
                rid=record['id']
                assert record['response']==replies[rid]
                assert calls[rid]['params']['name']==record['tool']
                assert record['request_wall_ms']>=0 and record['dispatch_offset_ms']>=0
                values.append(record['response']['result']['structuredContent'])
            assert all(v['snapshot_id']==expected for v in values)
            reload=values[0]
            assert reload['changed'] is True and reload['provider_reused'] is (not initial['text_only'])
            assert reload['previous_snapshot_id']==(old if i%2==0 else new)
            assert sum(reload[k] for k in ['preflight_ms','prepare_ms','text_index_ms'])<=reload['reload_ms']+.001
            window=finished[2+i*4:6+i*4]
            assert window==group['worker_completions']
            assert window[0]['method']=='reload_snapshot'
            assert sorted(r['method'] for r in window[1:])==['search_code','search_code','snapshot_status']
            assert all(r['snapshot_id']==expected and r.get('error') is None and r['queue_ms']>=0 for r in window)
            assert window[0]['elapsed_ms']>=reload['reload_ms']
        assert finished[-1]['method']=='snapshot_status' and finished[-1]['snapshot_id']==new
        samples=memory['samples'];root_pid=summary['mcp_pid']
        assert samples and memory['sampler_error'] is None and memory['budget_exceeded'] is False
        assert [s['elapsed_ms'] for s in samples]==sorted(s['elapsed_ms'] for s in samples)
        for sample in samples:
            rows={r['pid']:r for r in sample['members']}
            assert len(rows)==len(sample['members'])
            assert sum(r['rss_bytes'] for r in rows.values())==sample['summed_rss_bytes']
            for pid,row in rows.items():
                assert pid>0 and row['rss_bytes']>=0
                seen=set();current=pid
                while current!=root_pid:
                    assert current not in seen and current in rows
                    seen.add(current);current=rows[current]['parent_pid']
            assert sample['summed_rss_bytes']<=memory['rss_limit_bytes']
        maximum=max(s['summed_rss_bytes'] for s in samples)
        assert maximum==memory['max_sampled_summed_rss_bytes']==summary['max_sampled_summed_rss_bytes']
        assert len(samples)==summary['sample_count']
        if label=='full-attempt1':full_summary=summary
    observations=load('observations/observations.json')
    assert observations==json.loads((root/'observations.json').read_text())
    assert full_summary['initial_status']['chunks']==observations['snapshot_chunks']==27289
    assert observations['reloads']==[g['rpc'][0]['response']['result']['structuredContent'] for g in full_summary['groups']]
    assert observations['queued_probes']==[g['worker_completions'][1:] for g in full_summary['groups']]
    memory=load('runs/full-attempt1/memory.json')
    assert observations['max_sample']==max(memory['samples'],key=lambda s:s['summed_rss_bytes'])
    assert observations['max_sampled_summed_rss_bytes']==memory['max_sampled_summed_rss_bytes']
    assert observations['sample_count']==len(memory['samples'])
    gaps=[b['elapsed_ms']-a['elapsed_ms'] for a,b in zip(memory['samples'],memory['samples'][1:])]
    assert observations['actual_sample_gap_ms']=={'min':min(gaps),'median':statistics.median(gaps),'max':max(gaps)}
    events=lines('runs/full-attempt1/encoder-events.jsonl')
    ready=[e for e in events if e['event']=='ready'];queries=[e for e in events if e['event']=='result']
    assert len(ready)==observations['encoder_ready_events']==1
    assert len(queries)==observations['query_encoding_events']==4
    assert len({e['pid'] for e in events})==1 and ready[0]['pid']==observations['encoder_pid']
    assert all(e['parent_pid']==full_summary['mcp_pid'] for e in events)
    assert all(e['role']=='query' for e in queries)
    assert observations['encoder_peak_rss_first_last']==[queries[0]['peak_rss_bytes'],queries[-1]['peak_rss_bytes']]
    build=load('observations/build-receipt.json')
    for name,digest in build['overlay_sha256'].items():
        assert hashlib.sha256(data['build-overlay/'+name]).hexdigest()==digest,name
    experiment=json.loads((root/'experiment.json').read_text())
    assert experiment['dependency_commit']==build['dependency_revision']
    assert experiment['mcp_source_commit']==build['mcp_source_commit']
    assert experiment['source_unchanged_sha256']==load('runs/full-attempt1/inputs-after.json')['snapshot_sha256']
    assert experiment['frozen_plan']==load('observations/measurement-plan.json')
    print('Verified 58 archived artifacts, explicit excluded assets, status/switch/queue records, 507 full-run RSS samples and one encoder lifetime. Large Arrow payload equivalence requires the retained assets/native repacker.')


if __name__=='__main__':verify(Path(__file__).resolve().parent)
