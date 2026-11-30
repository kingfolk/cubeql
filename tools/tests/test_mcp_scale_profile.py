import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mcp_scale_profile as scale


class ScaleProfileTests(unittest.TestCase):
    def test_process_tree_and_summed_rss_are_scoped_to_descendants(self):
        table=scale.parse_process_table('10 1 100\n11 10 20\n12 11 3\n20 1 900\n')
        self.assertEqual([r['pid'] for r in scale.tree_members(table,10)],[10,11,12])
        self.assertEqual(sum(r['rss_bytes'] for r in scale.tree_members(table,10)),123*1024)
        self.assertEqual(scale.tree_members(table,99),[])
        for bad in ['1 0 1\n1 0 2','0 0 1','1 -1 1','1 0 -1','1 0 2 3']:
            with self.subTest(bad=bad),self.assertRaises(ValueError):scale.parse_process_table(bad)

    def test_sampler_records_budget_and_terminates_only_owned_root(self):
        table=scale.parse_process_table('10 1 100\n11 10 20\n')
        sampler=scale.Sampler(10,50,119*1024)
        with patch.object(scale,'process_table',return_value=table),patch.object(scale.os,'kill') as kill:
            sampler.start();sampler.thread.join(timeout=2)
            result=sampler.stop()
        kill.assert_called_once_with(10,scale.signal.SIGTERM)
        self.assertTrue(result['budget_exceeded'])
        self.assertEqual(result['max_sampled_summed_rss_bytes'],120*1024)

    def server(self,directory,mode='reverse'):
        path=Path(directory)/'server.py'
        path.write_text("""import sys,json
items=[]
for line in sys.stdin:
    items.append(json.loads(line))
    if len(items)==2:
        for m in reversed(items):
            rid=items[1]['id'] if MODE=='duplicate' else m['id']
            print(json.dumps({'jsonrpc':'2.0','id':rid,'result':{'tool':m['params']['name']}}),flush=True)
        items=[]
""".replace("MODE",repr(mode)))
        return [sys.executable,'-B',str(path)]

    def test_pipeline_matches_out_of_order_replies_and_preserves_raw_traces(self):
        with tempfile.TemporaryDirectory() as d:
            with scale.PipelineSession(self.server(d),d,'rpc',timeout_s=2) as session:
                records=session.pipeline([('first',{}),('second',{})],gap_s=0)
                self.assertEqual([r['id'] for r in records],[1,2])
                self.assertEqual([r['response']['result']['tool'] for r in records],['first','second'])
            sent=[json.loads(line) for line in (Path(d)/'rpc.stdin').read_text().splitlines()]
            received=[json.loads(line) for line in (Path(d)/'rpc.stdout').read_text().splitlines()]
            self.assertEqual([r['id'] for r in sent],[1,2])
            self.assertEqual([r['id'] for r in received],[2,1])

    def test_pipeline_rejects_duplicate_responses(self):
        with tempfile.TemporaryDirectory() as d:
            with scale.PipelineSession(self.server(d,'duplicate'),d,'rpc',timeout_s=2) as session:
                with self.assertRaisesRegex(scale.mcp.MCPError,'duplicate'):
                    session.pipeline([('first',{}),('second',{})],gap_s=0)
                self.assertTrue(session.poisoned)

    def test_pipeline_invalid_batch_does_not_dispatch_or_advance_ids(self):
        with tempfile.TemporaryDirectory() as d:
            with scale.PipelineSession(self.server(d),d,'rpc',timeout_s=2) as session:
                for calls,gap in [([],0),([('a',{})]*5,0),([('a',{'x':float('nan')})],0),([('a',{})],float('inf'))]:
                    with self.assertRaises(scale.mcp.MCPError):session.pipeline(calls,gap)
                    self.assertEqual(session.next_id,1)
                records=session.pipeline([('first',{}),('second',{})],gap_s=0)
                self.assertEqual([r['id'] for r in records],[1,2])
            self.assertEqual(len((Path(d)/'rpc.stdin').read_text().splitlines()),2)

    def test_invalid_configuration_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'not-created'
            for extra in [{'timeout_s':float('nan')},{'interval_ms':True},{'interval_ms':1},{'rss_limit_bytes':0},{'text_only':True,'encoder_config':'x'}]:
                with self.subTest(extra=extra),self.assertRaises(ValueError):
                    scale.run(sys.executable,sys.executable,sys.executable,'0'*64,out,**extra)
                self.assertFalse(out.exists())

    def test_existing_output_and_snapshot_identity_guard(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'existing';out.mkdir();sentinel=out/'keep';sentinel.write_text('unchanged')
            snapshot=Path(d)/'snapshot';snapshot.write_bytes(b'fixed bytes')
            digest=scale.rc.sha256_file(snapshot)
            with patch.object(scale,'process_table',return_value={}):
                with self.assertRaisesRegex(ValueError,'SHA-256 mismatch'):
                    scale.run(sys.executable,sys.executable,snapshot,'0'*64,Path(d)/'new')
                with self.assertRaises(FileExistsError):
                    scale.run(sys.executable,sys.executable,snapshot,digest,out)
            self.assertEqual(sentinel.read_text(),'unchanged')
            self.assertEqual(list(out.iterdir()),[sentinel])
            self.assertFalse((Path(d)/'new').exists())


if __name__=='__main__':unittest.main()
