from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mcp_background_profile as profile

RECEIPT = {'payload_equal': True, 'source_snapshot_id': 'blake3:'+'1'*64,
           'candidate_snapshot_id': 'blake3:'+'2'*64, 'payload_blake3': 'blake3:'+'3'*64,
           'rows': 2}


class BackgroundProfileTests(unittest.TestCase):
    def fixture(self, directory):
        root = Path(directory)
        source = root/'source'; source.write_bytes(b'source')
        candidate = root/'candidate'; candidate.write_bytes(b'candidate')
        receipt = root/'receipt.json'; receipt.write_text(json.dumps(RECEIPT))
        return (sys.executable, source, candidate, receipt,
                profile.rc.sha256_file(source), profile.rc.sha256_file(candidate))

    def test_rejects_unproven_same_identity_or_invalid_native_receipt(self):
        profile.validate_receipt(RECEIPT)
        for change in [{'payload_equal': False}, {'source_snapshot_id': RECEIPT['candidate_snapshot_id']},
                       {'payload_blake3': 'bad'}, {'rows': True}, {'rows': 0}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                profile.validate_receipt(dict(RECEIPT, **change))

    def test_invalid_inputs_never_create_output(self):
        with tempfile.TemporaryDirectory() as d:
            args = self.fixture(d); out = Path(d)/'new'
            for extra in [{'timeout_s': float('nan')}, {'interval_ms': True}, {'rss_limit_bytes': 0},
                          {'text_only': True, 'encoder_config': 'bad'}, {'query': ' '}]:
                with self.subTest(extra=extra), self.assertRaises(ValueError):
                    profile.run(*args, out, **extra)
                self.assertFalse(out.exists())

    def test_source_candidate_identity_and_create_new_guards(self):
        with tempfile.TemporaryDirectory() as d, patch.object(profile.scale, 'process_table', return_value={}):
            args = self.fixture(d); out = Path(d)/'out'
            bad = (*args[:5], '0'*64)
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                profile.run(*bad, out)
            self.assertFalse(out.exists())
            out.mkdir(); keep = out/'keep'; keep.write_text('unchanged')
            with self.assertRaises(FileExistsError):
                profile.run(*args, out)
            self.assertEqual(list(out.iterdir()), [keep])
            self.assertEqual(keep.read_text(), 'unchanged')

    def test_failed_arm_preserves_plan_and_failure_without_success_manifest(self):
        with tempfile.TemporaryDirectory() as d, patch.object(profile.scale, 'process_table', return_value={}):
            args = self.fixture(d); out = Path(d)/'out'
            with patch.object(profile, '_phase', side_effect=ValueError('measured failure')):
                with self.assertRaisesRegex(ValueError, 'measured failure'):
                    profile.run(*args, out)
            self.assertTrue((out/'plan.json').is_file())
            self.assertEqual(json.loads((out/'failure.json').read_text())['error'], 'measured failure')
            self.assertFalse((out/'summary.json').exists())
            self.assertFalse((out/'manifest.json').exists())

    def test_pipeline_result_rejects_transport_or_tool_errors_and_content_disagreement(self):
        with self.assertRaisesRegex(ValueError, 'JSON-RPC'):
            profile._values([{'response': {'error': {}}}])
        for raw in [{'isError': True}, {'structuredContent': {'state':'ready'},
                    'content': [{'type':'text','text':'{"state":"preparing"}'}]}]:
            with self.assertRaises(profile.mcp.MCPError):
                profile._values([{'response': {'result':raw}}])
        self.assertEqual(profile._values([{'response': {'result': {
            'isError':False,'structuredContent':{'state':'ready','failure':None}}}}]),
            [{'state':'ready','failure':None}])


if __name__ == '__main__':
    unittest.main()
