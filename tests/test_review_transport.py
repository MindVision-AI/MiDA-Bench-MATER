"""Review/API boundary checks use mocks only; no paid calls or real credentials."""
import io
from hashlib import sha256
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from mida.agent.generators import APIClient
from mida.agent.prompts import TASKS
from mida.evaluation.reviewer import review
from mida.paths import save,read


class ReviewTests(unittest.TestCase):
    def test_api_parameters_and_redacted_request(self):
        cfg={'model':'synthetic-model','parameters':{'temperature':0},'key_env':'SYNTHETIC_KEY','endpoint_env':'SYNTHETIC_ENDPOINT'}
        env={'SYNTHETIC_KEY':'synthetic-credential','SYNTHETIC_ENDPOINT':'https://example.invalid/v1/chat/completions'}
        captured=[]
        class Opener:
            def open(self,req,timeout):
                captured.append(req)
                return io.BytesIO(json.dumps({'choices':[]}).encode())
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,env),patch('urllib.request.build_opener',return_value=Opener()):
            client=APIClient(cfg)
            client.post({'messages':[],'model':'wrong-inherited-model','reasoning_effort':'none'},Path(d)/'call')
            payload=json.loads(captured[0].data)
            self.assertEqual(payload['model'],'synthetic-model')
            self.assertEqual(payload['max_completion_tokens'],2048)
            self.assertNotIn('reasoning_effort',payload)
            self.assertNotIn(env['SYNTHETIC_KEY'],(Path(d)/'call/REQUEST_REDACTED.json').read_text())

    def test_temporal_scope_does_not_require_spatial_location_audit(self):
        task=TASKS[3];final='Water areas increased across the three dates.'
        decision={'decision':'pass','extent_ok':True,'location_ok':True,'scope_ok':True,
                  'quote':final,'reason':'Synthetic check','ELH_decision':None,'ELH_quote':None,'ELH_reason':None}
        job={'case_id':'synthetic','task':task,'input':{'task':task,'Final':final,'S':True,
             'primary':[],'temporal':[{'synthetic':True}],'flags':[],
             'environment_limited':False,'environment_state':'typed_temporal_product_available'}}
        def fake_post(self,payload,folder):
            return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps(decision)}}]},0.
        env={'MIDA_API_KEY':'synthetic-credential','MIDA_API_ENDPOINT':'https://example.invalid/v1/chat/completions'}
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,env),patch.object(APIClient,'post',autospec=True,side_effect=fake_post) as post:
            p=Path(d);(p/'jobs.jsonl').write_text(json.dumps(job)+'\n');save(p/'judge.json',{'model':'synthetic'})
            review(p/'jobs.jsonl',p/'judge.json',p/'result')
            self.assertEqual(post.call_count,1)
            self.assertTrue(read(p/'result/00000/DECISION.json')['correct'])

    def test_spatial_report_uses_task_only_location_review(self):
        task = TASKS[0]
        final = 'In the northeast, damage exceeds 15% near São Paulo School.\n'
        decision = {'decision': 'pass', 'extent_ok': True, 'location_ok': True, 'scope_ok': True,
                    'quote': final, 'reason': 'Synthetic check', 'ELH_decision': None,
                    'ELH_quote': None, 'ELH_reason': None}
        location = {'tasks': [{'task_id': task, 'pass': True, 'extent_ok': True,
                               'location_ok': True, 'scope_ok': True,
                               'quote': 'In the northeast', 'reason': 'Concrete direction'}]}
        job = {'case_id': 'synthetic', 'task': task, 'input': {
            'task': task, 'Final': final, 'S': True, 'primary': [], 'temporal': [],
            'flags': [], 'environment_limited': False, 'environment_state': 'spatial',
        }}

        def response(value):
            return {'choices': [{'finish_reason': 'stop',
                                 'message': {'content': json.dumps(value)}}]}, 0.

        env = {'MIDA_API_KEY': 'synthetic-credential',
               'MIDA_API_ENDPOINT': 'https://example.invalid/v1/chat/completions'}
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, env), patch.object(
            APIClient, 'post', autospec=True, side_effect=[response(decision), response(location)],
        ) as post:
            p = Path(d)
            (p / 'jobs.jsonl').write_text(json.dumps(job) + '\n')
            save(p / 'judge.json', {'model': 'synthetic'})
            review(p / 'jobs.jsonl', p / 'judge.json', p / 'result')
            self.assertEqual(post.call_count, 2)
            payload = post.call_args.args[1]
            self.assertEqual(json.loads(payload['messages'][1]['content']),
                             {'final_answer': final, 'tasks': [{'task_id': task}]})
            ledger_row = json.loads((p / 'result/reviews.jsonl').read_text())
            self.assertTrue(ledger_row['correct'])
            self.assertEqual(ledger_row['final_sha256'], sha256(final.encode('utf-8')).hexdigest())


if __name__=='__main__':unittest.main()
