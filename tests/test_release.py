"""Synthetic contract/regression tests. No benchmark examples or credentials."""
import asyncio
import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from mida.agent import assessment_input
from mida.agent.prompts import TASKS, standing_mission, tool_catalog
from mida.paths import ROOT, read, rows, save, sha
from mida.data import public_only, load_bundle
from mida.evaluation.final_text import final_sha256
from mida.evaluation.metrics import evaluate
from mida.agent.runner import run, validate_gate


def gate(selected):
    return {'status':'valid','tasks':[t for t in TASKS if t in selected],
            'decisions':{t:'yes' if t in selected else 'no' for t in TASKS}}


def fixture():
    refs=[];pred=[];reviews=[]
    for i,tasks in enumerate([TASKS[:1],TASKS[1:4],()]):
        case='synthetic-'+str(i)
        refs.append({'case_id':case,'labels':{t:t in tasks for t in TASKS}})
        pred.append({'case_id':case,'gate':gate(tasks),'status':'completed' if tasks else 'gate_empty_no_B',
                     'B_entered':bool(tasks),'Final':'Synthetic report' if tasks else None})
        for j,t in enumerate(tasks):
            reviews.append({'case_id':case,'task':t,'has_Final':True,'correct':j==0,
                            'final_sha256':final_sha256(pred[-1]['Final']),
                            'accepted_handling':True,'evidence_sufficient':True})
    return refs,pred,reviews


def template(case='synthetic-episode'):
    return {'id':case,'case_id':case,'split':'TEST','interface_version':assessment_input.VERSION,
            'tools':tool_catalog(),'messages':[
                {'role':'system','content':(ROOT/'prompts/executor_guide.txt').read_text().strip()},
                {'role':'user','content':[{'type':'text','text':json.dumps({'mission':standing_mission(),
                    'task_activation':{'status':'not_yet_evaluated','assessment_tasks':None}})}]}]}


class MetricTests(unittest.TestCase):
    def test_scene_vs_task_denominator(self):
        r=evaluate(*fixture())
        self.assertAlmostEqual(r['Final'],7/9)
        self.assertEqual(r['SC'],.5)
        self.assertEqual(r['ELH'],1.)
        self.assertEqual(r['micro']['f1'],1.)

    def test_invalid_empty_is_not_correct_stop(self):
        r,p,j=fixture();p[-1]['gate']={'status':'invalid','tasks':None}
        p[-1]['status']='gate_error_no_B'
        s=evaluate(r,p,j)
        self.assertEqual(s['correct_stop_rate'],0.)
        self.assertAlmostEqual(s['output_validity'],2/3)

    def test_report_after_execution_is_not_mater_stop(self):
        refs, predictions, reviews = fixture()
        predictions[-1].update(gate=gate(TASKS[:1]), status='completed',
                               B_entered=True, Final='No action needed.')
        self.assertEqual(evaluate(refs, predictions, reviews)['correct_stop_rate'], 0.)

    def test_missing_final_not_credited(self):
        r,p,j=fixture();p[0]['Final']=None
        j[0].update(has_Final=False,correct=False,accepted_handling=False,final_sha256=final_sha256(''))
        s=evaluate(r,p,j)
        self.assertAlmostEqual(s['Final'],4/9)
        self.assertEqual(s['SC'],.25)

    def test_replacing_final_rejects_old_review(self):
        refs, predictions, reviews = fixture()
        predictions[0]['Final'] += '\n'
        for allow_legacy in (False, True):
            with self.subTest(allow_legacy=allow_legacy):
                with self.assertRaisesRegex(ValueError, 'Final SHA-256 mismatch.*synthetic-0'):
                    evaluate(refs, predictions, reviews, allow_legacy_reviews=allow_legacy)

    def test_legacy_review_requires_explicit_opt_in(self):
        refs, predictions, reviews = fixture()
        original = evaluate(refs, predictions, reviews)
        del reviews[0]['final_sha256']
        with self.assertRaisesRegex(ValueError, 'Missing final_sha256.*synthetic-0'):
            evaluate(refs, predictions, reviews)
        archived = evaluate(refs, predictions, reviews, allow_legacy_reviews=True)
        self.assertEqual(archived['legacy_reviews_without_final_sha256'], 1)
        self.assertEqual(archived['Final'], original['Final'])
        self.assertEqual(archived['SC'], original['SC'])

    def test_missing_prediction_is_not_dropped(self):
        r,p,j=fixture()
        with self.assertRaises(ValueError):evaluate(r,p[:-1],j)

    def test_duplicate_prediction_rejected(self):
        r,p,j=fixture()
        with self.assertRaises(ValueError):evaluate(r,p+[p[0]],j)

    def test_missing_review_rejected(self):
        r,p,j=fixture()
        with self.assertRaises(ValueError):evaluate(r,p,j[:-1])

    def test_inconsistent_pass_rejected(self):
        r,p,j=fixture();j[0]['evidence_sufficient']=False
        with self.assertRaises(ValueError):evaluate(r,p,j)

    def test_extra_review_rejected(self):
        r,p,j=fixture();j.append({**j[0],'case_id':'unknown'})
        with self.assertRaises(ValueError):evaluate(r,p,j)

    def test_reference_unknown_rejected(self):
        r,p,j=fixture();r[0]['labels'][TASKS[-1]]=None
        with self.assertRaises(ValueError):evaluate(r,p,j)

    def test_frozen_final_arithmetic_regression(self):
        from mida.evaluation.scene_score import scene_score
        rng=random.Random(137)
        for _ in range(100):
            refs,pred,rev=fixture()
            for j in rev:
                j['correct']=rng.choice([True,False]);j['accepted_handling']=j['correct'] or rng.choice([True,False])
            expected=[]
            for ref,raw in zip(refs,pred):
                pos=[t for t in TASKS if ref['labels'][t]]
                ledger={j['task']:j for j in rev if j['case_id']==ref['case_id']}
                expected.append(scene_score(pos,raw,ledger,ledger))
            result=evaluate(refs,pred,rev)
            self.assertEqual(result['Final'],sum(v[0] for v in expected)/3)
            self.assertEqual(result['ELH'],sum(v[1] for v in expected)/3)


class ContractTests(unittest.TestCase):
    def test_archived_observation_formats_preserve_executor_requests(self):
        from mida import protocol_ids
        from mida.agent import temporal_input
        from mida.agent.executor_protocol import generation_request
        from mida.agent.scene_input import api

        for interface, archived in (
            (assessment_input, protocol_ids.ASSESSMENT_INPUT),
            (temporal_input, protocol_ids.TEMPORAL_INPUT),
        ):
            with self.subTest(interface=interface.VERSION):
                requests = []
                for label in (interface.VERSION, archived):
                    scene = dict(template(), interface_version=label)
                    self.assertIs(api(scene), interface)
                    bound = interface.bind_after_A(scene, gate(TASKS[:1]))
                    request = generation_request(bound, bound['messages'], 8)
                    self.assertEqual(request.pop('interface_version'), label)
                    requests.append(request)
                self.assertEqual(*requests)

    def test_paper_batches_sort_within_original_partitions(self):
        from mida.agent.selector import paper_batch_indices

        sizes = [(f'scene-{30 - i:02}', 100 + i % 2) for i in range(29)]
        batches = list(paper_batch_indices(sizes))
        self.assertEqual([len(batch) for batch in batches], [8, 2, 8, 2, 8, 1])
        self.assertEqual(sorted(i for batch in batches for i in batch), list(range(29)))
        for rank in range(3):
            partition = batches[2 * rank] + batches[2 * rank + 1]
            self.assertEqual(partition, sorted(range(rank, len(sizes), 3),
                                               key=lambda i: (-sizes[i][1], sizes[i][0])))

    def test_stable_evidence_translates_chained_and_nested_refs(self):
        from mida.tools.stable_evidence import StableEvidenceSession

        def exercise(output, suffix):
            source = 'e225_' + suffix * 24
            detail = 'temporal_detail306_' + suffix * 24
            raw = Mock()
            raw.dispatch.side_effect = [
                {'status': 'ok', 'evidence_ref': source, 'receipt_ref': source,
                 'result': {'value': 12, 'presentation': {'source_evidence_ref': source}}},
                {'status': 'ok', 'evidence_ref': detail, 'source_evidence_refs': [source],
                 'result': {'source_area_evidence_ref': source, 'unit': 'm2'}},
            ]
            session = StableEvidenceSession(raw, 'synthetic-scene', output)
            observation = session.dispatch('measure.task_assessment', {'case_id': 'synthetic-scene'})
            alias = observation['evidence_ref']
            self.assertNotEqual(alias, source)
            self.assertEqual(alias, observation['receipt_ref'])
            self.assertEqual(alias, observation['result']['presentation']['source_evidence_ref'])
            arguments = {'evidence_ref': alias, 'json_pointer': '/value', 'offset': 0, 'limit': 1}
            next_observation = session.dispatch('evidence.read_detail', arguments)
            raw.dispatch.assert_called_with('evidence.read_detail', {**arguments, 'evidence_ref': source})
            self.assertEqual(next_observation['source_evidence_refs'], [alias])
            self.assertEqual(next_observation['result']['source_area_evidence_ref'], alias)
            self.assertEqual(rows(output/'EVIDENCE_REFERENCE_MAP.jsonl')[0]['native_ref'], source)
            return observation, next_observation

        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            self.assertEqual(exercise(Path(first), 'a'), exercise(Path(second), 'b'))

    def test_full_catalog_unchanged(self):
        catalog=tool_catalog()
        self.assertEqual(len(catalog),14)
        self.assertEqual(catalog,read(ROOT/'prompts/tool_catalog.json'))
        self.assertEqual(len({t['function']['name'] for t in catalog}),14)

    def test_tool_evidence_is_english_before_validation(self):
        from mida.tools.english import assert_English_payload
        from mida.tools.evidence import NOTES, native_view, position
        from mida.tools.runtime import CACHED_TOOLS

        labels = position([1, 1], [9, 9], [0, 0, 9, 9])
        self.assertEqual(labels['centroid_zone_3x3'], 'upper-left')
        self.assertEqual(labels['bbox_overlaps_zones_3x3'][-1], 'lower-right')
        assert_English_payload(labels)
        for tool, note in NOTES.items():
            with self.subTest(tool=tool):
                wire = {'tool': tool, 'result': {}, 'evidence_guide': {
                    'status': {'measurement_available': True},
                }}
                result = native_view(wire)
                self.assertEqual(result['evidence_semantics'], note)
                assert_English_payload(result)

        wire = {'tool': CACHED_TOOLS[4], 'result': {'scopes': {
            'in_image': {'buffers_m': {'100': {}}},
            'whole_buffer': {'buffers_m': {'500': {}}},
        }}, 'evidence_guide': {'status': {'measurement_available': True}}}
        scopes = native_view(wire)['result']['scopes']
        self.assertEqual(scopes['in_image']['buffers_m']['100']['scope_label'],
                         '100 m buffer; image-covered portion')
        self.assertEqual(scopes['whole_buffer']['buffers_m']['500']['scope_label'],
                         '500 m buffer; whole buffer, including outside the image')

    def test_shared_mission_unchanged(self):
        from mida.tools.english import standing_mission as original
        self.assertEqual(standing_mission(),original())

    def test_model_input_label_leak_rejected(self):
        with self.assertRaises(ValueError):public_only({'messages':[{'content':'{"labels": {}}'}]})

    def test_binding_uses_actual_six_decisions(self):
        from mida.agent.assessment_input import bind_after_A
        g=gate(TASKS[:2]);validate_gate(g)
        bound=bind_after_A(template(),g)
        ctx=json.loads(bound['messages'][1]['content'][0]['text'])
        self.assertEqual(ctx['task_activation']['assessment_tasks'],list(TASKS[:2]))
        g['tasks']=[]
        with self.assertRaises(ValueError):bind_after_A(template(),g)

    def test_empty_gate_cannot_start_executor(self):
        from mida.agent.assessment_input import bind_after_A
        self.assertIsNone(bind_after_A(template(),gate([])))

    def test_executor_batch_output_creates_missing_parent(self):
        from mida.agent.qwen_batch import BatchGenerator

        delegate = Mock(contract={})
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'executor' / 'batches'
            BatchGenerator(delegate, output)
            self.assertTrue(output.is_dir())
            with self.assertRaises(FileExistsError):
                BatchGenerator(delegate, output)

    def test_executor_requires_trained_adapter(self):
        from mida.agent.generators import make_generator
        with tempfile.TemporaryDirectory() as d:
            config = Path(d) / 'executor.json'
            save(config, {'kind': 'local'})
            with self.assertRaisesRegex(ValueError, 'trained LoRA adapter'):
                make_generator(config, Path(d) / 'out')

    def test_executor_reaches_processor_with_verified_origin_and_metadata(self):
        from mida.agent import qwen_model
        from mida.agent.qwen_generation import LocalGenerator, PROCESSOR_FILES

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            origin_lock = root / 'MODEL_ORIGIN_LOCK.json'
            save(origin_lock, {'fixture': True})
            for name in PROCESSOR_FILES:
                (root / name).write_text(name)
            hashes = {name: sha(root / name) for name in PROCESSOR_FILES}
            backbone = Mock()
            backbone.to.return_value = backbone
            backbone.named_parameters.return_value = []
            backbone._validated_executor_origin = {'metadata_sha256': hashes}
            processor = Mock()
            processor.from_pretrained.side_effect = RuntimeError('reached processor')
            transformers = SimpleNamespace(AutoProcessor=processor, GenerationConfig=object)
            with patch.dict('os.environ'), patch.dict('sys.modules', {'torch': Mock(), 'transformers': transformers}), \
                    patch.object(qwen_model, 'load_generic_b', return_value=backbone) as load_base:
                with self.assertRaisesRegex(RuntimeError, 'reached processor'):
                    LocalGenerator(root, origin_lock, {}, device='cpu')
                self.assertEqual(load_base.call_args.args, (root, origin_lock))
                processor.from_pretrained.assert_called_once()
                (root / 'tokenizer.json').write_text('changed tokenizer')
                with self.assertRaisesRegex(ValueError, 'tokenizer/processor bytes changed'):
                    LocalGenerator(root, origin_lock, {}, device='cpu')

    def test_executor_transport_resolves_hash_bound_image(self):
        from PIL import Image
        from mida.agent.qwen_generation import _prepare_transport

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'fixture.png'
            Image.new('RGB', (2, 2)).save(path)
            image_ref = {'image_ref': 'fixture', 'phase': 'POST'}
            request = {
                'episode_handle': 'synthetic',
                'assets': [image_ref],
                'messages': [{'role': 'user', 'content': [{'type': 'image', **image_ref}]}],
            }
            registry = {'fixture': {**image_ref, 'episode_handle': 'synthetic',
                                    'path': str(path), 'sha256': sha(path)}}
            messages, images, bindings = _prepare_transport(request, registry)
            self.assertEqual(messages[0]['content'][0], {'type': 'image', 'image': str(path)})
            self.assertEqual(images[0].size, (2, 2))
            self.assertEqual(bindings, [{**image_ref, 'sha256': sha(path)}])
            self.assertEqual(request['messages'][0]['content'][0]['image_ref'], 'fixture')

    def test_final_turn_has_no_tools_and_same_budget(self):
        from mida.agent.assessment_input import bind_after_A,generation_request
        r=bind_after_A(template(),gate(TASKS[:1]))
        self.assertEqual(len(generation_request(r,r['messages'],0)['tools']),14)
        self.assertEqual(generation_request(r,r['messages'],8)['tools'],[])
        with self.assertRaises(ValueError):generation_request(r,r['messages'],9)

    def test_unknown_tool_is_not_repaired(self):
        from mida.agent.executor_protocol import outcome, parse_with_audit
        tools = tool_catalog()
        valid = {'text': '<tool_call>\n<function=measure.task_assessment>\n'
                         '<parameter=case_id>\nsynthetic-episode\n</parameter>\n'
                         '<parameter=task_id>\nbuilding_damage_assessment\n</parameter>\n'
                         '</function>\n</tool_call>'}
        parsed, _ = parse_with_audit(valid, tools)
        self.assertEqual(parsed['calls'][0]['name'], 'measure.task_assessment')
        invalid = {'text': valid['text'].replace('measure.task_assessment', 'invented.tool')}
        result = outcome({'tools': tools}, invalid, 0)
        self.assertEqual(result['kind'], 'feedback')
        self.assertTrue(result['observation']['not_executed'])
        self.assertNotIn('invented.tool', result['observation']['message'])

    def test_external_bundle_and_benchmark_dry_run(self):
        from mida.tools.evaluation_session import VERSION
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);req=template();case=req['case_id']
            save(p/'request.json',req)
            save(p/'runtime.json',{'case_id':case,'suite_split':'TEST_AUX_B',
                 'suite_version':VERSION,'allowed_case_ids':[case]})
            (p/'episodes.jsonl').write_text(json.dumps({'case_id':case,'executor_template':'request.json','runtime_config':'runtime.json'})+'\n')
            save(p/'manifest.json',{'format_version':1,'scene_count':1,'episodes':'episodes.jsonl','assets':[]})
            (p/'predictions.jsonl').write_text(json.dumps({'case_id':case,'gate':gate([])})+'\n')
            result=asyncio.run(run(p/'manifest.json',p/'unused-model.json',p/'out',p/'predictions.jsonl',dry_run=True))
            self.assertEqual(result['model_calls'],0)
            self.assertFalse((p/'out').exists())

    def test_fixed_evaluation_roster_without_preparation_record(self):
        from mida.agent.scene_input import validate_runtime_binding
        from mida.tools import runtime
        from mida.tools.evaluation_session import (
            SCENE_COUNT, SUPPORTED_SUITE_VERSIONS, EvaluationTestSession, runtime_session,
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'roster.json'
            ids = [f'synthetic-{i}' for i in range(SCENE_COUNT)]
            roster = [
                {'case_id': case, 'split': 'TEST_AUX_B', 'original_episode_id': f'original-{case}'}
                for case in ids
            ]
            save(path, roster)
            config = {
                'version': runtime.VERSION,
                'suite_split': 'TEST_AUX_B',
                'availability_policy': 'input_modality_uniform_or_on_demand_not_gold_selected',
                'suite_roster_ref': {'path': str(path), 'sha256': sha(path)},
                'allowed_case_ids': ids,
                'case_id': ids[0],
                'original_episode_id': roster[0]['original_episode_id'],
            }
            for i, suite_version in enumerate(SUPPORTED_SUITE_VERSIONS):
                with self.subTest(suite_version=suite_version):
                    config['suite_version'] = suite_version
                    validate_runtime_binding(template(ids[0]), config)
                    session = runtime_session(config, Path(d) / f'run-{i}')
                    self.assertEqual(len(session.tools()), 14)

            with self.assertRaisesRegex(ValueError, 'frozen_500_roster_required'):
                EvaluationTestSession({**config, 'allowed_case_ids': ids[:-1]})
            with self.assertRaisesRegex(ValueError, 'locked_unique_auxiliary_roster_required'):
                EvaluationTestSession({**config, 'allowed_case_ids': ids[::-1]})
            with self.assertRaisesRegex(ValueError, 'evaluation_original_identity_mismatch'):
                EvaluationTestSession({**config, 'original_episode_id': 'different-origin'})
            backend = EvaluationTestSession(config)
            save(path, roster[::-1])
            with self.assertRaisesRegex(ValueError, 'source_file_SHA_changed'):
                backend.validate_suite_again()

    def test_tampered_asset_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'asset.txt').write_text('synthetic')
            (p/'episodes.jsonl').write_text('{"case_id":"synthetic"}\n')
            save(p/'manifest.json',{'format_version':1,'scene_count':1,'episodes':'episodes.jsonl',
                  'assets':[{'path':'asset.txt','sha256':'0'*64}]})
            with self.assertRaises(ValueError):load_bundle(p/'manifest.json')

    def test_b_training_plan_retained(self):
        from mida.training.executor import update_plan,partition
        from collections import Counter
        data=[{'id':f'synthetic-{i}','tokens':100+i%37} for i in range(1099)]
        plan=update_plan(data)
        self.assertEqual(len(plan),246)
        for epoch in (1,2):
            groups=[g for g in plan if g['epoch']==epoch]
            self.assertEqual(Counter(x for g in groups for x in g['record_ids']),Counter(e['id'] for e in data))
        for group in plan:
            self.assertEqual(Counter(x for r in range(3) for x in partition(group,r)),Counter(group['record_ids']))


if __name__=='__main__':unittest.main()
