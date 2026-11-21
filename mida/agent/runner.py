"""Run assessment episodes from saved selector decisions."""
import json
from pathlib import Path
from mida.agent.task_decisions import validate_gate
from mida.paths import ROOT, read, rows, save, sha, resolve
from mida.data import load_bundle


async def run(manifest_path, generator_path, output, predictions_path, dry_run=False):
    from mida.agent.scene_input import api, validate_runtime_binding
    _,root,episodes=load_bundle(manifest_path)
    values=rows(predictions_path)
    predictions={value['case_id']:value['gate'] for value in values}
    if len(values)!=len(predictions) or set(predictions)!={episode['case_id'] for episode in episodes}:
        raise ValueError('Selector predictions must cover the exact complete split')
    for gate in predictions.values():
        validate_gate(gate)
    for e in episodes:
        template=read(resolve(e['executor_template'],root))
        api(template).admit_public(template)
        cfg=read(resolve(e['runtime_config'],root))
        validate_runtime_binding(template,cfg)
    if dry_run:
        return {'scenes':len(episodes),'public_admission':'passed','model_calls':0,'data_copied':False}
    dest=Path(output);dest.mkdir(parents=True,exist_ok=False)
    save(dest/'INPUT_LOCK.json',{'manifest_sha256':sha(manifest_path),'generator_sha256':sha(generator_path),
        'predictions_sha256':sha(predictions_path),
        'selector_config_sha256':None,
        'scenes':len(episodes),'automatic_retry':False})
    from mida.agent.executor import one_episode
    from mida.agent.generators import make_generator

    policy=ROOT/'configs/runtime/native.json'
    g=make_generator(generator_path,dest/'executor')
    values=[]
    try:
        for i,e in enumerate(episodes):
            folder=dest/'episodes'/f'{i:04d}';folder.mkdir(parents=True)
            gate=predictions[e['case_id']]
            validate_gate(gate)
            result=None; status='gate_error_no_B'
            if gate.get('status')=='valid':
                if not gate['tasks']:
                    status='gate_empty_no_B'
                else:
                    template=read(resolve(e['executor_template'],root))
                    bound=api(template).bind_after_A(template,gate)
                    result=await one_episode(bound,read(resolve(e['runtime_config'],root)),folder/'B',g,policy)
                    status=result['status']
            value={'case_id':e['case_id'],'gate':gate,'status':status,'B_entered':result is not None,
                   'Final':result.get('final') if result else None}
            save(folder/'FLOW_RESULT.json',value)
            with (dest/'predictions.jsonl').open('a') as stream:
                stream.write(json.dumps(value,ensure_ascii=False)+'\n')
            values.append(value)
            print(json.dumps({'completed':len(values),'total':len(episodes)}),flush=True)
        save(dest/'COMPLETION.json',{'scenes':len(values),'status':'inference_complete_not_scored'})
        return {'scenes':len(values),'status':'inference_complete_not_scored'}
    finally:
        if hasattr(g,'close'):
            g.close()
