"""MATER executor rollout and tool-transport verification."""
import asyncio
from copy import deepcopy
from datetime import timedelta
import os
from pathlib import Path
import sys
import time
from mida import protocol_ids
from mida.agent import episode_io as episode_io
from mida.agent.scene_input import admitted, catalog, validate_runtime_binding
from mida.tools.english import assert_English_payload
from mida.agent.executor_protocol import generation_request,outcome

P=Path(__file__).resolve().parents[2]


def verify(req,result):
    messages=deepcopy(req['messages']);events=result['events'];pos=calls=generations=attempts=feedbacks=0
    status=final=None
    def take(kind):
        nonlocal pos
        assert pos<len(events) and events[pos]['kind']==kind,(pos,kind)
        e=events[pos];pos+=1;return e
    for turn in range(9):
        current=generation_request(req,messages,turn)
        claim=take('generation_claim');assert claim['turn']==turn and claim['request_sha256']==episode_io.digest(current)
        raw=take('generation')['generation'];assert raw['request_sha256']==episode_io.digest(current)
        generations+=int(not raw.get('context_limit_before_model',False))
        action=outcome(current,raw,turn);assert take('transport_outcome')['outcome']==action
        if action['kind']=='stop':status=action['status'];break
        if action['kind']=='feedback':
            assert take('protocol_feedback')['observation']==action['observation']
            messages.append({'role':'user','content':episode_io.canonical(action['observation'])})
            attempts+=1;feedbacks+=1;continue
        decision=action['decision']
        if action['kind']=='final':
            final=decision['text'];status='completed';messages.append({'role':'assistant','content':final});break
        call=action['call'];attempts+=1;cid=f'{protocol_ids.CALL_PREFIX}{turn}'
        messages.append({'role':'assistant','content':decision.get('text',''),'tool_calls':[
            {'id':cid,'type':'function','function':deepcopy(call)}]})
        assert take('MCP_claim')['call']==call
        returned=take('tool_return');assert returned['call']==call
        response=returned['response'];assert response['case_id']==req['case_id'] and response['tool']==call['name']
        assert_English_payload(response)
        messages.append({'role':'tool','tool_call_id':cid,'name':call['name'],'content':episode_io.canonical(response)});calls+=1
    else:status='generation_budget_exhausted'
    assert pos==len(events) and result['messages']==messages and result['status']==status and result['final']==final
    assert calls<=attempts<=8 and generations<=9
    assert result['training_updates']==0 and result['teacher_continuation_provided'] is False
    return {'status':status,'generation_calls':generations,'MCP_calls':calls,'nonfinal_attempts':attempts,
        'protocol_feedbacks':feedbacks,'additional_requests_outside_budget':0,'semantic_arguments_repaired':False}


async def one_episode(req,config,folder,generator,policy_path):
    from mcp import ClientSession,StdioServerParameters
    from mcp.client.stdio import stdio_client
    policy=episode_io.read(policy_path)
    protocol = policy.get('protocol')
    if protocol is None and policy.get('version') == protocol_ids.EXECUTOR_RUNTIME:
        protocol = 'native_tool_execution'
    assert protocol == 'native_tool_execution' and policy['protocol_feedback_within_budget']
    assert (policy['max_tool_calls'],policy['max_B_generations'],policy['max_new_tokens_per_generation'])==(8,9,2048)
    assert generator.contract['max_new_tokens']==2048 and not policy['automatic_retry']
    validate_runtime_binding(req,config);assert admitted(req)
    folder=Path(folder).resolve();folder.mkdir(parents=True,exist_ok=False)
    episode_io.write(folder/'INITIAL_REQUEST.json',req);episode_io.write(folder/'CONFIG.json',config);episode_io.write(folder/'EXECUTION_POLICY.json',policy)
    messages=deepcopy(req['messages']);events=[];status=final=None;started=time.monotonic()
    def event(e):events.append(e);episode_io.append(folder/'EVENTS.jsonl',e)
    server_args=['-B','-m',policy['evidence_endpoint'],'--config',str(folder/'CONFIG.json'),
        '--config-sha',episode_io.sha(folder/'CONFIG.json'),'--output',str(folder/'runtime')]
    if policy.get('stable_evidence_ids'):
        server_args.append('--stable-evidence-ids')
    params=StdioServerParameters(command=sys.executable,args=server_args,
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(P)+os.pathsep+os.environ.get('PYTHONPATH',''),'PYTHONDONTWRITEBYTECODE':'1'})
    with (folder/'MCP_STDERR.log').open('x') as log:
        async with stdio_client(params,errlog=log) as (rd,wr):
            async with ClientSession(rd,wr,read_timeout_seconds=timedelta(seconds=300)) as client:
                await client.initialize();listed=await client.list_tools()
                assert [{'name':t.name,'description':t.description,'inputSchema':t.inputSchema} for t in listed.tools]==catalog()
                for turn in range(9):
                    current=generation_request(req,messages,turn)
                    event({'kind':'generation_claim','turn':turn,'request_sha256':episode_io.digest(current),'automatic_retry':False})
                    raw=await asyncio.to_thread(generator.generate,current,folder/f'generation_{turn:02d}')
                    assert raw['request_sha256']==episode_io.digest(current)
                    event({'kind':'generation','turn':turn,'generation':raw})
                    action=outcome(current,raw,turn);event({'kind':'transport_outcome','turn':turn,'outcome':action})
                    if action['kind']=='stop':status=action['status'];break
                    if action['kind']=='feedback':
                        event({'kind':'protocol_feedback','turn':turn,'observation':action['observation'],'actual_MCP_calls':0})
                        messages.append({'role':'user','content':episode_io.canonical(action['observation'])});continue
                    decision=action['decision']
                    if action['kind']=='final':
                        final=decision['text'];status='completed';messages.append({'role':'assistant','content':final});break
                    call=action['call'];cid=f'{protocol_ids.CALL_PREFIX}{turn}'
                    messages.append({'role':'assistant','content':decision.get('text',''),'tool_calls':[
                        {'id':cid,'type':'function','function':deepcopy(call)}]})
                    event({'kind':'MCP_claim','turn':turn,'call':call,'automatic_retry':False})
                    tick=time.monotonic();sdk=await client.call_tool(call['name'],deepcopy(call['arguments']))
                    response=sdk.structuredContent
                    assert isinstance(response,dict) and response['case_id']==req['case_id'] and response['tool']==call['name']
                    assert_English_payload(response)
                    event({'kind':'tool_return','turn':turn,'call':call,'response':response,
                        'SDK_result':sdk.model_dump(mode='json'),'tool_seconds':time.monotonic()-tick})
                    messages.append({'role':'tool','tool_call_id':cid,'name':call['name'],'content':episode_io.canonical(response)})
                else:status='generation_budget_exhausted'
    result={'id':req['id'],'case_id':req['case_id'],'status':status,'final':final,'events':events,'messages':messages,
        'wall_seconds':time.monotonic()-started,'training_updates':0,'teacher_continuation_provided':False,
        'automatic_retry':False,'protocol_feedback_within_budget':True}
    episode_io.write(folder/'TERMINAL_PROOF.json',verify(req,result));episode_io.write(folder/'ROLLOUT.json',result);return result
