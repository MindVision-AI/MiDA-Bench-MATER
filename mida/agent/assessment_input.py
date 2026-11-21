"""Build executor inputs from selector decisions and the shared tool catalog."""
from copy import deepcopy
import json
from mida import protocol_ids
from mida.tools import english as en
from mida.agent import task_decisions as gate
from mida.tools.surface_water import SPEC

VERSION = "assessment_observations"
SUPPORTED_FORMATS = (VERSION, protocol_ids.ASSESSMENT_INPUT)

def function_catalog():
    return en.function_catalog()+[{'type':'function','function':{'name':SPEC['name'],'description':SPEC['description'],'parameters':deepcopy(SPEC['inputSchema'])}}]

def admit_public(request):
    en.assert_English_payload(request)
    if request.get('interface_version') not in SUPPORTED_FORMATS:raise ValueError('assessment_input_format_required')
    if len(request['messages'])!=2:raise ValueError('raw_input_only_no_teacher_messages')
    ctx=json.loads(request['messages'][1]['content'][0]['text'])
    if ctx['mission']!=en.standing_mission():raise ValueError('A_B_mission_mismatch')
    if request['tools']!=function_catalog():raise ValueError('same_complete_catalog_required')
    if ctx['task_activation']!={'status':'not_yet_evaluated','assessment_tasks':None}:raise ValueError('pending_A_required')
    forbidden={'targets','labels','known_positive_tasks','native_reference_facts','reference_Final','teacher_route','required_tools'}
    if forbidden & (set(request)|set(ctx)):raise ValueError('private_reference_not_allowed')
    return ctx

def bind_after_A(request,decision):
    admit_public(request)
    return gate.bind_B(request,decision)

def generation_request(request,messages,turn):
    if not 0<=turn<=8:raise ValueError('generation_budget_exceeded')
    en.assert_English_payload(request);en.assert_English_payload(messages)
    ctx=json.loads(request['messages'][1]['content'][0]['text'])
    tasks=ctx['task_activation']['assessment_tasks']
    if ctx['mission']!=en.standing_mission() or ctx['task_activation']['status']!='observed_nonempty' or not tasks:raise ValueError('observed_nonempty_gate_required')
    if request['tools']!=function_catalog() or messages[0]!=request['messages'][0]:raise ValueError('public_contract_changed')
    result=deepcopy(request);result['messages']=deepcopy(messages)
    result['messages'][0]['content']+=(f'\n\n[Runtime budget] Before this generation: {max(0,8-turn)} tool attempts and {9-turn} generations remain, including this one. Failed or duplicate tool attempts count toward the budget. All assistant prose and the Final must be in English.')
    if turn==8:
        from mida.tools.session import FINAL_POLICY
        result['tools']=[];result['generation_policy']=deepcopy(FINAL_POLICY)
        result['messages'][0]['content']+='\nThis generation is Final-only. Concisely summarize supported findings, recommendations, and unresolved items that affect the assessment. If evidence is missing, say so; do not invent a successful result.'
    return result
