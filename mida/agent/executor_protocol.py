"""Parse native Qwen actions and handle format errors within the turn budget."""
from copy import deepcopy
import hashlib
import html
import re
from mida.tools.english import assert_English_payload,normalize_syntax
from mida.agent.tool_schema import validate_call
CALLISH=re.compile(r'"(?:action\w*|arguments|tool_calls)"\s*:')


TAG=re.compile(r'</?[A-Za-z][A-Za-z0-9_:.-]*(?:\s+[^<>]*)?\s*/?>')


FENCE=re.compile(r'```(?:[A-Za-z0-9_-]+)?')


def cosmetic(fragment):
    """Identify cosmetic text surrounding native tool-call markup."""
    remaining=html.unescape(fragment)
    remaining=TAG.sub('',remaining)
    remaining=FENCE.sub('',remaining)
    return not remaining.strip(' \t\r\n\ufeff`\'"{}<>')


def split_prefix(prefix):
    lines=prefix.splitlines(keepends=True)
    while lines and cosmetic(lines[-1]):
        # A closing fence belongs to earlier commentary, not to the action.
        if lines[-1].strip().startswith('```') and sum(s.count('```') for s in lines[:-1])%2:
            break
        if lines[-1].lstrip().startswith('</'):
            break
        lines.pop()
    kept=''.join(lines).rstrip()
    removed=prefix[len(kept):]
    assert cosmetic(removed)
    return kept,removed

GUIDE='''[Generic tool transport and error handling]
Use the model's native tool-call format and the registered parameter schemas for one tool request, or finish with a concise normal English report.
The controller may tolerate cosmetic wrapping outside a complete valid request. It never changes tool names or parameter values, fills missing parameters, chooses a route, or invents results.
An interface_error means the previous reply was rejected and nothing was executed. Correct its format or finish yourself; no scene answer or next tool is supplied.
Every rejected request consumes a generation and a non-final action slot within the existing budget. There are no extra hidden retries. Tool failure is not negative disaster evidence.
Use only the registered external tools. Commentary and provider/tool/skill traces are not verified execution results. All assistant text and arguments must be English.
When the tool catalog is empty, return only a normal English Final using existing evidence.
'''
CONTROL=re.compile(r'</?(?:tool_call|function|parameter|tool_response|think)(?:[\s=>]|$)|<\|im_',re.I)


def generation_request(req,messages,turn):
    from mida.agent.scene_input import api
    current=api(req).generation_request(req,messages,turn)
    current=deepcopy(current)
    current['messages'][0]['content']+='\n\n'+GUIDE
    return current


def parse_with_audit(raw,tools):
    assert_English_payload(raw.get('text',''))
    def checked(value):
        decision=normalize_syntax(value,tools,value.get('provider_protocol','qwen35_native'))
        if decision['kind']=='tool_calls':
            for call in decision['calls']:validate_call(call['name'],call['arguments'],tools)
        return decision
    try:decision=checked(raw)
    except ValueError as original:
        text=raw.get('text')
        if not isinstance(text,str):raise original
        body=text.strip()
        if body.endswith('<|im_end|>'):body=body[:-len('<|im_end|>')].rstrip()
        if body.count('<tool_call>')!=1 or body.count('</tool_call>')!=1:raise original
        a=body.index('<tool_call>');z=body.index('</tool_call>')+len('</tool_call>')
        if z<=a:raise original
        prefix,removed=split_prefix(body[:a]);suffix=body[z:]
        if CONTROL.search(prefix) or CALLISH.search(prefix) or re.search(r'<[^>\n]*$',prefix):raise original
        if not cosmetic(suffix):raise original
        payload=body[a:z]
        projected={'text':prefix+'\n\n'+payload if prefix else payload}
        decision=checked(projected)
        if decision['kind']!='tool_calls':raise original
        return decision,{'mode':'native_cosmetic_envelope','payload_sha256':hashlib.sha256(payload.encode()).hexdigest(),
            'removed_prefix_wrapper':removed,'removed_suffix_wrapper':suffix,'commentary_preserved':prefix,
            'payload_changed':False,'tool_arguments_changed':False}
    return decision,{'mode':'strict_native','raw_sha256':hashlib.sha256(raw['text'].encode()).hexdigest(),
        'tool_arguments_changed':False}


def feedback(turn):
    assert 0 <= turn < 8
    return {
        'message_type': 'interface_error',
        'status': 'rejected',
        'not_executed': True,
        'not_disaster_evidence': True,
        'generation_consumed': True,
        'action_slot_consumed': True,
        'remaining_B_generations': 8 - turn,
        'remaining_nonfinal_action_slots': 7 - turn,
        'message': (
            'The previous reply was not a valid single native tool request or plain English Final. '
            'No tool was executed. Use the model native tool-call format, the registered catalog and '
            'unchanged parameter schemas for one request, or finish with a normal English report. '
            'Do not include multiple requests. No scene answer or next tool is provided.'
        ),
    }


def outcome(req,raw,turn):
    if raw.get('context_limit_before_model'):return {'kind':'stop','status':'context_budget_exhausted'}
    if raw.get('token_limit_reached'):return {'kind':'stop','status':'token_limit'}
    try:decision,audit=parse_with_audit(raw,req['tools'])
    except ValueError:
        if turn==8:return {'kind':'stop','status':'invalid_output','code':'invalid_action_format'}
        return {'kind':'feedback','code':'invalid_action_format','observation':feedback(turn)}
    if decision['kind']=='final':return {'kind':'final','decision':decision,'normalization':audit,'status':'completed'}
    if turn==8:return {'kind':'stop','status':'final_only_violation'}
    return {'kind':'call','decision':decision,'normalization':audit,'call':decision['calls'][0]}
