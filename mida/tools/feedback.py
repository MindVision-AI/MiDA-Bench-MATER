"""Generic API errors and finite stopping, without scene plans or auto-repair."""
from copy import deepcopy
import re
from mida import protocol_ids
from mida.tools import catalog_runtime as old
from mida.agent import qwen_tool_calls as syntax
from mida.agent.tool_schema import NativeToolProtocolError, _catalog_functions, _strict_json, validate_call, _call_shape

VERSION = protocol_ids.FEEDBACK_RESPONSE
PATH_DESCRIPTION = ('Exactly three native keys relative to each report.consequences: '
    '[category_key, subcategory_key, quantity_key], i.e. consequences[category_key][subcategory_key][quantity_key]. '
    'Do not include reports, report indices, or consequences itself. Choose keys and their unit from the returned reports; no metric is preselected.')


def catalog():
    result = old.catalog()
    for tool in result:
        props = tool['inputSchema']['properties']
        if 'native_path' in props:
            props['native_path']['description'] = PATH_DESCRIPTION
    return result


def function_catalog():
    return [{'type':'function','function':{'name':t['name'],'description':t['description'],'parameters':t['inputSchema']}} for t in catalog()]


def normalize_syntax(raw, tools, protocol='qwen35_native'):
    """Decode one unambiguous call. Schema checks occur in the guarded executor.

    No fixing names/values, dropping extra parameters, choosing metrics or
    permitting multiple calls. Malformed control syntax/JSON still fails closed.
    """
    functions = _catalog_functions(tools)
    if protocol == 'function_message':
        message = raw.get('message')
        if not isinstance(message,dict):
            raise NativeToolProtocolError('missing_provider_message','Expected assistant message')
        text, calls = message.get('content') or '', message.get('tool_calls') or []
        if not isinstance(text,str):
            raise NativeToolProtocolError('unsupported_content_shape','Text must be a string')
        if not calls:
            if not text.strip():
                raise NativeToolProtocolError('empty_output','No text or call')
            return {'kind':'final','text':text.strip()}
        if len(calls) != 1 or calls[0].get('type') != 'function' or not isinstance(calls[0].get('function'),dict):
            raise NativeToolProtocolError('invalid_call_shape','Exactly one function call required')
        fn = calls[0]['function']
        args = fn.get('arguments')
        args = _strict_json(args) if isinstance(args,str) else args
        call = _call_shape({'name':fn.get('name'),'arguments':args})
        if call['name'] not in functions:
            raise NativeToolProtocolError('unregistered_tool','Tool is not registered')
        return {'kind':'tool_calls','text':text,'calls':[call]}
    if protocol != 'qwen35_native':
        raise NativeToolProtocolError('unsupported_provider_protocol',protocol)
    text = raw.get('text')
    if not isinstance(text,str) or not text.strip():
        raise NativeToolProtocolError('empty_output','Nonempty text required')
    body = text.strip()
    if body.endswith('<|im_end|>'):
        body = body[:-len('<|im_end|>')].rstrip()
    if body.startswith('<think>'):
        prefix = re.match(r'<think>(.*?)</think>\s*',body,re.S)
        if prefix is None or prefix.group(1).strip():
            raise NativeToolProtocolError('unexpected_reasoning','Only empty template prefix allowed')
        body = body[prefix.end():]
    if '<tool_call>' not in body:
        return syntax.parse_turn(text,tool_catalog=tools,max_calls=1)
    if body.count('<tool_call>') != 1 or body.count('</tool_call>') != 1:
        raise NativeToolProtocolError('malformed_or_multiple_calls','Exactly one complete call required')
    prefix, rest = body.split('<tool_call>',1)
    payload, suffix = rest.split('</tool_call>',1)
    if suffix.strip() or syntax._CONTROL.search(prefix):
        raise NativeToolProtocolError('reserved_or_trailing_content','No control-prefix or trailing content allowed')
    fn = syntax._FUNCTION.fullmatch(payload)
    if fn is None:
        raise NativeToolProtocolError('protocol_mismatch','Complete native function markup required')
    name, parameters = fn.groups()
    if name not in functions:
        raise NativeToolProtocolError('unregistered_tool','Tool is not registered')
    props, args, pos = functions[name].get('properties',{}), {}, 0
    while parameters[pos:].strip():
        param = syntax._PARAMETER.match(parameters,pos)
        if param is None:
            raise NativeToolProtocolError('malformed_parameters','Complete parameter markup required')
        key,value = param.groups()
        if key in args or syntax._CONTROL.search(value):
            raise NativeToolProtocolError('duplicate_or_nested_parameter','Ambiguous parameter encoding')
        # Unknown parameter text is retained verbatim, rejected by schema, never
        # passed to a backend. Registered values use the unchanged native codec.
        args[key] = syntax._parameter_value(value,props[key],text) if key in props else value.strip()
        pos = param.end()
    return {'kind':'tool_calls','text':prefix.strip(),'calls':[_call_shape({'name':name,'arguments':args})]}


class FeedbackSession(old.APSession):
    def __init__(self,backend):
        super().__init__(backend)
        self.feedback_attempts = set()

    def tools(self):
        return catalog()

    def dispatch(self,name,arguments):
        original = deepcopy(arguments)
        key = old.base.digest([name,arguments])
        backend_called = False
        try:
            if key in self.feedback_attempts:
                raise NativeToolProtocolError('identical_call_already_attempted','This exact call has already been attempted; it will not be executed again.')
            self.feedback_attempts.add(key)
            validate_call(name,arguments,function_catalog())
        except NativeToolProtocolError as exc:
            response = {'version':VERSION,'case_id':self.case_id,'tool':name,'status':'unavailable',
                'reason':exc.code,'execution_kind':'not_executed','new_model_calls':0,'new_detector_calls':0,
                'interface_feedback':{'message':exc.details,'arguments_changed':False,'automatic_retry':False}}
        else:
            backend_called = True
            response = super().dispatch(name,deepcopy(arguments))
        if response['status'] != 'ok':
            feedback = response.setdefault('interface_feedback',{})
            feedback.update(arguments_changed=False,automatic_retry=False)
            reason = response.get('reason')
            if reason == 'invalid_arguments' and name == old.base.EVOLUTION:
                feedback['parameter_semantics'] = PATH_DESCRIPTION
            if reason == 'KeyError' and name == old.base.CAPACITY:
                feedback['message'] = 'The supplied receipt lacks the required candidate_footprint_area quantity. This operation requires a metric area receipt, not a road-impact record. No capacity was computed.'
            elif reason == 'KeyError' and name == old.base.DETAIL:
                feedback['message'] = 'The JSON Pointer was not found relative to this receipt result. Do not prefix /result; an empty pointer selects the root. No detail was returned.'
            elif reason == 'evidence_tool_dependency_mismatch':
                feedback['message'] = 'The receipt is from an incompatible operation. Check the declared input receipt type; changing the receipt text does not change its type. Nothing was computed.'
            elif reason == 'compatible_public_record_unavailable':
                feedback['message'] = 'No compatible record exists for this requested operation and selector in the frozen scene cache. Repeating the same query cannot supply it. This is missing evidence, not a negative disaster finding.'
            feedback['not_disaster_evidence'] = True
        if self.output is not None:
            with (self.output/'FEEDBACK_CALLS.jsonl').open('a') as stream:
                stream.write(old.base.canonical({'tool':name,'arguments':original,'backend_called':backend_called,
                    'model_response':response,'response_sha256':old.base.digest(response),'automatic_retry':False})+'\n')
        assert arguments == original
        return response
