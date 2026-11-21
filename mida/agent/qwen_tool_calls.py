"""Parse one Qwen3.5 function call using parameter types from the tool catalog."""
from __future__ import annotations

import re

from mida.agent.tool_schema import (
    NativeToolProtocolError,
    _catalog_functions,
    _strict_json,
    validate_call,
)

OPEN_TOOL_CALL = "<tool_call>"
EXPECTED_STOP_TOKEN_TEXT = "</tool_call>"
_IDENTIFIER = r"[A-Za-z0-9_.-]+"
_FUNCTION = re.compile(r"\s*<function=(" + _IDENTIFIER + r")>(.*?)</function>\s*", re.S)
_PARAMETER = re.compile(r"\s*<parameter=(" + _IDENTIFIER + r")>(.*?)</parameter>", re.S)
_CONTROL = re.compile(r"</?(?:tool_call|function|parameter|tool_response|think)(?:[\s=>]|$)|<\|im_", re.I)


def _fail(code, details, raw):
    raise NativeToolProtocolError(code, details, raw=raw)


def _parameter_value(value, schema, raw):
    kind = schema.get("type")
    if kind == "string":
        return value.strip()
    # Official Jinja uses |string for scalar bool/None, unlike array/object
    # values which use |tojson. Accept only those exact native/JSON literals.
    if kind == "boolean":
        literals = {"True": True, "False": False, "true": True, "false": False}
        if value.strip() not in literals:
            _fail("invalid_arguments", "Expected a native or JSON boolean literal", raw)
        return literals[value.strip()]
    if kind == "null" and value.strip() == "None":
        return None
    if kind not in {"array", "object", "number", "integer", "boolean", "null"}:
        _fail("invalid_tool_registry", "Each native parameter needs an explicit supported type", raw)
    return _strict_json(value.strip())


def parse_turn(text, *, tool_catalog=None, max_calls=1):
    """Parse an entire non-thinking Qwen3.5 turn against its actual registry.

    A leading *empty* think block emitted by the official non-thinking template
    is accepted as control syntax, not reasoning. Nonempty thinking, malformed
    control tags, old JSON calls and partial/multiple calls fail closed. A
    controller must not turn a rejection into negative disaster evidence.
    """
    if type(max_calls) is not int or max_calls != 1:
        _fail("invalid_protocol_configuration", "The native tool protocol permits exactly one call per turn", text)
    if not isinstance(text, str) or not text.strip():
        _fail("empty_output", "Nonempty assistant output required", text)
    body = text.strip()
    if body.endswith("<|im_end|>"):
        body = body[:-len("<|im_end|>")].rstrip()
    if body.startswith("<think>"):
        think = re.match(r"<think>(.*?)</think>\s*", body, re.S)
        if think is None or think.group(1).strip():
            _fail("unexpected_reasoning", "Only the template's empty non-thinking prefix is allowed", text)
        body = body[think.end():]
    if not body:
        _fail("empty_output", "Only template control tokens were returned", text)
    if body.count(OPEN_TOOL_CALL) != body.count(EXPECTED_STOP_TOKEN_TEXT):
        _fail("unclosed_tool_call", "Unbalanced native tool-call delimiters", text)
    count = body.count(OPEN_TOOL_CALL)
    if not count:
        if _CONTROL.search(body) or re.search(r'"(?:action|name|tool_calls)"\s*:', body):
            _fail("protocol_mismatch", "Malformed/native control syntax or custom tool JSON in final output", text)
        return {"kind": "final", "text": body}
    if count != 1:
        _fail("multi_call_protocol_error", "One call per turn; none executed", text)
    prefix, remainder = body.split(OPEN_TOOL_CALL, 1)
    payload, suffix = remainder.split(EXPECTED_STOP_TOKEN_TEXT, 1)
    if suffix.strip():
        _fail("trailing_content", "No assistant content may bypass the pending tool execution", text)
    if _CONTROL.search(prefix):
        _fail("reserved_delimiter", "Unexpected control syntax before tool call", text)
    function = _FUNCTION.fullmatch(payload)
    if function is None:
        _fail("protocol_mismatch", "Expected complete Qwen3.5 function markup, not old JSON", text)
    functions = _catalog_functions(tool_catalog)
    name, parameters = function.groups()
    if name not in functions:
        _fail("unregistered_tool", f"Tool is not registered: {name}", text)
    schema = functions[name]
    properties = schema.get("properties", {})
    arguments, position = {}, 0
    while parameters[position:].strip():
        parameter = _PARAMETER.match(parameters, position)
        if parameter is None:
            _fail("malformed_parameters", "Unexpected text or incomplete parameter markup", text)
        key, value = parameter.groups()
        if key in arguments:
            _fail("duplicate_parameter", f"Repeated parameter: {key}", text)
        if key not in properties:
            _fail("invalid_arguments", f"Parameter is not explicitly registered: {key}", text)
        if _CONTROL.search(value):
            _fail("reserved_delimiter", "Nested control syntax in parameter", text)
        arguments[key] = _parameter_value(value, properties[key], text)
        position = parameter.end()
    try:
        call = validate_call(name, arguments, tool_catalog)
    except NativeToolProtocolError as error:
        raise NativeToolProtocolError(error.code, error.details, raw=text) from error
    return {"kind": "tool_calls", "calls": [call], "text": prefix.strip()}
