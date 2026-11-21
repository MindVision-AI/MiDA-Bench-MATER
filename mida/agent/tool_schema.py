"""Validate tool-call arguments against the supported JSON schema subset."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import json
import math
import re
from typing import Any


class NativeToolProtocolError(ValueError):
    """A classified, fail-closed error; raw is retained for diagnosis."""

    def __init__(self, code: str, details: str, *, raw: Any = None):
        self.code, self.details, self.raw = code, details, raw
        super().__init__(f"{code}: {details}")


def _fail(code, details, raw=None):
    raise NativeToolProtocolError(code, details, raw=raw)


def _finite(value, *, code="invalid_arguments", path="arguments"):
    if isinstance(value, float) and not math.isfinite(value):
        _fail(code, f"{path} contains a nonfinite JSON number")
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                _fail(code, f"{path} contains a non-string JSON object key")
            _finite(child, code=code, path=f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _finite(child, code=code, path=f"{path}[{index}]")
    elif value is not None and not isinstance(value, (str, bool, int, float)):
        _fail(code, f"{path} is not a JSON value")


def _strict_json(raw):
    def unique(pairs):
        value = {}
        for key, child in pairs:
            if key in value:
                _fail("duplicate_json_key", f"Duplicate JSON key: {key}", raw)
            value[key] = child
        return value

    def constant(value):
        _fail("nonfinite_json", f"Nonfinite JSON literal: {value}", raw)

    try:
        value = json.loads(raw, object_pairs_hook=unique, parse_constant=constant)
    except NativeToolProtocolError:
        raise
    except (json.JSONDecodeError, TypeError, RecursionError) as error:
        _fail("invalid_json", str(error), raw)
    _finite(value, code="nonfinite_json", path="tool_call")
    return value


def _call_shape(call):
    if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
        _fail("invalid_call_shape", "Native call requires exactly name and arguments", call)
    if not isinstance(call["name"], str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", call["name"]):
        _fail("invalid_call_shape", "Tool name must be a nonempty registered identifier", call)
    if not isinstance(call["arguments"], dict):
        _fail("invalid_arguments", "Native arguments must be a JSON object, not an encoded string", call)
    _finite(call["arguments"])
    return deepcopy(call)


def _catalog_functions(catalog):
    if not isinstance(catalog, (list, tuple)):
        _fail("missing_tool_registry", "Pass the actual OpenAI-shaped tool definitions")
    functions = {}
    for definition in catalog:
        if (not isinstance(definition, dict) or definition.get("type") != "function"
                or not isinstance(definition.get("function"), dict)):
            _fail("invalid_tool_registry", "Expected type=function with a function object")
        function = definition["function"]
        name, parameters = function.get("name"), function.get("parameters")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in functions:
            _fail("invalid_tool_registry", "Tool names must be unique valid identifiers")
        if not isinstance(parameters, dict) or parameters.get("type") != "object":
            _fail("invalid_tool_registry", "Function parameters must be an object schema")
        functions[name] = parameters
    return functions


_SCHEMA_KEYS = {"type", "properties", "required", "additionalProperties", "items", "minItems", "maxItems",
                "uniqueItems", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minLength",
                "maxLength", "pattern", "format", "enum", "const", "description", "title", "default"}


def _validate_schema(value, schema, path="arguments"):
    """Small fail-closed JSON-schema subset used by the frozen local catalogs.

    Unsupported schema constraints are rejected, never silently ignored.  This
    is not presented as a complete JSON Schema implementation.
    """
    if not isinstance(schema, dict) or set(schema) - _SCHEMA_KEYS:
        _fail("invalid_tool_registry", f"Unsupported schema constraint at {path}")
    kind = schema.get("type")
    matches = {"object": isinstance(value, dict), "array": isinstance(value, list),
               "string": isinstance(value, str), "boolean": type(value) is bool,
               "integer": type(value) is int, "number": type(value) in (int, float),
               "null": value is None}
    if kind is not None and kind not in matches:
        _fail("invalid_tool_registry", f"Unsupported schema type at {path}: {kind}")
    if kind is not None and not matches[kind]:
        _fail("invalid_arguments", f"{path} must have type {kind}")
    if "enum" in schema and not any(type(value) is type(item) and value == item for item in schema["enum"]):
        _fail("invalid_arguments", f"{path} is not a permitted enum value")
    if "const" in schema and (type(value) is not type(schema["const"]) or value != schema["const"]):
        _fail("invalid_arguments", f"{path} differs from its fixed binding")
    if isinstance(value, dict):
        props, required = schema.get("properties", {}), schema.get("required", [])
        if (not isinstance(props, dict) or not isinstance(required, list)
                or any(not isinstance(key, str) for key in required) or len(required) != len(set(required))
                or set(required) - set(props)):
            _fail("invalid_tool_registry", f"Malformed object schema at {path}")
        missing = set(required) - set(value)
        if missing:
            _fail("invalid_arguments", f"{path} is missing required fields: {sorted(missing)}")
        for key, child in value.items():
            if key in props:
                _validate_schema(child, props[key], f"{path}.{key}")
            else:
                additional = schema.get("additionalProperties", True)
                if additional is False:
                    _fail("invalid_arguments", f"Unexpected field {path}.{key}")
                if isinstance(additional, dict):
                    _validate_schema(child, additional, f"{path}.{key}")
                elif additional is not True:
                    _fail("invalid_tool_registry", f"Invalid additionalProperties at {path}")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", math.inf):
            _fail("invalid_arguments", f"{path} violates item-count bounds")
        if schema.get("uniqueItems") and len({json.dumps(x, sort_keys=True) for x in value}) != len(value):
            _fail("invalid_arguments", f"{path} must contain unique items")
        if "items" in schema:
            for index, child in enumerate(value):
                _validate_schema(child, schema["items"], f"{path}[{index}]")
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0) or len(value) > schema.get("maxLength", math.inf):
            _fail("invalid_arguments", f"{path} violates string-length bounds")
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            _fail("invalid_arguments", f"{path} does not match the registered pattern")
        if "format" in schema:
            if schema["format"] != "date-time":
                _fail("invalid_tool_registry", f"Unsupported format at {path}")
            try:
                date = datetime.fromisoformat(value.replace("Z", "+00:00"))
                if date.tzinfo is None or "T" not in value:
                    raise ValueError("Timezone-aware date-time required")
            except ValueError:
                _fail("invalid_arguments", f"{path} must be a timezone-aware date-time")
    if type(value) in (int, float):
        for key, bad in (("minimum", lambda bound: value < bound), ("maximum", lambda bound: value > bound),
                         ("exclusiveMinimum", lambda bound: value <= bound),
                         ("exclusiveMaximum", lambda bound: value >= bound)):
            if key in schema and bad(schema[key]):
                _fail("invalid_arguments", f"{path} violates {key}")


def validate_call(name, arguments, tool_catalog):
    """Validate a parsed call against the actual catalog, without execution.

    A controller may turn a rejection into an explicitly marked executor-error
    observation.  It must not execute an unregistered or invalid call, count the
    error as negative disaster evidence, or silently repair the arguments.
    """
    call = _call_shape({"name": name, "arguments": arguments})
    functions = _catalog_functions(tool_catalog)
    if name not in functions:
        _fail("unregistered_tool", f"Tool is not registered: {name}", call)
    _validate_schema(arguments, functions[name])
    return call
