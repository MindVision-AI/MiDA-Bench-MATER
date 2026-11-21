"""Append-only correction: native empty units and explicit final-only policy.

No selection hints, substituted arguments, automatic retries or rewritten text.
"""
from copy import deepcopy
from mida import protocol_ids
from mida.tools import catalog_runtime as ap
from mida.tools import feedback as previous
from mida.agent.tool_schema import validate_call, NativeToolProtocolError

VERSION = protocol_ids.REPORT_RESPONSE


def catalog():
    result = previous.catalog()
    for t in result:
        if t['name'] == ap.base.EVOLUTION:
            t['inputSchema']['properties']['native_unit']['minLength'] = 0
            t['inputSchema']['properties']['native_unit']['description'] += (
                ' The empty string is valid only when it is the exact native unit in the returned report; do not invent a unit.')
    return result


def function_catalog():
    return [{'type': 'function', 'function': {'name': t['name'], 'description': t['description'],
             'parameters': t['inputSchema']}} for t in catalog()]


normalize_syntax = previous.normalize_syntax


class TerminalSession(previous.FeedbackSession):
    def tools(self):
        return catalog()

    def dispatch(self, name, arguments):
        # Nonempty units and all other operations follow the frozen path exactly.
        if name != ap.base.EVOLUTION or not isinstance(arguments, dict) or arguments.get('native_unit') != '':
            return super().dispatch(name, arguments)
        original = deepcopy(arguments)
        key = ap.base.digest([name, arguments])
        backend_called = False
        try:
            if key in self.feedback_attempts:
                raise NativeToolProtocolError('identical_call_already_attempted', 'This exact call has already been attempted; it will not be executed again.')
            self.feedback_attempts.add(key)
            validate_call(name, arguments, function_catalog())
            ap.base.require(ap.base.digest(self.config) == self.backend._config_sha and
                            ap.base.digest(self.assets) == self._assets_sha, 'frozen_runtime_config_changed')
            if self.config.get('suite_split'):
                ap.verify_suite(self.config)
            ap.base.require(key not in self._attempts, 'identical_call_already_attempted')
            self._attempts.add(key)
            backend_called = True
            # The same _call requires an exact path AND unit in the actual bound
            # report. Empty is not a wildcard, unknown, zero, or "person".
            response = self._call(name, deepcopy(arguments))
        except (ValueError, KeyError, IndexError, TypeError, OSError, OverflowError) as exc:
            reason = exc.code if isinstance(exc, NativeToolProtocolError) else (str(exc) if isinstance(exc, ValueError) else type(exc).__name__)
            response = {'version': VERSION, 'case_id': self.case_id, 'tool': name,
                'status': 'unavailable', 'reason': reason, 'execution_kind': 'not_executed',
                'new_detector_calls': 0, 'new_model_calls': 0,
                'interface_feedback': {'message': 'Use the exact returned three-key path and native unit, including an empty unit only if present. Nothing was substituted.',
                    'arguments_changed': False, 'automatic_retry': False, 'not_disaster_evidence': True}}
        record = {'sequence': len(self.journal) + 1, 'tool': name, 'arguments': original,
            'model_response': deepcopy(response), 'response_sha256': ap.base.digest(response),
            'teacher_order_enforced': False, 'automatic_retry': False}
        self.journal.append(record)
        if self.output is not None:
            with (self.output / 'AP_CALLS.jsonl').open('a') as stream:
                stream.write(ap.base.canonical(record) + '\n')
            with (self.output / 'FEEDBACK_CALLS.jsonl').open('a') as stream:
                stream.write(ap.base.canonical({**record, 'backend_called': backend_called}) + '\n')
        assert arguments == original
        return deepcopy(response)
