"""Translate reproducible wire references to private, same-session receipts."""
from mida.tools.runtime import canonical, digest


def replace_references(value, references):
    if isinstance(value, dict):
        return {key: replace_references(child, references) for key, child in value.items()}
    if isinstance(value, list):
        return [replace_references(child, references) for child in value]
    if isinstance(value, str):
        return references.get(value, value)
    return value


class StableEvidenceSession:
    def __init__(self, session, case_id, output):
        self.session = session
        self.case_id = case_id
        self.output = output
        self.wire_to_native = {}
        self.native_to_wire = {}

    def tools(self):
        return self.session.tools()

    def dispatch(self, name, arguments):
        native_args = replace_references(arguments, self.wire_to_native)
        response = self.session.dispatch(name, native_args)
        native = response.get('evidence_ref')
        if response.get('status') == 'ok' and isinstance(native, str) and native not in self.native_to_wire:
            prefix, _, _ = native.rpartition('_')
            # Preserve the receipt format the model has seen while removing its session randomness.
            ordinal = len(self.native_to_wire) + 1
            public = prefix + '_' + digest([self.case_id, ordinal, name, arguments])[:24]
            if public in self.wire_to_native:
                raise ValueError('Duplicate wire evidence reference')
            self.native_to_wire[native] = public
            self.wire_to_native[public] = native
            row = {'case_id': self.case_id, 'tool': name, 'wire_ref': public, 'native_ref': native}
            with (self.output / 'EVIDENCE_REFERENCE_MAP.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(canonical(row) + '\n')
        return replace_references(response, self.native_to_wire)
