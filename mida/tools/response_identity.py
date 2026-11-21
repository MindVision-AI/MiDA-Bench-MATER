"""Attach the scene ID to temporal errors from older tool responses."""
from copy import deepcopy
from pathlib import Path
from mida.tools.runtime import canonical, digest
from mida.tools.surface_water import TOOL


class TemporalResponseIdentity:
    def __init__(self, session, config, output):
        self.session = session
        self.case_id = config['case_id']
        if not isinstance(self.case_id, str) or not self.case_id:
            raise ValueError('bound_nonempty_episode_identity_required')
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)

    def tools(self):
        return self.session.tools()

    def dispatch(self, name, arguments):
        # Only the old temporal endpoint owns this broken failure branch.
        own_detail = (name == 'evidence.read_detail' and isinstance(arguments, dict)
                      and arguments.get('evidence_ref') in getattr(self.session, 'receipts', {}))
        original_arguments = deepcopy(arguments)
        source = self.session.dispatch(name, arguments)
        assert arguments == original_arguments, 'arguments_mutated_by_executor'
        repair = (name == TOOL or own_detail) and isinstance(source, dict) and (
            source.get('status') == 'unavailable' and source.get('tool') == name and 'case_id' not in source)
        if not repair:
            return source
        result = {**deepcopy(source), 'case_id': self.case_id}
        assert {k: v for k, v in result.items() if k != 'case_id'} == source
        journal = {'tool': name, 'arguments': original_arguments,
            'source_response': source, 'source_response_sha256': digest(source),
            'outward_response': result, 'outward_response_sha256': digest(result),
            'added_fields': ['case_id'], 'changed_existing_fields': [],
            'availability_or_result_changed': False, 'automatic_retry': False}
        with (self.output/'RESPONSE_IDENTITY_REPAIRS.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(canonical(journal)+'\n')
        return result
