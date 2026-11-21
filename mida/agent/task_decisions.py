"""Validate MATER's six typed decisions and bind them to execution."""
from copy import deepcopy
import json
from mida.agent.prompts import TASKS


def validate_gate(gate):
    if gate.get('status') != 'valid':
        return
    decisions = gate.get('decisions')
    if not isinstance(decisions, dict) or set(decisions) != set(TASKS):
        raise ValueError('All six actual predicted decisions must be retained')
    if any(v not in ('yes', 'no') for v in decisions.values()):
        raise ValueError('Decision values must be yes/no')
    if gate.get('tasks') != [t for t in TASKS if decisions[t] == 'yes']:
        raise ValueError('Decisions and ordered task list disagree')


def bind_B(template, gate):
    if gate.get('status') != 'valid':
        raise ValueError('invalid_gate_must_not_become_empty_or_enter_B')
    validate_gate(gate)
    if not gate['tasks']:
        return None
    result = deepcopy(template)
    context = json.loads(result['messages'][1]['content'][0]['text'])
    assert context['task_activation'] == {'status': 'not_yet_evaluated', 'assessment_tasks': None}
    context['task_activation'] = {
        'status': 'observed_nonempty', 'assessment_tasks': list(gate['tasks']),
    }
    result['messages'][1]['content'][0]['text'] = json.dumps(
        context, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False,
    )
    return result
