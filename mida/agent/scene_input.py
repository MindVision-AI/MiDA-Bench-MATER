"""Validate scene inputs and bind the main evaluation runtime."""
import json

from mida.tools import english as en
from mida.tools.evaluation_session import SUPPORTED_SUITE_VERSIONS
from mida.agent import temporal_input as temporal
from mida.agent import assessment_input as ordinary


def api(request):
    version = request.get('interface_version')
    if version in temporal.SUPPORTED_FORMATS:
        return temporal
    if version in ordinary.SUPPORTED_FORMATS:
        return ordinary
    raise ValueError('frozen_current_public_interface_required')


def admitted(request):
    context = json.loads(request['messages'][1]['content'][0]['text'])
    en.assert_English_payload(request)
    if context['mission'] != en.standing_mission() or request['tools'] != ordinary.function_catalog():
        raise ValueError('mission_or_catalog_changed')
    activation = context['task_activation']
    if activation['status'] != 'observed_nonempty' or not activation['assessment_tasks']:
        raise ValueError('observed_nonempty_actual_A_required')
    if {'labels', 'targets', 'native_reference', 'teacher_route'} & request.keys():
        raise ValueError('private_reference_in_request')
    return True


def validate_runtime_binding(request, config):
    assert request['case_id'] == config['case_id']
    if str(request.get('split', '')).startswith('TEST'):
        assert config.get('suite_split') == 'TEST_AUX_B'
        assert config.get('suite_version') in SUPPORTED_SUITE_VERSIONS
        assert request['case_id'] in config['allowed_case_ids']


def catalog():
    return [
        {"name": tool["function"]["name"], "description": tool["function"]["description"],
         "inputSchema": tool["function"]["parameters"]}
        for tool in ordinary.function_catalog()
    ]
