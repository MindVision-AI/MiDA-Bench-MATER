"""Bind dated observations to assessment requests."""
from copy import deepcopy
from mida import protocol_ids
from mida.agent import assessment_input as previous

VERSION = "temporal_observations"
SUPPORTED_FORMATS = (VERSION, protocol_ids.TEMPORAL_INPUT)
function_catalog = previous.function_catalog


def _previous_view(request):
    if request.get('interface_version') not in SUPPORTED_FORMATS:
        raise ValueError('temporal_input_format_required')
    value = deepcopy(request)
    value['interface_version'] = previous.VERSION
    return value


def admit_public(request):
    ctx = previous.admit_public(_previous_view(request))
    if 'frame_dates' in ctx:
        dates = ctx['frame_dates']
        images = [x for x in request['messages'][1]['content'] if x.get('type') == 'image']
        if len(dates) != len(images) or len(dates) < 3 or dates != sorted(set(dates)):
            raise ValueError('ordered_distinct_dates_for_all_frames_required')
        if [x['phase'] for x in images] != [f'DATE_{i+1}' for i in range(len(dates))]:
            raise ValueError('dated_image_order_mismatch')
        if any(d > ctx['decision_time'][:10] for d in dates):
            raise ValueError('future_observation_not_allowed')
    return ctx


def bind_after_A(request, decision):
    admit_public(request)
    result = previous.bind_after_A(_previous_view(request), decision)
    if result is not None:
        result['interface_version'] = request['interface_version']
    return result


def generation_request(request, messages, turn):
    result = previous.generation_request(_previous_view(request), messages, turn)
    result['interface_version'] = request['interface_version']
    return result
