"""Scene-normalized Final and evidence-limited handling scores."""


def scene_score(positive_tasks, raw, judgments, handling):
    """Each scene has weight one, irrespective of number of activated tasks."""
    if not positive_tasks:
        gate = raw.get('gate') or {}
        stopped = (raw.get('status') == 'gate_empty_no_B'
                   and gate.get('status') == 'valid' and gate.get('tasks') == []
                   and not raw.get('B_entered') and not raw.get('Final'))
        return float(stopped), float(stopped), 0, 0
    has_final = bool(raw.get('Final'))
    strict = sum(has_final and judgments[t]['has_Final']
                 and judgments[t]['correct'] is True for t in positive_tasks)
    relaxed = sum(has_final and handling[t]['has_Final']
                  and handling[t]['accepted_handling'] is True for t in positive_tasks)
    assert strict <= relaxed
    return strict / len(positive_tasks), relaxed / len(positive_tasks), strict, relaxed
