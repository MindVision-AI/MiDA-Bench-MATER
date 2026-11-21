"""Validate the report-only location check for warranted MATER assessments."""


def validate(answer, inp):
    assert set(answer) == {'tasks'}
    results = answer['tasks']
    targets = inp['tasks']
    assert len(results) == len(targets)
    assert {r['task_id'] for r in results} == {t['task_id'] for t in targets}
    for result in results:
        for key in ('pass', 'extent_ok', 'location_ok', 'scope_ok'):
            assert type(result[key]) is bool
        assert not result['pass'] or (result['extent_ok'] and result['location_ok'] and result['scope_ok'])
        assert isinstance(result['quote'], str) and result['quote'] in inp['final_answer']
        assert not result['pass'] or bool(result['quote'])
        assert isinstance(result['reason'], str)
