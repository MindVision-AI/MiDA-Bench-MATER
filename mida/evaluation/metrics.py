"""Aggregate trigger, evidence, and report metrics from evaluation records."""
from mida.agent.prompts import TASKS
from mida.evaluation.final_text import final_sha256
from mida.evaluation.scene_score import scene_score


def index(records, keys):
    result = {}
    for record in records:
        key = tuple(record[k] for k in keys)
        if key in result:
            raise ValueError('Duplicate scoring identity: ' + repr(key))
        result[key] = record
    return result


def ratio(x, n):
    return x / n if n else None


def average(values):
    xs = [x for x in values if x is not None]
    return sum(xs) / len(xs) if xs else None


def binary(tp, fp, fn, tn):
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
                f1=ratio(2*tp, 2*tp+fp+fn), fpr=ratio(fp, fp+tn),
                accuracy=ratio(tp+tn, tp+fp+fn+tn))


def evaluate(references, predictions, reviews, *, allow_legacy_reviews=False):
    refs = index(references, ('case_id',))
    pred = index(predictions, ('case_id',))
    judges = index(reviews, ('case_id', 'task'))
    if not refs or refs.keys() != pred.keys():
        raise ValueError('Predictions must cover the complete reference split exactly')
    expected = set()
    counts = {t: [0,0,0,0] for t in TASKS}
    per_task = {t: {'positive_tasks':0, 'evidence':0, 'completion':0} for t in TASKS}
    finals=[]; elhs=[]; scene_rows=[]; valid_count=0; stops=0; negatives=0
    legacy_reviews = 0
    for (case,), reference in refs.items():
        labels = reference['labels']
        if set(labels) != set(TASKS) or any(type(v) is not bool for v in labels.values()):
            raise ValueError('All six boolean reference labels are required')
        positive = [t for t in TASKS if labels[t]]
        if 'known_positive_tasks' in reference and set(reference['known_positive_tasks']) != set(positive):
            raise ValueError('Reference task list and labels disagree')
        raw=pred[(case,)]; gate=raw.get('gate') or {}
        report_hash = final_sha256(raw.get('Final')) if positive else None
        valid=gate.get('status')=='valid'
        selected=gate.get('tasks') if valid else []
        if valid and (not isinstance(selected,list) or len(set(selected))!=len(selected) or set(selected)-set(TASKS)):
            raise ValueError('Invalid selected task set')
        valid_count+=valid
        js={}; hs={}
        for task in TASKS:
            gold=labels[task]; chosen=task in selected
            counts[task][0 if gold and chosen else 1 if chosen else 2 if gold else 3]+=1
            if not gold:
                continue
            expected.add((case,task))
            if (case,task) not in judges:
                raise ValueError('Missing review, including omitted/failed tasks: '+repr((case,task)))
            j=judges[(case,task)]
            for key in ('has_Final','correct','accepted_handling','evidence_sufficient'):
                if type(j.get(key)) is not bool:
                    raise ValueError('Boolean review field required: '+key)
            if j['has_Final'] != bool(raw.get('Final')):
                raise ValueError('Review and actual Final availability disagree')
            if 'final_sha256' not in j:
                if not allow_legacy_reviews:
                    raise ValueError(f'Missing final_sha256 for review {(case, task)!r}; '
                                     'use --allow-legacy-reviews only for independently verified archives')
                legacy_reviews += 1
            elif j['final_sha256'] != report_hash:
                raise ValueError(f'Review Final SHA-256 mismatch for case {case!r}, task {task!r}')
            if j['correct'] and (not j['has_Final'] or not j['accepted_handling'] or not j['evidence_sufficient']):
                raise ValueError('A strict pass requires a Final, sufficient evidence, and accepted handling')
            js[task]=j; hs[task]=j
            p=per_task[task]; p['positive_tasks']+=1
            p['evidence']+=bool(chosen and j['evidence_sufficient'])
            p['completion']+=bool(chosen and j['evidence_sufficient'] and j['correct'] and raw.get('Final'))
        final,elh,_,_=scene_score(positive,raw,js,hs)
        finals.append(final);elhs.append(elh)
        if not positive:
            negatives+=1;stops+=int(final)
        scene_rows.append({'case_id':case,'assessments':len(positive),'Final':final,'ELH':elh})
    if judges.keys()!=expected:
        raise ValueError('Extra or wrong-task reviews')
    task_metrics={}
    for task in TASKS:
        p=per_task[task]
        task_metrics[task]={**binary(*counts[task]), **p,
                           'KS':ratio(p['evidence'],p['positive_tasks']),
                           'SC':ratio(p['completion'],p['positive_tasks'])}
    total=[sum(c[i] for c in counts.values()) for i in range(4)]
    positives=len(expected)
    return {
        'scenes':len(refs),'positive_scenes':len(refs)-negatives,'negative_scenes':negatives,
        'positive_task_units':positives,'micro':binary(*total),
        'macro':{k:average(m[k] for m in task_metrics.values()) for k in ('precision','recall','f1','fpr','accuracy','KS','SC')},
        'KS':ratio(sum(p['evidence'] for p in per_task.values()), positives),
        'SC':ratio(sum(p['completion'] for p in per_task.values()), positives),
        'Final':average(finals),'ELH':average(elhs),
        'output_validity':valid_count/len(refs),'correct_stop_rate':ratio(stops,negatives),
        'per_task':task_metrics,'per_scene':scene_rows,
        'legacy_reviews_without_final_sha256': legacy_reviews,
        'semantic_review_required':True,'aggregation':'all evaluation scenes',
    }
