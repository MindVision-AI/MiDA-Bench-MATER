"""Condition-blind task review plus a separate Final-only location check."""
import argparse
import json
from pathlib import Path
from mida.agent.generators import APIClient
from mida.agent.prompts import TASKS
from mida.paths import ROOT,read,rows,save,sha,decode
from .content_review import RUBRIC,validate
from .final_location_review import validate as validate_location
from .final_text import final_sha256


def review(jobs_path,config_path,output):
    jobs=rows(jobs_path)
    keys=[(j['case_id'],j['task']) for j in jobs]
    if len(set(keys))!=len(keys):
        raise ValueError('Duplicate review task identity')
    for job in jobs:
        inp=job['input']
        if set(inp)!={'task','Final','S','primary','temporal','flags','environment_limited','environment_state'}:
            raise ValueError('Exact blind input schema required; exclude model and condition identity')
        if inp['task']!=job['task'] or job['task'] not in TASKS:
            raise ValueError('Review task identity mismatch')
        if type(inp['S']) is not bool or type(inp['environment_limited']) is not bool or not isinstance(inp['Final'],str):
            raise ValueError('Invalid review input types')
    dest=Path(output);dest.mkdir(parents=True,exist_ok=False)
    save(dest/'INPUT_LOCK.json',{'jobs_sha256':sha(jobs_path),'config_sha256':sha(config_path),
        'core_rubric_sha256':sha(ROOT/'prompts/content_review.txt'),
        'location_rubric_sha256':sha(ROOT/'prompts/final_location_review.txt')})
    client=APIClient(read(config_path))
    for i,job in enumerate(jobs):
        inp=job['input'];folder=dest/f'{i:05d}';folder.mkdir()
        # No report means deterministic omission, not an API attempt or pass.
        decision=location=None;correct=accepted=False
        if inp['Final'].strip():
            raw,_=client.post({'messages':[{'role':'system','content':RUBRIC},
                              {'role':'user','content':json.dumps(inp,ensure_ascii=False)}],'stream':False},folder/'core')
            choice=raw['choices'][0]
            if choice.get('finish_reason') not in ('stop','end_turn'):
                raise ValueError('Incomplete content review')
            decision=decode(choice['message']['content']);validate(decision,inp)
            correct=decision['decision']=='pass'
            # Typed temporal products use date/area/change/trend semantics,
            # not the spatial-location check for a current affected footprint.
            if correct and not inp['temporal']:
                locinput={'final_answer':inp['Final'],'tasks':[{'task_id':job['task']}]}
                raw,_=client.post({'messages':[{'role':'system','content':(ROOT/'prompts/final_location_review.txt').read_text()},
                                  {'role':'user','content':json.dumps(locinput,ensure_ascii=False)}],'stream':False},folder/'location')
                choice=raw['choices'][0]
                if choice.get('finish_reason') not in ('stop','end_turn'):
                    raise ValueError('Incomplete location review')
                location=decode(choice['message']['content']);validate_location(location,locinput)
                correct=location['tasks'][0]['pass']
            accepted=correct or bool(inp['environment_limited'] and decision['ELH_decision'] in ('supported_partial','appropriate_uncertainty'))
        row={'case_id':job['case_id'],'task':job['task'],'has_Final':bool(inp['Final']),
             'final_sha256':final_sha256(inp['Final']),
             'correct':correct,'accepted_handling':accepted,'evidence_sufficient':inp['S'],
             'content_review':decision,'location_review':location}
        save(folder/'DECISION.json',row)
        with (dest/'reviews.jsonl').open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        print(json.dumps({'reviewed':i+1,'total':len(jobs)}),flush=True)
    save(dest/'COMPLETION.json',{'tasks':len(jobs),'status':'review_complete','automatic_retry':False})


def main():
    p=argparse.ArgumentParser(description="Frozen blind content review and Final-only spatial check; may incur API charges.")
    p.add_argument('--jobs',required=True)
    p.add_argument('--config',required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args();review(a.jobs,a.config,a.output)


if __name__ == "__main__":
    main()
