from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
from mida.evaluation.metrics import evaluate
from mida.paths import rows,save,sha
p=argparse.ArgumentParser(description="Aggregate full-split Trigger/KS/Final/ELH/SC from frozen reviews.")
p.add_argument('--references',required=True)
p.add_argument('--predictions',required=True)
p.add_argument('--reviews',required=True)
p.add_argument('--expected-scenes',type=int,default=500)
p.add_argument('--allow-legacy-reviews',action='store_true',
               help='Allow missing Final hashes in independently verified archived reviews.')
p.add_argument('--output',required=True)
a=p.parse_args()
refs=rows(a.references)
if len(refs)!=a.expected_scenes: p.error('Reference count differs from --expected-scenes')
try:
    result=evaluate(refs,rows(a.predictions),rows(a.reviews),allow_legacy_reviews=a.allow_legacy_reviews)
except ValueError as exc:
    p.error(str(exc))
legacy=result['legacy_reviews_without_final_sha256']
if legacy:
    print(f'Warning: {legacy} archived review rows lack a Final SHA-256.',file=sys.stderr)
result['input_sha256']={k:sha(getattr(a,k)) for k in ('references','predictions','reviews')}
save(a.output,result)
print('Saved full-split scores:',a.output)
