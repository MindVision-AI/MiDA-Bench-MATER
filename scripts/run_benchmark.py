from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse, asyncio, json
from mida.agent.runner import run
p=argparse.ArgumentParser(description="Run MATER with saved task-selector predictions and the local executor.")
p.add_argument('--manifest',required=True)
p.add_argument('--generator',required=True)
p.add_argument('--predictions', required=True, help='Saved task-selector predictions')
p.add_argument('--output',required=True)
p.add_argument('--dry-run',action='store_true')
a=p.parse_args()
print(json.dumps(asyncio.run(run(a.manifest,a.generator,a.output,a.predictions,dry_run=a.dry_run)),indent=2))
