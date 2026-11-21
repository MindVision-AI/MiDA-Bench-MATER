from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse, json
from mida.data import load_bundle
p=argparse.ArgumentParser(description="Validate an external data manifest; never download or copy data.")
p.add_argument('--manifest',required=True)
a=p.parse_args()
m,root,episodes=load_bundle(a.manifest)
print(json.dumps({'status':'passed','scenes':len(episodes),'assets':len(m.get('assets',[])), 'data_copied':False}))
