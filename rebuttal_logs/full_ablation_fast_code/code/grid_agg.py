"""3-seed aggregate of the 8-variant grid. usage: python grid_agg.py <root containing */metrics.csv dirs>"""
import csv, glob, os, sys
import numpy as np

root = sys.argv[1]
CFG = ['full', 'advself', 'adv', 'cls', 'knn', 'nograph', 'single']
runs = {}
for f in glob.glob(os.path.join(root, '**', 'metrics.csv'), recursive=True):
    name = os.path.basename(os.path.dirname(f))
    runs[name] = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(f))]

def ms(x):
    x = 100 * np.array(x)
    return f'{x.mean():.2f}±{x.std(ddof=1):.2f}'

for c in CFG:
    rs = [runs[f'{c}_s{s}'] for s in (42, 2024, 1378)]
    eps = [len(r) for r in rs]
    last = [r[-1] for r in rs]
    l10 = [np.mean([e['test_person_hter'] for e in r[-10:]]) for r in rs]
    bA = [max(r, key=lambda e: e['test_person_auc']) for r in rs]
    bAH = [max(r, key=lambda e: e['test_person_auc'] - e['test_person_hter']) for r in rs]
    sfA = [e['sf_person_hter'] for e in bA]
    sfbest = [min(e['sf_person_hter'] for e in r) for r in rs]
    print(f'{c:8s} ep={eps} | last {ms([e["test_person_hter"] for e in last])} / {ms([e["test_person_auc"] for e in last])}'
          f' | last10 {ms(l10)}'
          f' | bestAUC {ms([e["test_person_hter"] for e in bA])} / {ms([e["test_person_auc"] for e in bA])}'
          f' | bestAUC-HTER {ms([e["test_person_hter"] for e in bAH])} / {ms([e["test_person_auc"] for e in bAH])}'
          f' | sf@bestAUC {ms(sfA)} | sf best {ms(sfbest)}')
