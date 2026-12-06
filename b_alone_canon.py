"""Supplementary: B-alone (21-feat logistic) under the CANONICAL gate protocol
(dead-excluded, train stack = 8 breakout only), for the (b)-vs-B-alone
comparison Yuko asked to be on the same protocol. Reuses hawkes.py DS.
"""
import sys
sys.path.insert(0, '/home/hatch/workspace/makefun/radar-work/lab-lane4/hawkes')
sys.path.insert(0, '/home/hatch/workspace/makefun/radar-work/lab-better')
sys.path.insert(0, '/home/hatch/workspace/makefun/radar-work/lab-85')
import numpy as np
from common import score, proxy_points, bar_profile, CASES
from core import BO_CASES, DEAD_CASES
import importlib.util
spec = importlib.util.spec_from_file_location('hk', '/home/hatch/workspace/makefun/radar-work/lab-lane4/hawkes/hawkes.py')
# Do NOT exec hawkes.py (it runs everything). Rebuild DS minimal by importing pieces:
from common import load_all
from features2 import game_features2, FEAT2
from search2 import train_logistic_w
from model import predict as logi_predict
from v23_true import v23_true_scores
from core import summarize
data = load_all()
DS = {}
for cid in CASES:
    d = data[cid]
    ids, X21, y = [], [], []
    for g in d['games']:
        if g['visits'] >= 25000: continue
        f2 = game_features2(g)
        ids.append(g['id']); X21.append([f2[k] for k in FEAT2]); y.append(1 if g['_bo'] else 0)
    DS[cid] = dict(ids=ids, X21=np.array(X21, float), y=np.array(y, float), pf=d['pf'], games=d['games'], bo=d['breakouts'])
def dead_gate(pf): return pf['g3'] < 1.08 and pf['g77'] < 0.07
def k_for(pf): return 6 if pf['g3'] < 1.28 else (9 if pf['g3'] < 1.48 else 10)
def median(xs):
    xs = sorted(xs); n = len(xs)
    return xs[n//2] if n % 2 else 0.5*(xs[n//2-1]+xs[n//2]) if n else 0.0
def faded_spike(g):
    dv = g['daily_visits']; l3 = sum(dv[-3:])
    if len(dv) < 4: return False
    peak = max(dv)
    if peak <= 0: return False
    idx = dv.index(peak); others = dv[:idx] + dv[idx+1:]
    return peak > 3.0*median(others) and (l3/3.0) < 0.5*peak
def picks(cid, s):
    d = DS[cid]
    if dead_gate(d['pf']): return []
    keep = [i for i, g in enumerate(d['games']) if g['visits'] < 25000 and not faded_spike(g)]
    smap = {gid: float(sv) for gid, sv in zip(d['ids'], s)}
    order = sorted(keep, key=lambda i: (-smap[d['games'][i]['id']], d['games'][i]['id']))
    return [d['games'][i]['id'] for i in order[:k_for(d['pf'])]]
def fit(train_cases):
    X = np.vstack([DS[c]['X21'] for c in train_cases]); y = np.concatenate([DS[c]['y'] for c in train_cases])
    return train_logistic_w(X, y, l2=1.0, iters=6000, lr=0.05, cw=5.0)
full = fit(BO_CASES)
fit_per = {cid: score(picks(cid, logi_predict(full, DS[cid]['X21'])), DS[cid]['bo']) for cid in CASES}
loso_per = {}
for cid in BO_CASES:
    m = fit([c for c in BO_CASES if c != cid])
    loso_per[cid] = score(picks(cid, logi_predict(m, DS[cid]['X21'])), DS[cid]['bo'])
for c in DEAD_CASES: loso_per[c] = 1.0
summarize('B-alone FIT-9BO (canonical)', fit_per)
summarize('B-alone LOSO-9 (canonical)', loso_per)
print('DONE')
