"""B-alone (21-feat logistic) under the CANONICAL GATE protocol (Yuko seq 6083):
strict 9-fold LOSO, train stack = other 8 breakout cases ONLY, dead never in
training. Supplements hawkes_gate.py, which did not re-run B-alone.
Same code paths as hawkes.py: game_features2/FEAT2, train_logistic_w L2=1.0
cw=5 6000 iters, picks 6/9/10, faded-spike drop, dead-week gate."""
import sys, math
sys.path.insert(0, '/home/hatch/workspace/makefun/radar-work/lab-better')
sys.path.insert(0, '/home/hatch/workspace/makefun/radar-work/lab-85')
import numpy as np
from common import load_all, score, proxy_points, bar_profile, CASES, median
from features2 import game_features2, FEAT2
from search2 import train_logistic_w
from model import predict as logi_predict
from core import summarize, BO_CASES, DEAD_CASES

data = load_all()
DS = {}
for cid in CASES:
    d = data[cid]
    ids, X21, y = [], [], []
    for g in d['games']:
        if g['visits'] >= 25000:
            continue
        f2 = game_features2(g)
        ids.append(g['id'])
        X21.append([f2[k] for k in FEAT2])
        y.append(1 if g['_bo'] else 0)
    DS[cid] = dict(ids=ids, X21=np.array(X21, float), y=np.array(y, float),
                   pf=d['pf'], games=d['games'], bo=d['breakouts'])

def faded_spike(g):
    dv = g['daily_visits']; l3 = sum(dv[-3:])
    if len(dv) < 4:
        return False
    peak = max(dv)
    if peak <= 0:
        return False
    idx = dv.index(peak)
    others = dv[:idx] + dv[idx+1:]
    return peak > 3.0*median(others) and (l3/3.0) < 0.5*peak

def k_for(pf, lengths=(6, 9, 10)):
    g3 = pf['g3']
    return lengths[0] if g3 < 1.28 else (lengths[1] if g3 < 1.48 else lengths[2])

def dead_gate(pf):
    return pf['g3'] < 1.08 and pf['g77'] < 0.07

def picks_from_scores(cid, s, lengths=(6, 9, 10)):
    d = DS[cid]
    if dead_gate(d['pf']):
        return []
    keep = [i for i, g in enumerate(d['games'])
            if g['visits'] < 25000 and not faded_spike(g)]
    smap = {gid: float(sv) for gid, sv in zip(d['ids'], s)}
    order = sorted(keep, key=lambda i: (-smap[d['games'][i]['id']], d['games'][i]['id']))
    return [d['games'][i]['id'] for i in order[:k_for(d['pf'], lengths)]]

def fit_logistic(train_cases, iters=6000):
    X = np.vstack([DS[c]['X21'] for c in train_cases])
    y = np.concatenate([DS[c]['y'] for c in train_cases])
    return train_logistic_w(X, y, l2=1.0, iters=iters, lr=0.05, cw=5.0)

def eval_scores(score_fn):
    per = {}
    for cid in CASES:
        per[cid] = score(picks_from_scores(cid, score_fn(cid)), DS[cid]['bo'])
    return per

full = fit_logistic(BO_CASES)
fit_per = eval_scores(lambda cid: logi_predict(full, DS[cid]['X21']))
loso_per = {}
for cid in BO_CASES:
    tr = [c for c in BO_CASES if c != cid]
    m = fit_logistic(tr)
    loso_per[cid] = score(picks_from_scores(cid, logi_predict(m, DS[cid]['X21'])), DS[cid]['bo'])
for c in DEAD_CASES:
    loso_per[c] = 1.0
summarize('B-alone GATE FIT', fit_per)
summarize('B-alone GATE LOSO-9', loso_per)
print('DONE')
