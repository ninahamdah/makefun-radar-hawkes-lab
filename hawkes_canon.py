"""Lane 4 — Hawkes / self-excitation family for Undervisited Radar.

Protocol (CANONICAL GATE, Yuko seq 6057/6061/6083): strict 9-fold LOSO —
for each held-out breakout snapshot p01-p09, refit/reselect on the other 8
BREAKOUT snapshots ONLY; dead snapshots NEVER enter training (dead-in-training
is lab sensitivity only, not gate numbers). Dead cases score 1.0 only via the
fixed dead-week gate. FIT rows here are fit on the 9 breakout snapshots
(labelled FIT-9BO), NOT on all 12. Proxy = expected hidden points /100
(common.proxy_points). Report BOTH fit and LOSO per case, bars, proxy,
regime q/n/v/d.

This file differs from hawkes.py ONLY in the training stack (dead excluded)
plus one correction: the H50 leg of the (c) blend and the H50 comparator use
the TRUE published H50 implementation (lab-better/main.py solve-faithful
scoring, per-fold refit B), not the v23_true_scores reconstruction used in
hawkes.py (that recon understates H50: strict LOSO mean 0.5278 vs published
0.5390 — see RECONCILIATION-6083.md). The recon is still run in the ablation
section for the comparison.

Scorers:
 (a) Hawkes-only logistic (Hawkes features only)
 (a2) Hawkes rank-sum (no fitting) + top single Hawkes features (diagnostic)
 (b) B+Hawkes: H50's 21 logistic features + Hawkes features
 (c) Blend: pct(Hawkes-only z) weighted with pct(H50 score); fixed grid +
     NESTED weight selection (per outer fold, inner LOSO on the 8 training
     breakout cases picks the weight; tie -> smallest weight)
 (d) Expected-DCG (EV) list-length on the best logistic scorer vs fixed 6/9/10

Fixed team rules kept unless a variant says otherwise: dead-week gate
(g3<1.08 AND g77<0.07 -> empty), faded-spike drop (peak > 3x median of other
days AND mean(last3) < 0.5*peak -> drop).

Logistic training: search2.train_logistic_w, L2=1.0, cw=5, 6000 iters
(converged; 1500 iters was shown under-converged in lab-85).
"""
import sys, math, json
sys.path.insert(0, '/home/hatch/workspace/makefun/radar-work/lab-better')
sys.path.insert(0, '/home/hatch/workspace/makefun/radar-work/lab-85')
import numpy as np
from common import load_all, score, proxy_points, bar_profile, CASES, KIND, median
from features2 import game_features2, FEAT2
from v23_true import v23_true_scores
from search2 import train_logistic_w
from model import predict as logi_predict
from core import summarize, regime, V23, BO_CASES, DEAD_CASES

def clip(x, lo, hi): return max(lo, min(hi, x))

# ---------------------------------------------------------------- Hawkes features
def hawkes_features(g):
    dv = [float(x) for x in g['daily_visits']]
    n = len(dv)
    visits = g['visits']
    f3 = sum(dv[:3]); l3 = sum(dv[-3:])
    f7 = sum(dv[:7]); l7 = sum(dv[-7:])
    mean3 = l3/3.0; mean7 = l7/7.0; meanall = sum(dv)/n if n else 0.0
    mean_f7 = f7/7.0; mean_f3 = f3/3.0
    last1 = dv[-1]
    prev4 = sum(dv[-7:-3])/4.0 if n >= 7 else 0.0   # days -7..-4
    mid4 = sum(dv[3:7])/4.0 if n >= 7 else 0.0      # days 4..7
    def slope(xs):
        m = len(xs)
        if m < 2: return 0.0
        xm = (m-1)/2.0; ym = sum(xs)/m
        sxx = sum((i-xm)**2 for i in range(m))
        return sum((i-xm)*(v-ym) for i, v in enumerate(xs))/sxx if sxx else 0.0
    s14 = slope(dv)/max(meanall, 1e-9) if meanall > 0 else 0.0
    s7 = slope(dv[-7:])/max(mean7, 1e-9) if mean7 > 0 else 0.0
    s3 = slope(dv[-3:])/max(mean3, 1e-9) if mean3 > 0 else 0.0
    # exponentially-weighted recent rate (halflife h days), oldest first
    def ew(halflife):
        w = [0.5**((n-1-i)/halflife) for i in range(n)]
        return sum(a*b for a, b in zip(w, dv))/sum(w)
    ew3 = ew(3.0); ew7 = ew(7.0)
    # Hawkes intensity at t=n (next day): mu + alpha*sum_s x_s exp(-beta*(n-1-s))
    def hawk(alpha, beta):
        lam = mean_f7 + alpha*sum(dv[s]*math.exp(-beta*(n-1-s)) for s in range(n))
        return lam/max(mean_f7, 1e-9) if mean_f7 > 0 else (1.0 if lam > 0 else 0.0)
    nz7 = sum(1 for x in dv[-7:] if x > 0); nz3 = sum(1 for x in dv[-3:] if x > 0)
    # longest active run / longest zero run (whole window and last 7)
    def longest(pred, xs):
        best = cur = 0
        for x in xs:
            cur = cur+1 if pred(x) else 0
            best = max(best, cur)
        return best
    longrun = longest(lambda x: x > 0, dv)
    maxzero7 = longest(lambda x: x == 0, dv[-7:])
    peak = max(dv) if dv else 0.0
    pidx = dv.index(peak) if peak > 0 else 0
    g1 = (mid4/mean_f3) if mean_f3 > 0 else 0.0   # week2 / week1 growth
    g2 = (mean3/mid4) if mid4 > 0 else 0.0        # recent / week2 growth
    branch = math.log(clip(g2/max(g1, 1e-9), 0.05, 20.0)) if g1 > 0 and g2 > 0 else 0.0
    consist7 = sum(1 for x in dv[-7:] if x > mean_f7)/7.0 if mean_f7 > 0 else 0.0
    m7 = dv[-7:]; mm7 = sum(m7)/7.0
    cv7 = ((sum((x-mm7)**2 for x in m7)/7.0)**0.5/max(mm7, 1e-9)) if mm7 > 0 else 0.0
    return {
        'log_excite3': math.log(clip(mean3/max(mean_f7, 1e-9), 0.01, 100.0)),
        'log_excite7': math.log(clip(mean7/max(mean_f7, 1e-9), 0.01, 100.0)),
        'log_excite1': math.log(clip(last1/max(mean_f7, 1e-9), 0.01, 100.0)),
        'slope14': clip(s14, -2, 2),
        'slope7': clip(s7, -2, 2),
        'slope3': clip(s3, -2, 2),
        'slope_r73': clip(s7/max(abs(s3), 1e-3), -5, 5) if s3 != 0 else 0.0,
        'slope_r714': clip(s7/max(abs(s14), 1e-3), -5, 5) if s14 != 0 else 0.0,
        'accel': clip(math.log(max(mean3/max(prev4, 1e-9), 1e-9)), -2, 2),
        'accel2': clip((mean3-prev4)/max(prev4, 1.0), -3, 3),
        'branch': clip(branch, -2, 2),
        'log_ew3': math.log(clip(ew3/max(meanall, 1e-9), 0.01, 100.0)),
        'log_ew7': math.log(clip(ew7/max(meanall, 1e-9), 0.01, 100.0)),
        'hawk_ratio': clip(hawk(0.5, 0.3), 0, 10),
        'hawk_ratio2': clip(hawk(1.0, 0.5), 0, 10),
        'nz7': nz7/7.0,
        'nz3': nz3/3.0,
        'longrun': longrun/14.0,
        'maxzero7': maxzero7/7.0,
        'peak_recency': (n-1-pidx)/13.0,          # 0 = peak yesterday
        'peak_last3': 1.0 if pidx >= n-3 else 0.0,
        'consist7': consist7,
        'cv7': clip(cv7, 0, 3),
        'log_decay': math.log(clip(mean3/max(mean7, 1e-9), 0.01, 100.0)),
        'favshare': (g['favorites']/visits*10) if visits > 0 else 0.0,
        'session': (g.get('avg_session_min') or 0.0)/10.0,
    }

HAWK = ['log_excite3','log_excite7','log_excite1','slope14','slope7','slope3',
        'slope_r73','slope_r714','accel','accel2','branch','log_ew3','log_ew7',
        'hawk_ratio','hawk_ratio2','nz7','nz3','longrun','maxzero7',
        'peak_recency','peak_last3','consist7','cv7','log_decay']

# ---------------------------------------------------------------- data
data = load_all()
DS = {}   # cid -> dict(ids, X21, XH, XBH, y, pf, games)
for cid in CASES:
    d = data[cid]
    ids, X21, XH, y = [], [], [], []
    for g in d['games']:
        if g['visits'] >= 25000: continue
        f2 = game_features2(g)
        fh = hawkes_features(g)
        ids.append(g['id'])
        X21.append([f2[k] for k in FEAT2])
        XH.append([fh[k] for k in HAWK])
        y.append(1 if g['_bo'] else 0)
    DS[cid] = dict(ids=ids, X21=np.array(X21, float), XH=np.array(XH, float),
                   XBH=np.hstack([np.array(X21, float), np.array(XH, float)]),
                   y=np.array(y, float), pf=d['pf'], games=d['games'],
                   bo=d['breakouts'])
    # all Hawkes-dict features incl. quality ratios, for AUC diagnostics
    DS[cid]['XHall'] = np.array([[hawkes_features(g)[k] for k in HAWK + ['favshare', 'session']]
                                 for g in d['games'] if g['visits'] < 25000], float)

def faded_spike(g):
    dv = g['daily_visits']; l3 = sum(dv[-3:])
    if len(dv) < 4: return False
    peak = max(dv)
    if peak <= 0: return False
    idx = dv.index(peak)
    others = dv[:idx] + dv[idx+1:]
    return peak > 3.0*median(others) and (l3/3.0) < 0.5*peak

def pct_rank(vals):
    """Within-snapshot percentile, 0..1, higher = better score (best gets ~1)."""
    n = len(vals)
    if n <= 1: return np.full(n, 0.5)
    order = np.argsort(-np.asarray(vals), kind='stable')
    out = np.empty(n)
    i = 0
    while i < n:
        k = i
        while k+1 < n and vals[order[k+1]] == vals[order[i]]: k += 1
        out[order[i:k+1]] = 1.0 - 0.5*(i+k)/(n-1)
        i = k+1
    return out

def k_for(pf, lengths=(6, 9, 10)):
    g3 = pf['g3']
    return lengths[0] if g3 < 1.28 else (lengths[1] if g3 < 1.48 else lengths[2])

def dead_gate(pf):
    return pf['g3'] < 1.08 and pf['g77'] < 0.07

def picks_from_scores(cid, s, lengths=(6, 9, 10), drop_spike=True):
    d = DS[cid]
    if dead_gate(d['pf']): return []
    keep = [i for i, g in enumerate(d['games'])
            if g['visits'] < 25000 and not (drop_spike and faded_spike(g))]
    # s is aligned with eligible ids; map id->score
    smap = {gid: float(sv) for gid, sv in zip(d['ids'], s)}
    order = sorted(keep, key=lambda i: (-smap[d['games'][i]['id']], d['games'][i]['id']))
    return [d['games'][i]['id'] for i in order[:k_for(d['pf'], lengths)]]

def eval_scores(score_fn, lengths=(6, 9, 10)):
    """score_fn(cid) -> score array aligned with DS[cid]['ids']."""
    per = {}
    for cid in CASES:
        s = score_fn(cid)
        per[cid] = score(picks_from_scores(cid, s, lengths), DS[cid]['bo'])
    return per

def fit_logistic(train_cases, Xkey, l2=1.0, cw=5.0, iters=6000):
    X = np.vstack([DS[c][Xkey] for c in train_cases])
    y = np.concatenate([DS[c]['y'] for c in train_cases])
    return train_logistic_w(X, y, l2=l2, iters=iters, lr=0.05, cw=cw)

def zscores(model, Xkey, cid):
    m = model
    Xs = (DS[cid][Xkey] - m[2])/m[3]
    return Xs @ m[0] + m[1]

# ---------------------------------------------------------------- (0) univariate AUCs
def auc(labels, vals):
    pos = [v for l, v in zip(labels, vals) if l == 1]
    neg = [v for l, v in zip(labels, vals) if l == 0]
    if not pos or not neg: return float('nan')
    # Mann-Whitney with tie handling
    allv = sorted(set(pos+neg))
    rank = {}
    s = sorted(pos+neg)
    i = 0
    while i < len(s):
        k = i
        while k+1 < len(s) and s[k+1] == s[i]: k += 1
        for v in [s[i]]: rank[v] = 0.5*(i+k)+1
        i = k+1
    rp = sum(rank[v] for v in pos)
    n1, n0 = len(pos), len(neg)
    return (rp - n1*(n1+1)/2)/(n1*n0)

print('=== univariate AUC vs breakout (eligible games, p01-p09 pooled) ===')
print('%-14s %6s %6s %6s %6s   (n_bo per regime: q/n/v)' % ('feature', 'all', 'quiet', 'normal', 'viral'))
auc_rows = []
for j, name in enumerate(HAWK + ['favshare', 'session']):
    key = 'XHall'
    all_l, all_v, reg = [], [], {'quiet': ([], []), 'normal': ([], []), 'viral': ([], [])}
    for cid in BO_CASES:
        d = DS[cid]
        for i in range(len(d['ids'])):
            all_l.append(d['y'][i]); all_v.append(d[key][i, j])
            reg[KIND[cid]][0].append(d['y'][i]); reg[KIND[cid]][1].append(d[key][i, j])
    a = auc(all_l, all_v)
    ar = {k: auc(*v) for k, v in reg.items()}
    auc_rows.append((name, a, ar))
    print('%-14s %6.3f %6.3f %6.3f %6.3f' % (name, a, ar['quiet'], ar['normal'], ar['viral']))
auc_rows.sort(key=lambda r: -abs(r[1]-0.5))

# single-feature rankings (fit diagnostic, no training): rank by feature alone
print('\n=== single-feature ranking, FIT only (diagnostic) ===')
for name, a, ar in auc_rows[:5]:
    j = (HAWK + ['favshare', 'session']).index(name)
    def sf(cid, j=j):
        return DS[cid]['XHall'][:, j]
    per = eval_scores(sf)
    print('%-14s AUC=%.3f fit mean=%.4f proxy=%d bars=%s' % (
        name, a, sum(per.values())/12, proxy_points(per), bar_profile(per)))

# ---------------------------------------------------------------- helpers for LOSO
def loso_eval(train_key, Xkey, lengths=(6, 9, 10), iters=6000):
    """Returns (fit_per, loso_per) for a logistic on Xkey."""
    full = fit_logistic(BO_CASES, Xkey, iters=iters)
    fit_per = eval_scores(lambda cid: logi_predict(full, DS[cid][Xkey]), lengths)
    loso_per = {}
    for cid in BO_CASES:
        tr = [c for c in BO_CASES if c != cid]  # canonical: 8 breakout only
        m = fit_logistic(tr, Xkey, iters=iters)
        loso_per[cid] = score(picks_from_scores(
            cid, logi_predict(m, DS[cid][Xkey]), lengths), DS[cid]['bo'])
    for c in DEAD_CASES:
        loso_per[c] = 1.0
    return fit_per, loso_per

print('\n=== (a) Hawkes-only logistic ===')
fit_a, loso_a = loso_eval('a', 'XH')
summarize('(a) Hawkes-only FIT-9BO', fit_a)
summarize('(a) Hawkes-only LOSO-9', loso_a)

print('\n=== (b) B(21) + Hawkes logistic ===')
fit_b, loso_b = loso_eval('b', 'XBH')
summarize('(b) B+Hawkes FIT-9BO', fit_b)
summarize('(b) B+Hawkes LOSO-9', loso_b)

# H50 reconstruction (converged): B = 21-feat logistic, v23 = v23_true_scores
print('\n=== H50 reconstruction (converged B + true v23), reference ===')
def h50_scores(cid, modelB):
    d = DS[cid]
    z = zscores(modelB, 'X21', cid)
    pB = pct_rank(z)
    v23 = v23_true_scores(d['games'])
    pv = np.array([v23.get(gid, -1.0) for gid in d['ids']])
    # v23 sentinel -1.0 -> percentile 0 for dropped games; rescale kept to 0..1
    pv = np.clip(pv, 0, 1)
    return 0.5*pB + 0.5*pv

fullB = fit_logistic(BO_CASES, 'X21')
fit_h50 = eval_scores(lambda cid: h50_scores(cid, fullB))
loso_h50 = {}
for cid in BO_CASES:
    tr = [c for c in BO_CASES if c != cid]
    mB = fit_logistic(tr, 'X21')
    loso_h50[cid] = score(picks_from_scores(cid, h50_scores(cid, mB)), DS[cid]['bo'])
for c in DEAD_CASES: loso_h50[c] = 1.0
summarize('H50-recon FIT-9BO', fit_h50)
summarize('H50-recon LOSO-9', loso_h50)

# Ablation (canonical subset): the original 4-cell ablation showed drop mode
# makes zero difference and the whole +8 (52 -> 60) came from the
# dead-in-training axis. Here only the two dead-excluded cells are run,
# under the canonical gate protocol, for the recon-vs-true comparison.
print('\n=== H50 ablation (drop mode x dead-in-training) ===')
def h50_ablation(drop_exclude, include_dead):
    def ev(cid, mB, drop):
        return score(picks_from_scores(cid, h50_scores(cid, mB),
                                       drop_spike=drop), DS[cid]['bo'])
    fit_tr = CASES if include_dead else BO_CASES
    mBf = fit_logistic(fit_tr, 'X21')
    fit_per = {cid: ev(cid, mBf, drop_exclude) for cid in CASES}
    loso_per = {}
    for cid in BO_CASES:
        tr = [c for c in CASES if c != cid]
        if not include_dead:
            tr = [c for c in tr if c in BO_CASES]
        loso_per[cid] = ev(cid, fit_logistic(tr, 'X21'), drop_exclude)
    for c in DEAD_CASES: loso_per[c] = 1.0
    return fit_per, loso_per
for drop_ex, inc_dead in ((True, False), (False, False)):  # canonical: dead-excluded only
    fa, la = h50_ablation(drop_ex, inc_dead)
    summarize(f'H50-abl dropEx={drop_ex} deadIn={inc_dead} FIT-9BO', fa)
    summarize(f'H50-abl dropEx={drop_ex} deadIn={inc_dead} LOSO-9', la)

# ---------------------------------------------------------------- H50-TRUE (published implementation)
print('\n=== H50-TRUE (published lab-better/main.py, solve-faithful, canonical) ===')
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('h50main', '/home/hatch/workspace/makefun/radar-work/lab-better/main.py')
h50m = _ilu.module_from_spec(_spec); _spec.loader.exec_module(h50m)

def h50_true_scores(cid, modelB):
    """Per-game final blend score of the PUBLISHED H50 implementation,
    with the B logistic replaced by the given per-fold refit model.
    Score array aligned with DS[cid]['ids']; uses main.v23_scores +
    main.pct_of exactly as solve() does (sentinel -1.0 for spike-dropped
    games in component B, NO spike exclusion from picks — that is the
    published behaviour Yuko verified on the raw repo)."""
    w, b, mu, sd = modelB
    d = DS[cid]
    z = (d['X21'] - mu)/sd @ w + b
    vs = h50m.v23_scores(d['games'])
    raw = [vs.get(gid, -1.0) for gid in d['ids']]
    pl = np.array(h50m.pct_of(list(z)))
    pv = np.array(h50m.pct_of(raw))
    return 0.5*pl + 0.5*pv

def h50_true_picks(cid, s):
    """solve()-faithful picks: dead gate, sort by (-score, id), k by g3."""
    d = DS[cid]
    if dead_gate(d['pf']): return []
    order = sorted(range(len(d['ids'])), key=lambda i: (-s[i], d['ids'][i]))
    return [d['ids'][i] for i in order[:k_for(d['pf'])]]

fullB_true = fit_logistic(BO_CASES, 'X21')
fit_true = {cid: score(h50_true_picks(cid, h50_true_scores(cid, fullB_true)), DS[cid]['bo'])
            for cid in CASES}
loso_true = {}
for cid in BO_CASES:
    tr = [c for c in BO_CASES if c != cid]
    mB = fit_logistic(tr, 'X21')
    loso_true[cid] = score(h50_true_picks(cid, h50_true_scores(cid, mB)), DS[cid]['bo'])
for c in DEAD_CASES: loso_true[c] = 1.0
summarize('H50-TRUE FIT-9BO', fit_true)
summarize('H50-TRUE LOSO-9', loso_true)

# ---------------------------------------------------------------- (c) blends
print('\n=== (c) blend pct(Hawkes-only z) w + (1-w) pct(H50) ===')
# precompute per-fold models for reuse
models = {}
for cid in BO_CASES:
    tr = [c for c in BO_CASES if c != cid]
    models[cid] = (fit_logistic(tr, 'XH'), fit_logistic(tr, 'X21'))
fullH = fit_logistic(BO_CASES, 'XH')

def blend_scores(cid, w, mH=None, mB=None):
    mH = mH or fullH
    mB = mB or fullB_true
    ph = pct_rank(zscores(mH, 'XH', cid))
    ph50 = h50_true_scores(cid, mB)
    return w*ph + (1-w)*ph50

for w in (0.1, 0.2, 0.3):
    fit_c = eval_scores(lambda cid, w=w: blend_scores(cid, w))
    loso_c = {}
    for cid in BO_CASES:
        mH, mB = models[cid]
        loso_c[cid] = score(picks_from_scores(cid, blend_scores(cid, w, mH, mB)), DS[cid]['bo'])
    for c in DEAD_CASES: loso_c[c] = 1.0
    summarize(f'(c) blend w={w} FIT-9BO', fit_c)
    summarize(f'(c) blend w={w} LOSO-9', loso_c)

# nested weight selection
print('\n=== (c-nested) weight picked by inner LOSO per outer fold ===')
WGRID = (0.0, 0.1, 0.2, 0.3)
nested_per = {}
nested_picks = {}
for cid in BO_CASES:
    tr = [c for c in BO_CASES if c != cid]  # canonical: 8 breakout only
    tr_bo = [c for c in tr if c in BO_CASES]
    # inner LOSO over the 8 training breakout cases
    inner = {w: {} for w in WGRID}
    for inner_cid in tr_bo:
        itr = [c for c in BO_CASES if c != inner_cid]
        mHi = fit_logistic(itr, 'XH', iters=4000)
        mBi = fit_logistic(itr, 'X21', iters=4000)
        for w in WGRID:
            inner[w][inner_cid] = score(picks_from_scores(
                inner_cid, blend_scores(inner_cid, w, mHi, mBi)), DS[inner_cid]['bo'])
    # pick weight by inner MEAN score over the 8 training breakout cases
    # (proxy_points needs all 12 cases; mean is the clean inner criterion).
    # Tie -> smallest weight (most conservative toward H50).
    best_w, best_m = None, -1
    for w in WGRID:
        m = sum(inner[w].values())/len(inner[w])
        if m > best_m + 1e-12:
            best_m, best_w = m, w
    nested_picks[cid] = (best_w, round(best_m, 4))
    mH, mB = models[cid]
    nested_per[cid] = score(picks_from_scores(cid, blend_scores(cid, best_w, mH, mB)), DS[cid]['bo'])
    print('  outer %s: inner picks w=%.1f (inner mean %.4f)' % (cid, best_w, best_m))
for c in DEAD_CASES: nested_per[c] = 1.0
summarize('(c) blend NESTED LOSO-9', nested_per)
print('  nested weight picks:', nested_picks)

# ---------------------------------------------------------------- (d) EV list length
print('\n=== (d) expected-DCG list length on best logistic scorer ===')
W8 = [1.0/math.log2(i+2) for i in range(12)]
S8 = [0.0]
for x in W8: S8.append(S8[-1]+x)
def choose_k_expected(probs_sorted, bhat):
    best_k, best_v = 0, 0.0
    for k in range(0, 11):
        num = sum(probs_sorted[i]*W8[i] for i in range(k))
        m = max(k, min(bhat, 10.0))
        lo = int(math.floor(m)); frac = m-lo
        den = S8[lo] + (frac*W8[lo] if lo < 12 else 0.0)
        if den <= 0: continue
        v = num/den
        if v > best_v: best_v, best_k = v, k
    return best_k

def ev_picks(cid, p):
    d = DS[cid]
    if dead_gate(d['pf']): return []
    keep = [i for i, g in enumerate(d['games'])
            if g['visits'] < 25000 and not faded_spike(g)]
    smap = {gid: float(sv) for gid, sv in zip(d['ids'], p)}
    order = sorted(keep, key=lambda i: (-smap[d['games'][i]['id']], d['games'][i]['id']))
    probs = [smap[d['games'][i]['id']] for i in order]
    k = choose_k_expected(probs, float(sum(p)))
    return [d['games'][i]['id'] for i in order[:k]]

for tag, Xkey in (('B+Hawkes', 'XBH'), ('Hawkes-only', 'XH')):
    full = fit_logistic(BO_CASES, Xkey)
    fit_ev = {}
    for cid in CASES:
        p = logi_predict(full, DS[cid][Xkey])
        fit_ev[cid] = score(ev_picks(cid, p), DS[cid]['bo'])
    loso_ev = {}
    for cid in BO_CASES:
        tr = [c for c in BO_CASES if c != cid]
        m = fit_logistic(tr, Xkey)
        p = logi_predict(m, DS[cid][Xkey])
        loso_ev[cid] = score(ev_picks(cid, p), DS[cid]['bo'])
    for c in DEAD_CASES: loso_ev[c] = 1.0
    summarize(f'(d) EV-length {tag} FIT-9BO', fit_ev)
    summarize(f'(d) EV-length {tag} LOSO-9', loso_ev)
    # chosen lengths per case (fit)
    print('   EV lengths (fit):', {cid: len(ev_picks(cid, logi_predict(full, DS[cid][Xkey]))) for cid in CASES})

# ---------------------------------------------------------------- (a2) rank-sum Hawkes (no fitting)
print('\n=== (a2) Hawkes rank-sum, no fitting (top-AUC features, pct blend) ===')
top = [r[0] for r in auc_rows[:6]]
def ranksum_scores(cid):
    d = DS[cid]
    tot = np.zeros(len(d['ids']))
    for name in top:
        j = (HAWK + ['favshare', 'session']).index(name)
        tot = tot + pct_rank(d['XHall'][:, j])
    return tot/len(top)
per_rs = eval_scores(ranksum_scores)
summarize('(a2) Hawkes rank-sum FIT', per_rs)

print('\nDONE')
