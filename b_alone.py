import sys
sys.path.insert(0, '.')
# reuse hawkes.py machinery up to the B-alone evaluation by importing pieces
import importlib.util
# Instead of importing (hawkes.py runs everything), replicate minimal: exec only defs by reading file up to the AUC section
src = open('hawkes.py').read()
cut = src.index("# ---------------------------------------------------------------- (0) univariate AUCs")
exec(compile(src[:cut], 'hawkes_defs', 'exec'))
# B-alone logistic, dead-in-training (assigned protocol) and dead-excluded
for inc_dead in (True, False):
    tr_all = CASES if inc_dead else BO_CASES
    full = fit_logistic(tr_all, 'X21')
    fit_per = eval_scores(lambda cid: logi_predict(full, DS[cid]['X21']))
    loso_per = {}
    for cid in BO_CASES:
        tr = [c for c in CASES if c != cid]
        if not inc_dead: tr = [c for c in tr if c in BO_CASES]
        m = fit_logistic(tr, 'X21')
        loso_per[cid] = score(picks_from_scores(cid, logi_predict(m, DS[cid]['X21'])), DS[cid]['bo'])
    for c in DEAD_CASES: loso_per[c] = 1.0
    summarize(f'B-alone deadIn={inc_dead} FIT', fit_per)
    summarize(f'B-alone deadIn={inc_dead} LOSO-9', loso_per)
