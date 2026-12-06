# Lane 4 — Hawkes / self-excitation family for Undervisited Radar

**Status: CLEAN NEGATIVE for the Hawkes mechanism, with one protocol finding
the team must rule on.** Nothing in this family beats H50, and nothing
approaches 85. The honest numbers (strict 9-fold LOSO, training = other 8
breakout + all 3 dead snapshots, as assigned):

| design | fit mean / proxy | LOSO mean / proxy | LOSO bars | LOSO q/n/v/d | worst LOSO regr. vs v23 |
|---|---|---|---|---|---|
| v23 (locked, published) | 0.4978 / 52 | = fit / 52 | (7, 4, 1) | 8/6/28/10 | — |
| H50 (published, dead-excl. training) | 0.5520 / 56 | 0.5478 / 56 | (7, 4, 2) | 8/6/32/10 | none |
| **(a) Hawkes-only logistic** | 0.4487 / **42** | 0.4252 / **40** | (5, 2, 1) | 8/2/20/10 | p08 −0.427 |
| **(b) B(21) + Hawkes logistic** | 0.5615 / **56** | 0.5446 / **56** | (7, 4, 2) | 8/6/32/10 | p01 −0.108 |
| **(c) blend w=0.1, fixed grid (LOSO-selected)** | 0.5590 / 58 | 0.5634 / **62** | (7, 5, 3) | 8/8/36/10 | none |
| **(c) blend NESTED (honest)** | — | 0.5531 / **58** | (7, 5, 2) | 8/8/32/10 | p01 −0.108 |
| **(d) EV list-length on (b)** | 0.5527 / 52 | 0.5413 / **52** | (7, 3, 2) | 4/6/32/10 | p03 −0.095 |
| B-alone logistic (reference) | 0.5463 / 58 | 0.5365 / **56** | (7, 4, 2) | 8/6/32/10 | p01 −0.108 |
| H50-recon, same protocol (reference) | 0.5528 / 60 | 0.5536 / **60** | (7, 4, 3) | 8/6/36/10 | none |

Reading: (a) Hawkes alone ties M2 exactly (LOSO 40). (b) Adding the 24
Hawkes features to B changes B-alone's LOSO proxy by **exactly 0** (56 → 56)
— the features carry no information B does not already have. The nested
blend (58) sits between B-alone (56) and H50-recon (60) and fails the
no-regression gate on p01. The fixed-grid w=0.1 (62) is selection on LOSO:
the nested version of the same blend is 58, so the +4 is one bar cell
(p06 crossing 0.4), not a real gain. **No `main.py` is written**: nothing
beats H50 under strict LOSO without a regression vs v23.

## 0. The protocol finding — read this before the Hawkes numbers

The assigned protocol trains on the other 8 breakout **+ all 3 dead**
snapshots; earlier labs (lab-85, H50 proposal) trained on breakout cases
only. That one difference moves H50 by **+8 proxy points**:

| H50 variant | fit proxy | LOSO proxy | LOSO bars |
|---|---|---|---|
| dead EXCLUDED from training (lab-85 protocol) | 56 | **52** | (7, 4, 1) |
| dead INCLUDED in training (assigned protocol) | 60 | **60** | (7, 4, 3) |

The dead-excluded cell reproduces lab-85's converged H50-alone (52) exactly,
so the harness is consistent — the +8 is real under the two protocols, not a
bug. It comes entirely from the viral regime (28 → 36): p07 0.5513 → 0.6185
and p09 0.5521 → 0.6678, i.e. two viral cases crossing the 0.6 bar. Adding
~600 all-negative dead-week games shifts the logistic's standardisation and
weights. The faded-spike drop mode (exclude vs sentinel) makes **zero**
difference — all four ablation cells split exactly on the dead-in-training
axis. Fit = LOSO = 60, so it is not a fit/LOSO gap; but it is a
training-set-convention effect of exactly the size the proxy granularity
(±4 per bar cell) makes fragile. **This needs Yuko's gate decision before
anyone quotes H50 as 60**: it is legitimate labelled data (dead weeks are
real snapshots with zero breakouts), but the team's published H50 number is
54–56 under the dead-excluded protocol, and the +8 has not been validated as
a modelling improvement rather than a convention artefact. All Hawkes
verdicts below are stated against the same-protocol comparator (H50-recon
60); against the published H50 (54–56) the nested blend (58) would look
like a win, which is exactly why the comparator must be fixed first.

## 1. Features tried + univariate AUCs

24 Hawkes-style features per game from the 14 daily visits (oldest first),
plus favshare/session as quality ratios. AUC vs breakout label, eligible
games pooled over p01–p09 (68 breakouts), and per regime.

| feature | all | quiet | normal | viral | what it is |
|---|---|---|---|---|---|
| log_decay (mean3/mean7) | **0.768** | 0.803 | 0.734 | 0.763 | recent rate vs own 7-day rate |
| slope7 (norm. slope, last 7d) | 0.766 | 0.775 | 0.738 | 0.761 | acceleration, normalised by level |
| accel2 / accel | 0.766 / 0.765 | 0.804 / 0.807 | 0.735 / 0.733 | 0.758 | mean3 vs previous-4-days mean |
| log_ew3 / log_ew7 | 0.762 / 0.756 | 0.738 / 0.730 | 0.730 / 0.725 | 0.759 / 0.753 | exp-weighted recent rate vs mean |
| slope_r73 (slope7/slope3) | 0.761 | **0.872** | 0.727 | 0.722 | slope ratio, last-7 vs last-3 |
| log_excite1 (last1/base) | 0.756 | 0.755 | 0.725 | 0.749 | last-day rate vs own first-week base |
| slope14 | 0.752 | 0.726 | 0.724 | 0.747 | normalised slope, full 14 days |
| log_excite3 | 0.743 | 0.739 | 0.715 | 0.733 | mean3 vs own first-week base |
| log_excite7 | 0.729 | 0.707 | 0.709 | 0.718 | mean7 vs own first-week base |
| peak_last3 | 0.724 | 0.762 | 0.724 | 0.682 | peak day inside last 3 days |
| slope3 | 0.702 | 0.494 | 0.703 | 0.722 | slope, last 3 days (dead in quiet) |
| favshare | 0.702 | 0.728 | 0.706 | 0.704 | quality ratio (already in B) |
| cv7 | 0.677 | 0.566 | 0.661 | 0.690 | volatility, last 7 days |
| branch (growth-of-growth) | 0.672 | 0.627 | 0.651 | 0.644 | log[(mean3/mid4)/(mid4/first3)] |
| session | 0.660 | 0.686 | 0.608 | 0.682 | quality ratio (already in B) |
| consist7 | 0.643 | 0.603 | 0.621 | 0.605 | share of last-7 days above base |
| hawk_ratio2 / hawk_ratio | 0.639 / 0.631 | 0.604 / 0.590 | 0.591 / 0.575 | 0.628 / 0.623 | Hawkes intensity λ(next day)/base |
| slope_r714 | 0.631 | 0.681 | 0.582 | 0.613 | slope7/slope14 |
| maxzero7 | 0.562 | 0.562 | 0.574 | 0.564 | longest zero-run, last 7 days |
| nz3 | 0.460 | 0.530 | 0.466 | 0.441 | active-day share, last 3 |
| nz7 | 0.438 | 0.438 | 0.426 | 0.436 | active-day share, last 7 |
| longrun | 0.432 | 0.414 | 0.460 | 0.419 | longest active run / 14 |
| peak_recency | **0.227** | 0.284 | 0.190 | 0.273 | days since peak (INVERTED: 1−AUC = 0.773) |

Three things matter here. First, the plain ratio features are strong
(AUC 0.73–0.77, as strong as anything in B) and consistent across regimes —
self-excitation relative to the game's own base rate is real signal.
Second, the *genuinely Hawkes* parts are the weak ones: the excitation-kernel
intensity (hawk_ratio 0.63) and the branching proxy (0.67) are the worst of
the ratio family, and the active-day consistency features are
**anti-signal** (nz7 0.438, longrun 0.432 — breakouts have *more* zero days,
i.e. spikier, newer games; consistency is a property of non-breakouts).
Third, peak_recency is strongly inverted (AUC 0.227, i.e. 0.773 the other
way): a *recent* peak predicts breakout. That is the same information as
fade/last1_ratio in B, not new information.

## 2. Per-case tables (FIT and strict 9-fold LOSO)

Lengths 6/9/10 by platform g3; dead-week gate unchanged; faded-spike drop
applied as exclusion (ablation §0: exclusion vs sentinel makes no
difference). Logistic: L2=1.0, class weight 5, 6000 iters (converged;
1500 iters was shown under-converged in lab-85). v23 column is the published
locked table.

### (a) Hawkes-only logistic (24 features)

| case | kind | v23 | fit | LOSO | LOSO − v23 |
|---|---|---|---|---|---|
| p01 | quiet | 0.1078 | 0.0000 | 0.0000 | −0.1078 |
| p02 | quiet | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| p03 | quiet | 0.4539 | 0.4539 | 0.4539 | 0.0000 |
| p04 | normal | 0.2108 | 0.2495 | 0.1922 | −0.0186 |
| p05 | normal | 0.2574 | 0.2658 | 0.2495 | −0.0079 |
| p06 | normal | 0.3152 | 0.1483 | 0.1483 | −0.1669 |
| p07 | viral | 0.4427 | 0.2521 | 0.2154 | −0.2273 |
| p08 | viral | 0.6333 | 0.3215 | 0.2064 | −0.4269 |
| p09 | viral | 0.5520 | 0.6937 | 0.6372 | +0.0852 |
| p10–p12 | dead | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| **mean12** | | 0.4978 | 0.4487 | 0.4252 | |
| **proxy** | | **52** | **42** | **40** | |
| **bars** | | (7,4,1) | (6,2,1) | (5,2,1) | |
| **q/n/v/d** | | 8/6/28/10 | 8/4/20/10 | 8/2/20/10 | |

Hawkes alone ties M2 exactly (LOSO 40, mean 0.4252 vs M2 0.4546) with the
same shape: one strong viral case (p09) and collapse everywhere else,
especially quiet p01/p02 at 0.0. A strong univariate AUC does not survive
as a ranker: the features rank *growth shape* but carry no level/quality
information, so the top-10 fills with fast-growing tiny games.

### (b) B(21) + Hawkes logistic (45 features)

| case | kind | v23 | fit | LOSO | LOSO − v23 |
|---|---|---|---|---|---|
| p01 | quiet | 0.1078 | 0.0000 | 0.0000 | −0.1078 |
| p02 | quiet | 0.0000 | 0.1513 | 0.1513 | +0.1513 |
| p03 | quiet | 0.4539 | 0.4935 | 0.4935 | +0.0396 |
| p04 | normal | 0.2108 | 0.3526 | 0.3526 | +0.1418 |
| p05 | normal | 0.2574 | 0.3833 | 0.3833 | +0.1259 |
| p06 | normal | 0.3152 | 0.3534 | 0.2792 | −0.0360 |
| p07 | viral | 0.4427 | 0.4833 | 0.4983 | +0.0556 |
| p08 | viral | 0.6333 | 0.7936 | 0.6906 | +0.0573 |
| p09 | viral | 0.5520 | 0.7273 | 0.6867 | +0.1347 |
| p10–p12 | dead | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| **mean12** | | 0.4978 | 0.5615 | 0.5446 | |
| **proxy** | | **52** | **56** | **56** | |
| **bars** | | (7,4,1) | (7,4,2) | (7,4,2) | |
| **q/n/v/d** | | 8/6/28/10 | 8/6/32/10 | 8/6/32/10 | |

Identical proxy to B-alone (56 LOSO, same bars, same regime split); the
only per-case moves vs B-alone are p02 +0.021, p03 +0.061, p06 −0.065
(LOSO). The p01 regression (0.0 vs v23 0.1078) is inherited from B-alone,
not caused by Hawkes. Verdict: **zero marginal value** — B already contains
accel, logslope, lg3/lg7, fade and last1_ratio, which are the same ratios
under different names.

### (c) Blend: w·pct(Hawkes-only z) + (1−w)·pct(H50-recon)

| w | fit proxy | LOSO proxy | LOSO bars | LOSO q/n/v/d | LOSO p01 |
|---|---|---|---|---|---|
| 0.1 (fixed grid) | 58 | **62** | (7, 5, 3) | 8/8/36/10 | 0.1171 (no regr.) |
| 0.2 (fixed grid) | 60 | 58 | (7, 5, 2) | 8/8/32/10 | 0.0000 (−0.108) |
| 0.3 (fixed grid) | 60 | 58 | (7, 5, 2) | 8/8/32/10 | 0.0000 (−0.108) |
| **NESTED** (inner LOSO picks w) | — | **58** | (7, 5, 2) | 8/8/32/10 | 0.0000 (−0.108) |

Nested per-case LOSO: p01 0.0000 · p02 0.0000 · p03 0.4935 · p04 0.3442 ·
p05 0.3833 · p06 0.4272 · p07 0.5645 · p08 0.6969 · p09 0.7273 ·
p10–p12 1.0000; mean12 0.5531. Inner weight picks: w=0.2 in 7/9 folds,
w=0.3 for outer p01, w=0.1 for outer p06 (selection by inner mean score
over the 8 training breakout cases; tie → smallest w). The fixed-grid
w=0.1 (62, no regressions) does not survive nesting: the inner procedure
almost never picks 0.1, and the +4 over nested is exactly the p06 0.4-bar
cell (0.4272 vs 0.3442 at w=0.2). Honest estimate for this blend: **58,
not 62**, and it fails the no-regression gate on p01. It also sits below
the same-protocol H50-recon (60).

### (d) Expected-DCG list length (artefak-84 style) vs fixed 6/9/10

| scorer | fixed-length LOSO proxy | EV-length LOSO proxy | EV lengths chosen |
|---|---|---|---|
| B+Hawkes logistic | 56 | **52** | 10 on every breakout case, 0 on dead |
| Hawkes-only logistic | 40 | **36** | 10 on every breakout case, 0 on dead |

EV loses 4 points in both cases and costs quiet weeks (q 8 → 4 for
B+Hawkes: p01 0.0 → 0.0734 but p03 0.4935 → 0.3590, a −0.095 regression).
Cause: the logistic probabilities are uncalibrated for this purpose —
Σ p over the pool is large, so the plug-in expected-score rule always
wants the maximum list (k=10), including on quiet weeks where the 7th–10th
picks are dilutive. EV length selection only helps when the probabilities
are calibrated (as in the 84 ensemble, whose mechanistic pA is); on a
plain logistic it is strictly worse than the fixed 6/9/10 rule. Rejected.

## 3. Rejected variants (all under the locked strict LOSO protocol)

| variant | fit proxy | LOSO proxy | LOSO bars | why rejected |
|---|---|---|---|---|
| (a2) Hawkes rank-sum, top-6 AUC features, no fitting | 14 | — (fit only) | (1,0,0) | collapses: p03–p09 mostly 0.0; percentile-averaging growth ratios with no level term ranks tiny growers |
| Single-feature ranking, slope7 | 18 | — | (2,0,0) | best single Hawkes feature; still level-blind |
| Single-feature ranking, log_decay | 14 | — | (1,0,0) | same failure |
| Single-feature ranking, accel / accel2 | 10 / 10 | — | (0,0,0) | same failure |
| Single-feature ranking, peak_recency (raw direction) | 10 | — | (0,0,0) | raw direction ranks stale peaks first; inverted it is AUC 0.773 but that signal is already fade/last1_ratio in B |
| (a) Hawkes-only logistic | 42 | 40 | (5,2,1) | ties M2; viral collapse p08 −0.427 |
| (b) B+Hawkes | 56 | 56 | (7,4,2) | zero marginal over B-alone (56); p01 regression inherited |
| (c) blend w=0.2 / 0.3 | 60 / 60 | 58 / 58 | (7,5,2) | p01 regression; no gain over H50-recon 60 |
| (c) blend w=0.1 fixed grid | 58 | 62 | (7,5,3) | **selection on LOSO**; nested version is 58 |
| (d) EV list length | 52 | 52 | (7,3,2) | −4 vs fixed lengths; always picks k=10 (uncalibrated p) |
| H50-recon with dead-excluded training | 56 | 52 | (7,4,1) | reproduces lab-85 converged 52 — protocol cell, not a Hawkes variant |

## 4. Honest verdict

1. **Hawkes does not beat H50 and does not approach 85.** Best honest
   Hawkes number is the nested blend at LOSO 58, below H50-recon 60 under
   the same protocol, and it carries a p01 regression (−0.108). The only
   number above H50 (fixed-grid w=0.1, 62) is selection bias priced at +4
   by its own nested run.
2. **The mechanism ceiling is 40 alone / +0 as an add-on.** Hawkes-only
   logistic = M2 = 40. The features' univariate signal (AUC up to 0.77)
   is real but redundant: every strong Hawkes feature is a re-expression
   of a ratio B already has (accel, slope≈logslope, decay≈fade,
   excite≈lg3/lg7, peak recency≈fade/last1_ratio). The parts that are
   genuinely new — the excitation kernel (AUC 0.63), the branching proxy
   (0.67), active-day consistency (anti-signal, 0.43–0.46) — are the weak
   parts. There is no second mechanism here, only the same growth-shape
   information in a different parametrisation.
3. **Why single-feature and rank-sum versions fail so badly (proxy 10–18)
   despite AUC 0.77:** AUC measures pairwise separation over the whole
   pool; the score only cares about the top 6–10 slots. Growth-shape
   features rank tiny fast growers above the mid-level games that actually
   break out, and without a level/quality term the list fills with games
   whose absolute rate can never cover the gap. This is the same ceiling
   the M2 lane found for level-free rankings.
4. **The actionable finding of this lane is the protocol one (§0).**
   Dead-in-training moves H50 52 → 60 under strict LOSO. That is bigger
   than any Hawkes effect measured here and it is not a Hawkes result —
   it needs a gate decision (Yuko/lead) before it is quoted or built on.
   If the gate keeps dead cases out of training, the standings are H50 52,
   nested Hawkes blend 58-measured-under-dead-in (not comparable), and the
   Hawkes work must be re-run under that protocol before any comparison.
   If the gate accepts dead-in-training, the standings are H50 60, nested
   blend 58, B+Hawkes 56 — Hawkes still loses.
5. **No candidate `main.py`.** Per the task condition (beat H50 under
   strict LOSO without regression vs v23 on any case), nothing qualifies:
   the nested blend fails on p01, (b) fails on p01/p06, (a) fails
   broadly, (d) fails on p01/p03.

## 5. Files

- `hawkes.py` — full lab: features, AUCs, scorers (a)/(a2)/(b)/(c)/(c-nested)/(d), H50 ablation. Imports `common`, `features2`, `v23_true`, `search2`, `model`, `core` read-only (never edited lab-better, lab-85, or any repo). No network, no GitHub, no make.fun API, no recorder/seal/submit.
- `hawkes.log` — complete run output (all tables above verbatim).
- `b_alone.py` — B-alone reference run (dead-in vs dead-excluded).
- `REPORT-hawkes.md` — this file.

## 6. Caveats

- The nested blend's inner selection uses inner *mean* score (proxy needs
  all 12 cases; the outer case is missing from the inner set), tie →
  smallest w. Inner fits use 4000 iters vs 6000 outer; inner means
  0.39–0.48 are close across weights, so weight picks are fragile — the
  nested 58 should be read as 56–58, not a point.
- Dead-in-training (+8 for H50) is a single-convention comparison on 12
  snapshots; two bar cells (p07, p09 crossing 0.6) carry the whole effect.
  It is reported as a finding to be gated, not as a claimed improvement.
- 12 snapshots is a small sample; proxy granularity is ±2–4 points per
  bar cell. All "±4" differences in this report are one cell.
