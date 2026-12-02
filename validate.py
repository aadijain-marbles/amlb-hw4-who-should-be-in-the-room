"""validate.py: historical replays of the three tests, using only information public at each
simulated decision date (holdings by filing date; filings/text by filing date).

  T1/T2 'late'  : decide 2025-11-14 (Sep-2025 reports public). Score the IPOs listed Oct-Dec 2025
                  against Dec-2025 holdings. Q3-2025 IPOs are warm training examples, as the
                  2025H2 IPOs are in the real task.
  T1/T2 'early' : decide 2025-08-14 (Jun-2025 reports). Score all 53 2025H2 IPOs at the first
                  quarter-end on/after listing. No IPO in training (harder than the real task).
  T3            : decide 2025-08-14, snapshot = Jun-2025 report, outcome = new positions in Dec 2025
                  (6 months, as Dec-2025 -> Jun-2026 in the real test).
Usage: python validate.py [key=value ...]   (overrides make_vectors.DEFAULTS)
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import make_vectors as mv


def auc(scores, labels):
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    n1, n0 = labels.sum(), (~labels).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(scores)
    return (r[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def cosmat(S, I):
    s = S.set_index("stock_id").to_numpy(); i = I.set_index("manager_id").to_numpy()
    s = s / np.linalg.norm(s, axis=1, keepdims=True); i = i / np.linalg.norm(i, axis=1, keepdims=True)
    return pd.DataFrame(i @ s.T, index=I.manager_id, columns=S.stock_id)


def first_qe(d):
    for q in ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]:
        if d <= q:
            return q
    return None


def test12(C, h, f, listings):
    """listings: list of (stock_id, quarter_end). Returns (T1 mean AUC, T2 mean, n scored)."""
    held, aucs = {}, []
    for s, q in listings:
        filers = set(f[f.quarter_end == q].manager_id)
        holders = set(h[(h.quarter_end == q) & (h.stock_id == s)].manager_id) & filers
        if len(holders) < 3:
            continue
        inv = sorted(filers)
        aucs.append(auc(C.loc[inv, s].values, [i in holders for i in inv]))
        held[s] = holders
    pair_scores = []
    for a, b in itertools.combinations(sorted(held), 2):
        ia, ib = held[a] - held[b], held[b] - held[a]
        if not ia or not ib:
            continue
        x = C.loc[sorted(ia), a].values[:, None] + C.loc[sorted(ib), b].values[None, :]
        y = C.loc[sorted(ia), b].values[:, None] + C.loc[sorted(ib), a].values[None, :]
        pair_scores.append(((x > y) + 0.5 * (x == y)).mean())
    return np.nanmean(aucs), np.mean(pair_scores), len(aucs)


def test3(C, h, f, comp, q0, q1, trading):
    h0 = h[h.quarter_end == q0]; h1 = h[h.quarter_end == q1]
    f1 = set(f[f.quarter_end == q1].manager_id)
    pop = h0.groupby("stock_id").manager_id.nunique().reindex(trading).fillna(0)
    held0 = h0.groupby("manager_id").stock_id.apply(set).to_dict()
    held1 = h1.groupby("manager_id").stock_id.apply(set).to_dict()
    new = {i: held1.get(i, set()) - held0.get(i, set()) for i in f1}
    n_new = pd.Series([s for i in f1 for s in new[i] if s in set(trading)]).value_counts()
    keep = [s for s in trading if n_new.get(s, 0) >= 3]
    grp = pd.qcut(pop[keep].rank(method="first"), 4, labels=False)
    res = []
    for i in sorted(f1):
        cand = [s for s in keep if s not in held0.get(i, set())]
        g_aucs = []
        for g in range(4):
            cs = [s for s in cand if grp[s] == g]
            if len(cs) < 3:
                continue
            a = auc(C.loc[i, cs].values, [s in new[i] for s in cs])
            if not np.isnan(a):
                g_aucs.append(a)
        if g_aucs:
            res.append(np.mean(g_aucs))
    return np.mean(res)


def run(**kw):
    h, f, comp, mgr = mv.load_data()
    ext = mv.load_external(os.environ.get("EXT", os.path.join(mv.HERE, "external.parquet")))
    ipo = comp[comp.status == "ipo_2025H2"]
    out = {}
    # late: decision 2025-11-14
    S, I = mv.build(h, f, comp, mgr, ext, "2025-11-14", **kw)
    C = cosmat(S, I)
    L = [(s, "2025-12-31") for s, d in zip(ipo.stock_id, ipo.listing_date) if d >= "2025-10-01"]
    out["T1_late"], out["T2_late"], out["n_late"] = test12(C, h, f, L)
    # masked CV at decision 2025-11-14: hide one fold of Q3-2025 IPOs, score them at 2025-09-30
    q3 = [s for s, d in zip(ipo.stock_id, ipo.listing_date) if d < "2025-10-01"]
    t1s, t2s, ns = [], [], 0
    for k in range(3):
        fold = q3[k::3]
        S, I = mv.build(h, f, comp, mgr, ext, "2025-11-14", hide=fold, **kw)
        a, b, n = test12(cosmat(S, I), h, f, [(s, "2025-09-30") for s in fold])
        t1s.append(a * n); t2s.append(b); ns += n
    out["T1_cv"], out["T2_cv"], out["n_cv"] = sum(t1s) / ns, float(np.mean(t2s)), ns
    # masked CV at the real decision date: hide a fold of 2025H2 IPOs, score them at 2025-12-31
    if os.environ.get("CV26", "1") == "1":
        allipo = ipo.stock_id.tolist()
        t1s, t2s, ns = [], [], 0
        for k in range(3):
            fold = allipo[k::3]
            S, I = mv.build(h, f, comp, mgr, ext, mv.DECISION, hide=fold, **kw)
            a, b, n = test12(cosmat(S, I), h, f, [(s, "2025-12-31") for s in fold])
            t1s.append(a * n); t2s.append(b); ns += n
        out["T1_cv26"], out["T2_cv26"], out["n_cv26"] = sum(t1s) / ns, float(np.mean(t2s)), ns
    # early: decision 2025-08-14
    S, I = mv.build(h, f, comp, mgr, ext, "2025-08-14", **kw)
    C = cosmat(S, I)
    L = [(s, first_qe(d)) for s, d in zip(ipo.stock_id, ipo.listing_date)]
    out["T1_early"], out["T2_early"], out["n_early"] = test12(C, h, f, L)
    trading = comp[comp.status == "established"].stock_id.tolist()
    out["T3"] = test3(C, h, f, comp, "2025-06-30", "2025-12-31", trading)
    return out


if __name__ == "__main__":
    kw = {}
    for a in sys.argv[1:]:
        k, v = a.split("=")
        d = mv.DEFAULTS[k]
        kw[k] = (v == "True") if isinstance(d, bool) else v if isinstance(d, str) else type(d)(v) if not isinstance(d, tuple) else tuple(int(x) for x in v.split(","))
    r = run(**kw)
    print(kw, " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()), flush=True)
