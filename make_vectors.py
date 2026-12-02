"""make_vectors.py: builds stocks.csv and managers.csv (16-d vectors, scored by cosine).

Runs offline from data/*.csv and external.parquet:   python make_vectors.py
Deterministic (fixed seeds, float64, single thread, deterministic torch ops).

Method (details in design.md). Only holdings public by 2026-03-02 are used.
  d1       IPO axis: stocks = 1 if a 2025/2026 listing else 0; investors = standardised
           log(1 + number of new listings held), i.e. appetite for new issues.
  d2..d9   two-tower cosine model fitted to the holdings matrix (latest report = 1, older
           reports decayed 0.75 per quarter): investor vectors are free; a stock vector is
           features @ W plus a free residual for stocks with history. Features = PCA of the
           MiniLM embedding of the business section of a dated SEC filing + SIC one-hots +
           IPO flag. A second loss on features @ W alone trains the cold-start path used by
           the 2026 listings, which have no residual.
  d10..d16 text profile: stocks = first 7 text PCA components; investors = holding-weighted
           mean of those of the stocks they hold.
Each block is unit-normalised and weighted, so the cosine is a weighted sum of block cosines.
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
K = 16
DECISION = "2026-03-02"

DEFAULTS = dict(
    method="tower",      # "tower" (cosine two-tower) or "svd" (SVD + ridge; baseline)
    text="minilm",       # embedding in external.parquet: bge, mpnet, minilm, "a+b" or "all"
    n_text=32,           # PCA components of the text embedding used as features
    center_form=False,   # subtract each document type's mean embedding before PCA
    sic_levels=(1, 2, 3),  # SIC digits used as one-hot features (division, major group, group)
    decay=0.75,          # weight of a holding last reported one quarter before the latest report
    # dimension budget: 1 IPO axis + (16 - 1 - prof_dims) two-tower dims + prof_dims text-profile dims
    ipo_axis=1.0,        # weight of the investor IPO-appetite coordinate (0 = no IPO axis)
    ipo_a=1.0,           # IPO stocks' coordinate on the IPO axis (established stocks: 0)
    prop_mode="count",   # IPO appetite = log(1 + #IPO positions) ("count") or smoothed share ("share")
    prof_dims=7,         # text-profile block: investor = mean text vector of its holdings
    prof_w=0.6,          # weight of the text-profile block relative to the two-tower block
    # two-tower training
    ipo_w=1.0,           # loss weight of IPO columns
    epochs=600, lr=0.03, l2_u=1e-3, l2_w=1e-3, l2_r=3e-2, lam_cold=1.0, neg_w=1.0, scale=8.0,
    # svd baseline
    svd_pow=0.5, ridge=10.0,
    seed=0,
)


# ----------------------------------------------------------------------------- data
def load_data(data_dir=os.path.join(HERE, "data")):
    h = pd.read_csv(os.path.join(data_dir, "holdings.csv"))
    f = pd.read_csv(os.path.join(data_dir, "filings.csv"))
    c = pd.read_csv(os.path.join(data_dir, "companies.csv"))
    m = pd.read_csv(os.path.join(data_dir, "manager_info.csv"))
    return h, f, c, m


def load_external(path=os.path.join(HERE, "external.parquet")):
    return pd.read_parquet(path).set_index("stock_id")


def interaction_matrix(h, f, managers, stocks, D, decay):
    """M[i, j] = decay**age of the most recent report (public by D) in which i held j."""
    fd = f[f.filing_date <= D]
    latest = fd.groupby("manager_id").quarter_end.max()
    qs = sorted(fd.quarter_end.unique())
    qidx = {q: k for k, q in enumerate(qs)}
    hd = h[(h.filing_date <= D)].copy()
    hd["age"] = [qidx[lq] - qidx[q] for q, lq in zip(hd.quarter_end, hd.manager_id.map(latest))]
    hd["w"] = decay ** hd["age"].clip(lower=0)
    w = hd.groupby(["manager_id", "stock_id"]).w.max().reset_index()
    mi = {x: k for k, x in enumerate(managers)}
    si = {x: k for k, x in enumerate(stocks)}
    M = np.zeros((len(managers), len(stocks)))
    M[w.manager_id.map(mi).values, w.stock_id.map(si).values] = w.w.values
    return M


def stock_features(ext, comp, stocks, D, P):
    """Side information for every stock (works the same for stocks with and without holdings).
    Transformations (PCA, list of SIC categories) are fitted only on filings public by D."""
    names = ["bge", "mpnet", "minilm"] if P["text"] == "all" else P["text"].split("+")
    E = np.hstack([np.vstack(ext.loc[stocks, f"emb_{n}"].values).astype(np.float64) for n in names])
    fd = ext.loc[stocks, "filing_date"].fillna("0000").values
    pub = fd <= D
    if P["center_form"]:
        annual = (comp.set_index("stock_id").loc[stocks, "status"] == "established").values
        for g in (annual, ~annual):
            if (pub & g).any():
                E[g] = E[g] - E[pub & g].mean(0)
    mu = E[pub].mean(0)
    _, _, Vt = np.linalg.svd(E[pub] - mu, full_matrices=False)
    T = (E - mu) @ Vt[:P["n_text"]].T
    T = T / np.sqrt((T[pub] ** 2).sum(1).mean())
    blocks = [T]
    sic = ext.loc[stocks, "sic"].astype(int).values
    for lev in P["sic_levels"]:
        code = np.where(sic > 0, sic // 10 ** (4 - lev), -1)
        cats, cnt = np.unique(code[pub], return_counts=True)
        cats = cats[(cnt >= 2) & (cats >= 0)]    # a code shared by >= 2 companies public by D
        oh = (code[:, None] == cats[None, :]).astype(float)
        blocks.append(oh / np.sqrt(len(P["sic_levels"])))
    status = comp.set_index("stock_id").loc[stocks, "status"].values
    blocks.append((status != "established").astype(float)[:, None])     # IPO flag
    blocks.append(np.ones((len(stocks), 1)))
    return np.hstack(blocks)


# ----------------------------------------------------------------------------- models
def _normalize(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(n > 0, n, 1)


def fit_svd(M, F, warm, P, K=K):
    """Truncated SVD of the idf-weighted, row-normalised holdings; ridge from features for cold stocks."""
    Mw = M[:, warm]
    df = (Mw > 0).sum(0)
    X = Mw * np.log((Mw.shape[0] + 1) / (df + 1))[None, :]
    X = _normalize(X)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    inv = U[:, :K] * s[:K] ** P["svd_pow"]
    vw = Vt[:K].T * s[:K] ** (1 - P["svd_pow"])
    A = F[warm]
    W = np.linalg.solve(A.T @ A + P["ridge"] * np.eye(A.shape[1]), A.T @ vw)
    V = F @ W
    V[warm] = vw
    return inv, V


def fit_tower(M, F, warm, active, P, is_ipo, K=K):
    import torch
    torch.manual_seed(P["seed"])
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dt = torch.float64
    Y = torch.tensor(M[np.ix_(active, warm)], dtype=dt)          # targets in [0, 1]
    Fw = torch.tensor(F[warm], dtype=dt)
    Fa = torch.tensor(F, dtype=dt)
    n_i, n_j, p = Y.shape[0], Y.shape[1], F.shape[1]
    g = torch.Generator().manual_seed(P["seed"])
    U = (0.1 * torch.randn(n_i, K, generator=g, dtype=dt)).requires_grad_()
    W = (0.1 * torch.randn(p, K, generator=g, dtype=dt)).requires_grad_()
    R = torch.zeros(n_j, K, dtype=dt, requires_grad=True)
    c = torch.tensor([-2.0], dtype=dt, requires_grad=True)
    wt = torch.where(Y > 0, torch.ones_like(Y), P["neg_w"] * torch.ones_like(Y))
    wt = wt * torch.tensor(np.where(is_ipo[warm], P["ipo_w"], 1.0), dtype=dt)[None, :]
    opt = torch.optim.Adam([U, W, R, c], lr=P["lr"])

    def bce(Vs):
        cos = torch.nn.functional.normalize(U, dim=1) @ torch.nn.functional.normalize(Vs, dim=1).T
        logit = P["scale"] * cos + c
        return (wt * torch.nn.functional.binary_cross_entropy_with_logits(logit, Y, reduction="none")).sum() / wt.sum()

    for _ in range(P["epochs"]):
        opt.zero_grad()
        base = Fw @ W
        loss = bce(base + R) + P["lam_cold"] * bce(base) \
            + P["l2_u"] * (U ** 2).sum(1).mean() + P["l2_w"] * (W ** 2).sum() + P["l2_r"] * (R ** 2).sum(1).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        V = (Fa @ W).clone()
        V[torch.tensor(warm)] += R
        inv = np.zeros((M.shape[0], K))
        inv[active] = U.numpy()
    return inv, V.numpy()


def ipo_appetite(M, is_ipo, P):
    """Standardised appetite for new listings, from the IPOs each investor held (holdings public by D)."""
    ipo_cols = is_ipo & (M.max(0) > 0)
    if not ipo_cols.any():
        return np.zeros(M.shape[0])
    n_ipo = M[:, ipo_cols].sum(1)
    if P["prop_mode"] == "share":
        n_all = M.sum(1)
        rate = n_ipo.sum() / max(n_all.sum(), 1e-9)
        x = (n_ipo + 5 * rate) / (n_all + 5)
    else:
        x = np.log1p(n_ipo)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def build(h, f, comp, mgr, ext, D, hide=(), **kw):
    """Vectors for all managers and stocks using only holdings public by D.
    hide: stock ids whose holdings are masked (used only for validation)."""
    P = {**DEFAULTS, **kw}
    h = h[~h.stock_id.isin(set(hide))]
    managers = mgr.manager_id.tolist()
    stocks = comp.stock_id.tolist()
    M = interaction_matrix(h, f, managers, stocks, D, P["decay"])
    warm = np.where(M.max(0) > 0)[0]
    active = np.where(M.max(1) > 0)[0]
    F = stock_features(ext, comp, stocks, D, P)
    is_ipo = (comp.status != "established").values
    k = K - (1 if P["ipo_axis"] > 0 else 0) - P["prof_dims"]
    if P["method"] == "svd":
        inv, V = fit_svd(M, F, warm, P, k)
    else:
        inv, V = fit_tower(M, F, warm, active, P, is_ipo, k)
    # an investor with no history gets the average direction (never a zero vector)
    fill = _normalize(inv[active]).mean(0)
    inv[M.max(1) == 0] = fill
    inv, V = _normalize(inv), _normalize(V)
    if P["prof_dims"] > 0:
        T = _normalize(F[:, :P["prof_dims"]])          # leading text PCA components
        Ui = _normalize(M @ T)
        Ui[M.max(1) == 0] = _normalize(T[warm].mean(0, keepdims=True))
        inv = np.hstack([inv, P["prof_w"] * Ui])
        V = np.hstack([V, P["prof_w"] * T])
        inv, V = _normalize(inv), _normalize(V)
    if P["ipo_axis"] > 0:
        z = ipo_appetite(M, is_ipo, P)
        inv = np.hstack([P["ipo_axis"] * z[:, None], inv])
        V = np.hstack([P["ipo_a"] * is_ipo[:, None].astype(float), V])
        inv, V = _normalize(inv), _normalize(V)
    cols = [f"d{k}" for k in range(1, K + 1)]
    I = pd.DataFrame(inv, columns=cols); I.insert(0, "manager_id", managers)
    S = pd.DataFrame(V, columns=cols); S.insert(0, "stock_id", stocks)
    return S, I


def main():
    h, f, c, m = load_data()
    ext = load_external()
    S, I = build(h, f, c, m, ext, DECISION)
    S.to_csv(os.path.join(HERE, "stocks.csv"), index=False, float_format="%.8f")
    I.to_csv(os.path.join(HERE, "managers.csv"), index=False, float_format="%.8f")
    print("wrote stocks.csv", S.shape, "and managers.csv", I.shape)


if __name__ == "__main__":
    main()
