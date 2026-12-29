"""Cross-model consistency of per-item interaction sizes (output of item_interaction.py).

Question: do the SAME items carry large interactions in different models? For each pair of models
(A, B), construction, and layer (B's layer matched to A's by relative depth):

  r_AB   Spearman between A's per-item interaction on sentence-half 1 and B's on half 2 (and A2 vs
         B1), averaged over the outer sentence splits. Different sentences on the two sides, so a
         shared odd context can't inflate agreement.
  rel_A  Same-model split-half reliability, A half 1 vs A half 2, averaged over splits.
  ceil   sqrt(rel_A * rel_B): the agreement two models would show if they ranked items identically
         up to sampling noise. r_dis = r_AB / ceil.

Partial versions residualize each side's ranks on covariates before correlating (and do the same
for the reliabilities):
  item   that model's own item-effect size (same half): could a shared item structure, passed
         through any nonlinearity, explain the shared interaction?
  nv     log(n_noun / n_verb) (or nsubj / obj) in the measured sentences
  freq   log frequency of the form in THAT model's training corpus (Pile for Pythia, BabyLM corpus
         for BabyLM). POS items only.
Intervals: 2.5th-97.5th percentile over a bootstrap of items (same resample on every split).
Items: those with >= 2 tokens per cell in every sentence half of every outer split, for both
models (68 of 78 POS items, 43 of 49 role items). The dropped items miss 1-5 of 40 halves.
Frequencies: data/llm_item_freq/pile_pos_items.csv (pile_counts.py) and data/llm_usage/counts.csv
(usage_sample.py), so those two have to run first.

  python scripts/llm/analyze_item_interaction.py   (base conda; ~20 min)
  -> data/llm_item_interaction/summary_pairs.csv
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parents[2]
IN = REPO / "data/llm_item_interaction"
FREQ = REPO / "data/llm_item_freq"
N_BOOT = 1000
SEED = 964

TIER = {"pythia-160m": "S", "opt-babylm-125m": "S", "pythia-410m": "M", "opt-babylm-350m": "M",
        "pythia-1.4b": "L", "opt-babylm-1.3B": "L"}


def short(m):
    m = m.split("/")[-1]
    return m.replace("-20eps-seed964", "")


def load():
    df = pd.concat([pd.read_csv(p) for p in sorted(IN.glob("*__*.csv.gz"))], ignore_index=True)
    df["model"] = df.model.map(short)
    df["family"] = np.where(df.model.str.startswith("pythia"), "pythia", "babylm")
    return df


def freq_table():
    p = pd.read_csv(FREQ / "pile_pos_items.csv").set_index("item").count_total
    b = pd.read_csv(REPO / "data/llm_usage/counts.csv").set_index("item").tokens  # usage_sample.py
    return {"pythia": np.log(p), "babylm": np.log(b)}


def resid(y, Z):
    """Residualize the columns of y (n, K) on covariate matrix Z (n, p) (+ intercept), per column
    when Z is (K, n, p)."""
    if Z is None:
        return y - y.mean(0)
    out = np.empty_like(y)
    for k in range(y.shape[1]):
        Zk = Z[k] if Z.ndim == 3 else Z
        D = np.column_stack([np.ones(len(y)), Zk])
        beta, *_ = np.linalg.lstsq(D, y[:, k], rcond=None)
        out[:, k] = y[:, k] - D @ beta
    return out


def corr_cols(a, b, idx=None):
    """Column-wise Pearson of a, b (n, K); with idx (B, n) bootstrap rows -> (B, K)."""
    if idx is None:
        a = a - a.mean(0); b = b - b.mean(0)
        return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))
    a, b = a[idx], b[idx]                                         # (B, n, K)
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


def halves(sub, items, K):
    """(n_items, K) arrays of ranked int_size and item_size for half 1 and half 2."""
    out = {}
    for h in (1, 2):
        s = sub[sub.half == h]
        for col in ("int_size", "item_size"):
            w = s.pivot(index="item", columns="split", values=col).loc[items, range(K)].to_numpy()
            out[(col, h)] = np.apply_along_axis(rankdata, 0, w)
    return out


def pair_stats(HA, HB, covA, covB, boot):
    """Returns dict of point estimates and bootstrap draws for r_AB, rel_A, rel_B."""
    def side(H, cov, h):
        y = H[("int_size", h)]
        if cov is None:
            return resid(y, None)
        Z = cov(H, h)
        return resid(y, Z)
    a1, a2 = side(HA, covA, 1), side(HA, covA, 2)
    b1, b2 = side(HB, covB, 1), side(HB, covB, 2)
    res = {}
    for idx, tag in ((None, "pt"), (boot, "bt")):
        rab = 0.5 * (corr_cols(a1, b2, idx) + corr_cols(a2, b1, idx))
        ra = corr_cols(a1, a2, idx); rb = corr_cols(b1, b2, idx)
        res[tag] = (rab.mean(-1), ra.mean(-1), rb.mean(-1))
    return res


def make_cov(kind, fam, items, nv, freq):
    """Covariate builder for one model: returns f(H, half) -> Z, or None."""
    if kind == "none":
        return None
    parts_static = []
    if "nv" in kind:
        parts_static.append(rankdata(nv))
    if "freq" in kind:
        parts_static.append(rankdata(freq[fam].reindex(items).to_numpy()))
    static = np.column_stack(parts_static) if parts_static else None

    def f(H, h):
        K = H[("int_size", h)].shape[1]
        cols = []
        for k in range(K):
            z = [] if static is None else [static]
            if "item" in kind:
                z.append(H[("item_size", h)][:, [k]])
            cols.append(np.column_stack(z))
        return np.stack(cols)
    return f


def main():
    df = load()
    freq = freq_table()
    K = int(df.split.max()) + 1
    rng = np.random.default_rng(SEED)
    models = sorted(df.model.unique(), key=lambda m: ("SML".index(TIER[m]), m))
    nlay = df.groupby("model").layer.max().to_dict()

    # pairs: (A_model, A_init, B_model, B_init, type)
    pairs = []
    for a, b in combinations(models, 2):
        fa, fb = ("pythia" if x.startswith("pythia") else "babylm" for x in (a, b))
        same = fa == fb
        for ia, ib in (("pretrained", "pretrained"), ("random", "random")):
            t = ("within" if same else "cross") + ("_trained" if ia == "pretrained" else "_random")
            pairs.append((a, ia, b, ib, t, TIER[a] == TIER[b]))
    for m in models:
        pairs.append((m, "pretrained", m, "random", "trained_vs_random", True))

    groups = {k: g for k, g in df[df.split >= 0].groupby(["model", "init", "construction", "layer"])}
    full = df[df.split < 0]
    rows = []
    for cons in ("pos", "role"):
        kinds = ["none", "item", "nv", "item+nv"] + (["freq", "item+nv+freq"] if cons == "pos" else [])
        for a, ia, b, ib, ptype, matched in pairs:
            if nlay[a] > nlay[b]:
                a, ia, b, ib = b, ib, a, ia
            for la in range(nlay[a] + 1):
                lb = int(round(la * nlay[b] / nlay[a]))
                ga, gb = groups[(a, ia, cons, la)], groups[(b, ib, cons, lb)]
                items = sorted(set.intersection(*[set(g[(g.split == k) & (g.half == h)].item)
                                                  for g in (ga, gb) for k in range(K) for h in (1, 2)]))
                n = len(items)
                HA, HB = halves(ga, items, K), halves(gb, items, K)
                fa = full[(full.model == a) & (full.init == ia) & (full.construction == cons) &
                          (full.layer == la)].set_index("item").loc[items]
                nv = np.log(fa.n_c1.to_numpy() / fa.n_c2.to_numpy())
                boot = rng.integers(0, n, (N_BOOT, n))
                for kind in kinds:
                    covA = make_cov(kind, "pythia" if a.startswith("pythia") else "babylm", items, nv, freq)
                    covB = make_cov(kind, "pythia" if b.startswith("pythia") else "babylm", items, nv, freq)
                    st = pair_stats(HA, HB, covA, covB, boot)
                    rab, ra, rb = st["pt"]
                    brab, bra, brb = st["bt"]
                    bdis = brab / np.sqrt(np.clip(bra * brb, 1e-6, None))
                    rows.append(dict(construction=cons, A=a, A_init=ia, B=b, B_init=ib, pair_type=ptype,
                                     size_matched=matched, layer_A=la, layer_B=lb,
                                     rel_depth=la / nlay[a], n_items=n, partial=kind,
                                     r=rab, r_lo=np.percentile(brab, 2.5), r_hi=np.percentile(brab, 97.5),
                                     rel_A=ra, rel_B=rb, ceiling=np.sqrt(max(ra * rb, 0)),
                                     r_dis=rab / np.sqrt(ra * rb) if ra * rb > 0 else np.nan,
                                     r_dis_lo=np.percentile(bdis, 2.5), r_dis_hi=np.percentile(bdis, 97.5)))
            print(cons, a, ia, b, ib, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(IN / "summary_pairs.csv", index=False)
    print("wrote", IN / "summary_pairs.csv", len(out))


if __name__ == "__main__":
    main()
