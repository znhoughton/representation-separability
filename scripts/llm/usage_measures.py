"""Usage step 2: per-item usage measures from usage_sample.py's occurrence sample, and their
Spearman correlations with the cross-model interaction rank (printed; exploratory screen).

Uses: POS = spaCy NOUN / VERB uses of the form; role = NOUN uses with dep nsubj / dobj.
Every per-use measure uses exactly M occurrences per use (random subsample, averaged over R draws),
so sample size can't drive it. Items with < M occurrences in a use are dropped (reported).

  contextual diversity  log # of 1000-line / 100-line pseudo-documents; domain entropy (rate-normalized)
  semantic diversity    1 - mean pairwise cosine of binary bag-of-lemma context vectors (+-5 words),
                        per use; item = mean of the two uses
  type frequency        # distinct head lemmas among M occurrences (role: governing verb), and
                        # distinct context lemmas ("ctxtypes"), per use. CONTEXT-DIVERSITY GAP
                        in the paper (column `gap`) = ctxtypes_absdiff, |use 1 - use 2|
  opacity               1 - cos(use-1, use-2 PPMI context vectors) = CONTEXT DISSIMILARITY in the
                        paper (column `opacity`); and the
                        interaction analogue ||(c1 - c2) - mean over items (c1 - c2)|| on unit vectors
  WordNet (POS only)    # noun senses, # verb senses, share of noun senses with a derivational link to
                        a verb sense of the same word
Context vocabulary: every lemma seen, nothing filtered (the reported version). STOP_N=100 MINC=20
in the environment drops the 100 most common and the rarer-than-20 lemmas; opacity is unchanged by
it (Spearman with the interaction rank .37-.40 under all four combinations).
Screen target: mean percentile of interaction size across the 6 trained models, final layer and
mean over rel_depth >= .5; raw and partial on log token frequency.

  python scripts/llm/usage_measures.py [usage_dir]   (base conda; default data/llm_usage)
  -> usage_measures.csv. Next: usage_dataset.py.
"""
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

REPO = Path(__file__).resolve().parents[2]
U = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "data/llm_usage"
M, R, SEED = 200, 5, 964
CLASSES = {"pos": (("pos", "NOUN"), ("pos", "VERB")), "role": (("dep", "nsubj"), ("dep", "dobj"))}

occ = pd.DataFrame(pickle.load(open(U / "occurrences.pkl", "rb")),
                   columns=["item", "line", "domain", "pos", "dep", "head", "head_pos", "head_off", "ctx"])
counts = pd.read_csv(U / "counts.csv").set_index("item")
cfreq = Counter(l for c in occ.ctx for l in c)
STOP_N, MINC = int(os.environ.get("STOP_N", 0)), int(os.environ.get("MINC", 1))
stop = {w for w, _ in cfreq.most_common(STOP_N)}
vocab = [w for w, c in cfreq.most_common() if w not in stop and c >= MINC]
vidx = {w: i for i, w in enumerate(vocab)}
V = len(vocab)
print("context vocab", V, flush=True)


def bow(ctxs):
    X = np.zeros((len(ctxs), V), np.float32)
    for r, c in enumerate(ctxs):
        for l in c:
            j = vidx.get(l)
            if j is not None:
                X[r, j] = 1.0
    return X


def ppmi(C, tot_col):
    """C: (k, V) count rows; PPMI against the pooled column distribution."""
    p_w = tot_col / tot_col.sum()
    out = []
    for row in C:
        s = row.sum()
        if s == 0:
            out.append(row); continue
        with np.errstate(divide="ignore", invalid="ignore"):
            pmi = np.log((row / s) / p_w)
        out.append(np.where(np.isfinite(pmi) & (pmi > 0), pmi, 0.0))
    return np.array(out)


def target_ranks():
    sys.path.insert(0, str(REPO / "scripts/llm"))
    from analyze_item_interaction import load
    df = load(); f = df[(df.split < 0) & (df.init == "pretrained")].copy()
    f["L"] = f.groupby("model").layer.transform("max")
    f["pct"] = f.groupby(["model", "construction", "layer"]).int_size.rank(pct=True)
    fin = f[f.layer == f.L].groupby(["construction", "item"]).pct.mean().rename("rank_final")
    late = f[f.rel_depth >= .5].groupby(["construction", "item"]).pct.mean().rename("rank_late")
    return pd.concat([fin, late], axis=1)


def wordnet_feats(w):
    from nltk.corpus import wordnet as wn
    ns, vs = wn.synsets(w, "n"), wn.synsets(w, "v")
    vset = set(vs)
    linked = 0
    for s in ns:
        lem = [l for l in s.lemmas() if l.name().lower() == w]
        if any(d.synset() in vset for l in lem for d in l.derivationally_related_forms()):
            linked += 1
    return dict(wn_noun_senses=len(ns), wn_verb_senses=len(vs),
                wn_linked_share=linked / len(ns) if ns else np.nan)


tr = target_ranks()
rng = np.random.default_rng(SEED)
results = {}
for cons, ((k1, v1), (k2, v2)) in CLASSES.items():
    items = sorted(tr.loc[cons].index)
    o = occ[occ.item.isin(items)]
    if cons == "role":
        o = o[o.pos == "NOUN"]
    rows = []; dropped = []
    cents = {}
    for w in items:
        ow = o[o.item == w]
        g1, g2 = ow[ow[k1] == v1], ow[ow[k2] == v2]
        if len(g1) < M or len(g2) < M:
            dropped.append((w, len(g1), len(g2))); continue
        r = dict(item=w, n1_sample=len(g1), n2_sample=len(g2))
        sd, heads, ctxt, cen = {1: [], 2: []}, {1: [], 2: []}, {1: [], 2: []}, {1: [], 2: []}
        for _ in range(R):
            for c, g in ((1, g1), (2, g2)):
                s = g.iloc[rng.choice(len(g), M, replace=False)]
                X = bow(s.ctx.tolist())
                nrm = np.linalg.norm(X, axis=1); keep = nrm > 0
                Xn = X[keep] / nrm[keep, None]
                G = Xn @ Xn.T; m = len(Xn)
                sd[c].append(1 - (G.sum() - m) / (m * (m - 1)))
                heads[c].append(s.loc[s.head_off != 0, "head"].nunique())
                ctxt[c].append(len({l for cc in s.ctx for l in cc}))
                cen[c].append(X.sum(0))
        for c in (1, 2):
            r[f"semdiv_{c}"] = np.mean(sd[c]); r[f"headtypes_{c}"] = np.mean(heads[c])
            r[f"ctxtypes_{c}"] = np.mean(ctxt[c])
        cents[w] = (np.sum(cen[1], 0), np.sum(cen[2], 0))
        rows.append(r)
    m = pd.DataFrame(rows).set_index("item")
    tot = np.sum([a + b for a, b in cents.values()], 0) + 1e-9
    U1 = {}; U2 = {}
    for w, (a, b) in cents.items():
        pa, pb = ppmi(np.stack([a, b]), tot)
        m.loc[w, "opacity_cos"] = 1 - pa @ pb / (np.linalg.norm(pa) * np.linalg.norm(pb))
        U1[w], U2[w] = pa / np.linalg.norm(pa), pb / np.linalg.norm(pb)
    D = np.stack([U1[w] - U2[w] for w in m.index]); D -= D.mean(0)
    m["opacity_gamma"] = np.linalg.norm(D, axis=1)
    for c in ("semdiv", "headtypes", "ctxtypes"):
        m[c] = (m[c + "_1"] + m[c + "_2"]) / 2
        m[c + "_absdiff"] = (m[c + "_1"] - m[c + "_2"]).abs()
    cn = counts.reindex(m.index)
    m["log_freq"] = np.log(cn.tokens); m["log_cd1000"] = np.log(cn.cd1000); m["log_cd100"] = np.log(cn.cd100)
    m["domain_entropy"] = cn.domain_entropy
    m["log_spacy_ratio"] = np.log(m.n1_sample / m.n2_sample)  # class balance in the sample (capped at K lines)
    if cons == "pos":
        for w in m.index:
            for kk, vv in wordnet_feats(w).items():
                m.loc[w, kk] = vv
    m = m.join(tr.loc[cons])
    results[cons] = m
    print(f"\n===== {cons}: {len(m)} items (dropped {len(dropped)} with < {M} per class: "
          f"{', '.join(f'{w}({a},{b})' for w, a, b in dropped)})")
    feats = ["log_freq", "log_cd1000", "log_cd100", "domain_entropy", "semdiv", "semdiv_absdiff",
             "headtypes", "headtypes_absdiff", "ctxtypes", "ctxtypes_absdiff", "opacity_cos", "opacity_gamma"]
    if cons == "pos":
        feats += ["wn_noun_senses", "wn_verb_senses", "wn_linked_share"]
    lf = rankdata(m.log_freq)
    def partial(y, x):
        D = np.column_stack([np.ones(len(lf)), lf])
        ry = y - D @ np.linalg.lstsq(D, y, rcond=None)[0]; rx = x - D @ np.linalg.lstsq(D, x, rcond=None)[0]
        return np.corrcoef(ry, rx)[0, 1]
    print(f"{'feature':20s} {'rho_final':>9s} {'p':>6s} {'rho_late':>9s} {'partial_freq(late)':>19s}")
    for ft in feats:
        x = m[ft].to_numpy(float); ok = np.isfinite(x)
        r1, p1 = spearmanr(m.rank_final[ok], x[ok]); r2, _ = spearmanr(m.rank_late[ok], x[ok])
        pr = partial(rankdata(m.rank_late[ok]), rankdata(x[ok])) if ok.all() else np.nan
        print(f"{ft:20s} {r1:+9.2f} {p1:6.3f} {r2:+9.2f} {pr:+19.2f}")
pd.concat(results, names=["construction"]).to_csv(U / "usage_measures.csv")
print("\nwrote", U / "usage_measures.csv")
