"""Per-item interaction and item-effect sizes, for the cross-model consistency analysis.

The paper's measure (measure.py -> unified_split) reports one interaction size per (model, layer),
summed over items. This script keeps the per-item terms of the same estimator, so we can ask whether
the SAME items carry large interactions in different models.

Grid, standardization and estimator are the paper's, construction by construction:
  pos   item = lowercased surface form, class = NOUN/VERB, all tokens standardized (as measure_pos
        with --item-key form)
  role  item = lowercased surface form, class = nsubj/obj, nouns only, standardized within that
        subset (as measure_role)
Per-item interaction = <gamma_i^A, gamma_i^B> summed over the item's classes, where A and B are
disjoint random halves of each cell's tokens (unbiased for ||gamma_i||^2), averaged over re-splits.
Item effect likewise from alpha_i. This is the cross-split product of _cell_means/_decompose,
vectorized over re-splits.

OUTER SPLITS. Correlating two models' full-sample per-item values would let shared sentences
inflate their agreement: an odd context for one word would push both models the same way. So the
sentences are also split in two (by sentence, identically for every model), each half is measured
on its own, and a cross-model correlation pairs model A's half 1 with model B's half 2. The same
model's half 1 vs half 2 is its split-half reliability. This is repeated over --n-outer random
sentence splits (seeds 964, 965, ...), so correlations can be averaged over splits.

Writes one gzipped CSV per reps file into --out-dir (resumable: existing outputs are skipped).
Rows: split = -1 for the full-sample estimate (half = 0), else split k with half 1 or 2.

  python scripts/llm/item_interaction.py --reps-dir data/crossmodel_reps \
      --conllu data/ud/en_all-ud.conllu --out-dir data/llm_item_interaction
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
for _sub in ("", "llm"):
    sys.path.insert(0, str(REPO_ROOT / "scripts" / _sub))
from separability import build_balanced_grid  # noqa: E402
from extraction import aligned_labels, parse_conllu  # noqa: E402

SEED = 964
ROLE_POS, ROLE_CLASSES = "NOUN", ("nsubj", "obj")
POS_CLASSES = ("NOUN", "VERB")


def sentence_of_token(z, sents, bs, n):
    """Sentence index of every saved token, by replaying the extraction order (seeded permutation,
    then each batch length-sorted, words in order). Checked against upos by the caller."""
    order = np.random.default_rng(int(z["seed"])).permutation(len(sents)).tolist()
    sent_of, upos = [], []
    for s in range(0, len(order), bs):
        for si in sorted(order[s:s + bs], key=lambda i: len(sents[i])):
            sent_of.extend([si] * len(sents[si])); upos.extend(w[2] for w in sents[si])
            if len(sent_of) >= n:
                break
        if len(sent_of) >= n:
            break
    return np.array(sent_of[:n]), np.array(upos[:n])


def per_item(R, items, classes, n_resplit, rng, chunk=25):
    """R[(item, class)] = that cell's standardized rows. Returns per-item interaction and item
    effect, each the cross-split product averaged over n_resplit random half-splits per cell."""
    L, C = len(items), len(classes)
    d = next(iter(R.values())).shape[1]
    s_int = np.zeros(L); s_item = np.zeros(L)
    done = 0
    while done < n_resplit:
        S = min(chunk, n_resplit - done)
        MA = np.empty((S, L, C, d)); MB = np.empty((S, L, C, d))
        for a, it in enumerate(items):
            for b, c in enumerate(classes):
                X = R[(it, c)]; n = len(X); h = max(1, n // 2)
                # same split rule as _cell_means: first h of a random permutation vs the rest
                W = np.zeros((S, n))
                for s in range(S):
                    W[s, rng.permutation(n)[:h]] = 1.0
                MA[:, a, b] = W @ X / h
                MB[:, a, b] = (1.0 - W) @ X / max(1, n - h)
        for M in (MA, MB):                       # in-place two-way decomposition -> gamma
            M -= M.mean((1, 2), keepdims=True)
        aA, aB = MA.mean(2), MB.mean(2)          # item effects (S, L, d)
        MA -= aA[:, :, None] + MA.mean(1, keepdims=True)
        MB -= aB[:, :, None] + MB.mean(1, keepdims=True)
        s_int += np.einsum("slcd,slcd->l", MA, MB)
        s_item += np.einsum("sld,sld->l", aA, aB)
        done += S
    return s_int / n_resplit, s_item / n_resplit


def measure_file(path, args, sents):
    z = np.load(path, allow_pickle=True)
    model, init = str(z["model"]), str(z["init"]) if "init" in z.files else "pretrained"
    lab, bs = aligned_labels(z, args.conllu)
    n = len(lab["upos"])
    sent_of, up_rebuilt = sentence_of_token(z, sents, bs, n)
    assert np.array_equal(up_rebuilt, lab["upos"]), "sentence index does not reproduce"
    form = np.array([f.lower() for f in lab["form"]])
    upos, deprel = lab["upos"], lab["deprel"]
    n_sent = len(sents)
    halves = [np.random.default_rng(SEED + k).integers(0, 2, n_sent)[sent_of] for k in range(args.n_outer)]

    specs = {}
    if "pos" in args.constructions:
        specs["pos"] = (np.ones(n, bool), upos, POS_CLASSES)
    if "role" in args.constructions:
        specs["role"] = ((upos == ROLE_POS) & np.isin(deprel, ROLE_CLASSES), deprel, ROLE_CLASSES)

    layers = [int(x) for x in z["layer_idxs"]]
    L_final = max(layers)
    rows = []
    for li in layers:
        X = z[f"layer_{li}"]                                   # float32, (n, d)
        for cons, (mask, cls_of, classes) in specs.items():
            idx_all = np.where(mask)[0]
            # the paper's standardization: divide by each dimension's SD over the measured tokens
            Xm = X[idx_all]
            sd = Xm.std(0, dtype=np.float64); sd[sd < 1e-8] = 1.0
            items, cl, cells = build_balanced_grid(form[idx_all], cls_of[idx_all],
                                                   args.min_cell, list(classes))
            gidx = {k: idx_all[v] for k, v in cells.items()}   # cell -> rows of X
            R = {k: X[v].astype(np.float64) / sd for k, v in gidx.items()}
            del Xm
            rng = np.random.default_rng(SEED)
            fi, fa = per_item(R, items, cl, args.n_resplit_full, rng)
            base = dict(model=model, init=init, construction=cons, layer=li, rel_depth=li / L_final)
            ncell = {it: [len(gidx[(it, c)]) for c in cl] for it in items}
            for i, it in enumerate(items):
                rows.append(dict(base, item=it, n_c1=ncell[it][0], n_c2=ncell[it][1],
                                 split=-1, half=0, int_size=fi[i], item_size=fa[i]))
            for k, hv in enumerate(halves):
                for h in (0, 1):
                    Rh = {key: R[key][hv[gidx[key]] == h] for key in R}
                    # each half needs >= 2 tokens per cell for its own cross-split
                    ok = [it for it in items if all(len(Rh[(it, c)]) >= 2 for c in cl)]
                    hi, ha = per_item({kk: v for kk, v in Rh.items() if kk[0] in ok}, ok, cl,
                                      args.n_resplit_half, rng)
                    for i, it in enumerate(ok):
                        rows.append(dict(base, item=it, n_c1=len(Rh[(it, cl[0])]),
                                         n_c2=len(Rh[(it, cl[1])]), split=k, half=h + 1,
                                         int_size=hi[i], item_size=ha[i]))
            print(f"  {model.split('/')[-1]} [{init}] L{li:>2} {cons}: {len(items)} items", flush=True)
        del X
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps-dir", required=True)
    ap.add_argument("--conllu", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--constructions", nargs="*", default=["pos", "role"])
    ap.add_argument("--min-cell", type=int, default=10)
    ap.add_argument("--n-outer", type=int, default=20)
    ap.add_argument("--n-resplit-full", type=int, default=200)
    ap.add_argument("--n-resplit-half", type=int, default=50)
    ap.add_argument("--files", nargs="*", default=None, help="substrings to filter reps files")
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    sents = list(parse_conllu(args.conllu))
    for p in sorted(Path(args.reps_dir).glob("*.npz")):
        if args.files and not any(f in p.name for f in args.files):
            continue
        dest = out / (p.stem + ".csv.gz")
        if dest.exists():
            print("skip", p.name, flush=True); continue
        print("==", p.name, flush=True)
        df = measure_file(p, args, sents)
        tmp = dest.with_suffix(".tmp.gz")
        df.to_csv(tmp, index=False, compression="gzip"); tmp.replace(dest)
        print("wrote", dest, len(df), "rows", flush=True)


if __name__ == "__main__":
    main()
