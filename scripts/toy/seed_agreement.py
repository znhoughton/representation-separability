"""Do networks trained on the SAME artificial language from different initializations agree on
which items carry an interaction, when none was planted?

The LLM cross-model analysis (scripts/llm/analyze_item_interaction.py) finds that trained models
agree on which words carry a large interaction, beyond what each model's item-effect sizes
explain. This is the toy counterpart for the "it's just the architecture" reading: a ReLU network
produces some interaction even when the language has none (w_int = 0), so do independently
initialized networks produce it on the same items, and is that agreement explained by item-effect
size (a nonlinearity applied to shared item structure)?

Design. The language (codes, readouts, contexts, target distributions) is drawn from a DATA seed
and held fixed; only the network's initialization seed varies. In the Experiment 1 grid one seed
set both. Crossed: 3 languages x {no planted interaction (1,1,0), planted (1,1,1)} x
{relu, identity} x d in {32, 128} x 8 network seeds; w_ctx = 2, r_int = 16, everything else
Experiment 1's CONFIG. Identity is the negative control (no interaction possible); the planted
condition is the positive control (agreement is expected, because the interaction is in the data).

Measurement is the LLM per-item estimator (item_interaction.per_item) on the paper's
standardization, including the outer split: observations are split in two (identically for every
network trained on that language), and agreement pairs network A's half 1 with network B's half 2.

  python scripts/toy/seed_agreement.py --device cuda            # train + measure (PRenv; resumable)
      -> data/toy_seed_agreement/*.csv.gz, one per network
  python scripts/toy/seed_agreement.py --analyze                # summary (base conda)
"""
import argparse
import os
import sys
from itertools import combinations
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
if "--analyze" not in sys.argv:
    # In the CUDA env (PRenv) numpy's first BLAS call dies with a missing-DLL error (0xc06d007e)
    # unless torch has loaded its runtime libraries first.
    import torch  # noqa: F401
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
for _sub in ("", "llm", "toy"):
    sys.path.insert(0, str(REPO_ROOT / "scripts" / _sub))

OUT = REPO_ROOT / "data" / "toy_seed_agreement"          # one gzipped CSV per trained network
SUMMARY = REPO_ROOT / "data" / "toy_seed_agreement_summary.csv"
DATA_SEEDS = [964, 965, 966]
CONDITIONS = {"no_planted": (1, 1, 0), "planted": (1, 1, 1)}
ACTS = ["relu", "identity"]
DS = [32, 128]
NET_SEEDS = list(range(8))
W_CTX, R_INT = 2.0, 16
N_OUTER, N_RESPLIT_FULL, N_RESPLIT_HALF = 10, 200, 50


def measure(H, form_of, class_of, n_form, n_class, halves, rng):
    from item_interaction import per_item
    sd = H.std(0, dtype=np.float64); sd[sd < 1e-8] = 1.0
    X = H.astype(np.float64) / sd
    items, classes = list(range(n_form)), list(range(n_class))
    idx = {(i, c): np.where((form_of == i) & (class_of == c))[0] for i in items for c in classes}
    R = {k: X[v] for k, v in idx.items()}
    rows = []
    fi, fa = per_item(R, items, classes, N_RESPLIT_FULL, rng)
    rows += [dict(item=i, split=-1, half=0, int_size=fi[i], item_size=fa[i]) for i in items]
    for k, hv in enumerate(halves):
        for h in (0, 1):
            Rh = {key: R[key][hv[idx[key]] == h] for key in R}
            ok = [i for i in items if all(len(Rh[(i, c)]) >= 2 for c in classes)]
            hi, ha = per_item({kk: v for kk, v in Rh.items() if kk[0] in ok}, ok, classes,
                              N_RESPLIT_HALF, rng)
            rows += [dict(item=i, split=k, half=h + 1, int_size=hi[j], item_size=ha[j])
                     for j, i in enumerate(ok)]
    return rows


def run(args):
    from artificial_language_grid import CONFIG, build_abc, train_and_extract
    cfg = dict(CONFIG, device=args.device)
    OUT.mkdir(parents=True, exist_ok=True)
    total = len(DATA_SEEDS) * len(CONDITIONS) * len(ACTS) * len(DS) * len(NET_SEEDS)
    n = 0
    for ds in DATA_SEEDS:
        for cond, w in CONDITIONS.items():
            P, form_of, class_of, ctx_of, ach, _ = build_abc(
                np.random.default_rng(ds), cfg["n_form"], cfg["n_class"], cfg["n_obs"],
                cfg["ctx_pool"], cfg["vocab"], cfg["r_item"], cfg["r_class"], R_INT, cfg["r_ctx"],
                w[0], w[1], w[2], W_CTX, cfg["scale"])
            halves = [np.random.default_rng(964 + k).integers(0, 2, len(form_of))
                      for k in range(N_OUTER)]
            for act in ACTS:
                for d in DS:
                    for s in NET_SEEDS:
                        n += 1
                        dest = OUT / f"lang{ds}__{cond}__{act}__d{d}__s{s}.csv.gz"
                        if dest.exists():          # resumable
                            continue
                        H, iters, loss, gap, plateaued = train_and_extract(
                            P, form_of, class_of, ctx_of, cfg["ctx_pool"], d, act, s, cfg)
                        rows = measure(H, form_of, class_of, cfg["n_form"], cfg["n_class"],
                                       halves, np.random.default_rng(964))
                        df = pd.DataFrame(rows).assign(
                            data_seed=ds, condition=cond, activation=act, d=d, net_seed=s,
                            ach_int=round(ach[2], 4), iters=iters, converged=plateaued)
                        tmp = dest.with_suffix(".tmp")
                        df.to_csv(tmp, index=False, compression="gzip"); tmp.replace(dest)
                        print(f"[{n}/{total}] lang {ds} {cond} {act} d{d} seed {s}: "
                              f"{iters} iters, interaction sum {df[df.split < 0].int_size.sum():.2f}",
                              flush=True)


def analyze():
    from scipy.stats import rankdata
    df = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("*.csv.gz"))], ignore_index=True)

    def corr(a, b):
        a = a - a.mean(); b = b - b.mean()
        return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))

    def resid(y, z):
        D = np.column_stack([np.ones(len(y)), z])
        return y - D @ np.linalg.lstsq(D, y, rcond=None)[0]

    out = []
    for (ds, cond, act, d), g in df[df.split >= 0].groupby(["data_seed", "condition", "activation", "d"]):
        seeds = sorted(g.net_seed.unique())
        piv = {(s, h, col): g[(g.net_seed == s) & (g.half == h)].pivot(
                   index="item", columns="split", values=col)
               for s in seeds for h in (1, 2) for col in ("int_size", "item_size")}
        items = sorted(set.intersection(*[set(p.dropna().index) for p in piv.values()]))
        K = int(g.split.max()) + 1
        full = df[(df.split < 0) & (df.data_seed == ds) & (df.condition == cond) &
                  (df.activation == act) & (df.d == d)]
        for partial in ("none", "item"):
            rab, rel = [], []
            for k in range(K):
                def side(s, h):
                    y = rankdata(piv[(s, h, "int_size")].loc[items, k].to_numpy())
                    if partial == "item":
                        y = resid(y, rankdata(piv[(s, h, "item_size")].loc[items, k].to_numpy()))
                    return y
                v = {(s, h): side(s, h) for s in seeds for h in (1, 2)}
                rel += [corr(v[(s, 1)], v[(s, 2)]) for s in seeds]
                rab += [0.5 * (corr(v[(a, 1)], v[(b, 2)]) + corr(v[(a, 2)], v[(b, 1)]))
                        for a, b in combinations(seeds, 2)]
            out.append(dict(data_seed=ds, condition=cond, activation=act, d=d, partial=partial,
                            n_items=len(items), r_between_seeds=np.mean(rab),
                            reliability=np.mean(rel),
                            r_dis=np.mean(rab) / np.mean(rel) if np.mean(rel) > 0 else np.nan,
                            mean_int_size=full.int_size.mean(),
                            mean_item_size=full.item_size.mean()))
    s = pd.DataFrame(out)
    s.to_csv(SUMMARY, index=False)
    pd.set_option("display.width", 200)
    print(s.groupby(["condition", "activation", "d", "partial"])[
        ["r_between_seeds", "reliability", "r_dis", "mean_int_size", "mean_item_size"]].mean().round(3))
    print("\nwrote", SUMMARY)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    analyze() if a.analyze else run(a)
