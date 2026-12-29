"""Item-level dataset for the usage regressions (scripts/stats/usage_brms.Rmd).

One row per construction x model x layer (embedding = 0, middle = round(L/2), final = L) x item:
  int_size     full-sample per-item interaction (item_interaction.py, trained models)
  opacity      context dissimilarity: 1 - cos of the two uses' PPMI context vectors
               (usage_measures.py, no filtering)
  gap          context-diversity gap: |# distinct context lemmas, use 1 - use 2| at 200
               occurrences per use
  log_freq     log count of the form (all uses) in that model's training corpus: BabyLM corpus
               token count (usage_sample.py) or Pile count (infini-gram, lower + capitalized).
               No per-use split: the Pile isn't tagged, so a noun/verb split for Pythia would have
               to borrow BabyLM's shares, and those needn't hold for the Pile.
Uses: pos = NOUN / VERB; role = NOUN nsubj / dobj.

  python scripts/llm/usage_dataset.py   (base conda) -> data/llm_usage/usage_dataset.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/llm"))
from analyze_item_interaction import load  # noqa: E402

U = REPO / "data/llm_usage"

bab_tok = pd.read_csv(U / "counts.csv").set_index("item").tokens
pile_tok = {c: pd.read_csv(REPO / f"data/llm_item_freq/pile_{c}_items.csv").set_index("item").count_total
            for c in ("pos", "role")}
meas = pd.read_csv(U / "usage_measures.csv").set_index(["construction", "item"])

df = load()
df = df[(df.split < 0) & (df.init == "pretrained")].copy()
L = df.groupby("model").layer.transform("max")
df["layer_type"] = np.select([df.layer == 0, df.layer == (L / 2).round(), df.layer == L],
                             ["embedding", "middle", "final"], "")
df = df[df.layer_type != ""]

rows = []
for cons in ("pos", "role"):
    m = meas.loc[cons]
    d = df[(df.construction == cons) & df.item.isin(m.index)].copy()
    d["opacity"] = d.item.map(m.opacity_cos)
    d["gap"] = d.item.map(m.ctxtypes_absdiff)
    tok = np.where(d.family == "babylm", d.item.map(bab_tok), d.item.map(pile_tok[cons]))
    d["log_freq"] = np.log(tok.astype(float))
    rows.append(d)
out = pd.concat(rows)
cols = ["construction", "model", "family", "layer_type", "layer", "rel_depth", "item", "n_c1", "n_c2",
        "int_size", "item_size", "opacity", "gap", "log_freq"]
out[cols].to_csv(U / "usage_dataset.csv", index=False)
print(out.groupby(["construction", "model", "layer_type"]).agg(
    n=("item", "size"), n_freq=("log_freq", lambda x: x.notna().sum())).to_string())
