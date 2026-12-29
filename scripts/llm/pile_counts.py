"""Pile (Pythia's training data) counts for the per-item analysis items, via the infini-gram API
(index v4_piletrain_llama), using the rate-limit-aware query_count from the binom-corpus-pls repo
unchanged. One worker, 2 s between requests. Counts the lowercase and the capitalized form; the
total is their sum (-1 if either query failed). Resumable: items already in the output are skipped.

Items are read from item_interaction.py's output (78 POS items = the stimuli_items.csv list;
49 role items).

  python scripts/llm/pile_counts.py pos    -> data/llm_item_freq/pile_pos_items.csv
  python scripts/llm/pile_counts.py role   -> data/llm_item_freq/pile_role_items.csv
"""
import csv
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
QUERY_DIR = REPO.parent / "binom-corpus-pls" / "Scripts" / "corpus"
sys.path.insert(0, str(QUERY_DIR))
from query_infinigram import query_count  # noqa: E402

INDEX = "v4_piletrain_llama"
cons = sys.argv[1]
assert cons in ("pos", "role"), "construction must be pos or role"
OUT = REPO / "data" / "llm_item_freq" / f"pile_{cons}_items.csv"
it = pd.read_csv(REPO / "data/llm_item_interaction/EleutherAI__pythia-160m__pretrained.csv.gz",
                 usecols=["construction", "layer", "split", "item"])
items = sorted(set(it[(it.construction == cons) & (it.layer == 0) & (it.split < 0)].item))
done = set(pd.read_csv(OUT).item) if OUT.exists() else set()
new = not OUT.exists()
with open(OUT, "a", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    if new:
        w.writerow(["item", "count_lower", "count_cap", "count_total"])
    for item in items:
        if item in done:
            continue
        lo = query_count(item, INDEX, 2.0)
        cap = query_count(item.capitalize(), INDEX, 2.0)
        tot = lo + cap if lo >= 0 and cap >= 0 else -1
        w.writerow([item, lo, cap, tot]); fh.flush()
        print(item, lo, cap, flush=True)
print("done", len(items))
