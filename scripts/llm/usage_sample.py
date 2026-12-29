"""Usage step 1: BabyLM-corpus counts and a parsed occurrence sample for the per-item analysis
items (part-of-speech + role items, from item_interaction.py's output).

Pass 1 (full BabyLM training corpus): per form, token count, line count, # of 1000-line
  pseudo-documents and 100-line chunks containing it, per-domain counts; reservoir sample of up
  to K lines (seed 964).
Pass 2: spaCy (en_core_web_sm, parser on) over the sampled lines; one record per occurrence of a
  target form: pos, dep, head lemma/pos, offset to head, and the lemmas of +-5 surrounding tokens
  (alphabetic only).
Next: usage_measures.py.

  python scripts/llm/usage_sample.py [out_dir]   (PRenv: needs spaCy; default data/llm_usage)
  -> counts.csv, occurrences.pkl  (~1 h, almost all of it parsing)
"""
import pickle
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import spacy

REPO = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "data/llm_usage"
OUT.mkdir(parents=True, exist_ok=True)
K = 5000
WIN = 5

it = pd.read_csv(REPO / "data/llm_item_interaction/EleutherAI__pythia-160m__pretrained.csv.gz",
                 usecols=["construction", "layer", "split", "item"])
it = it[(it.split < 0) & (it.layer == 0)]
pos_items = set(it[it.construction == "pos"].item); role_items = set(it[it.construction == "role"].item)
items = pos_items | role_items
print(len(pos_items), "pos items,", len(role_items), "role items,", len(items), "total", flush=True)

word = re.compile(r"[a-z]+")
rng = np.random.default_rng(964)
tok = Counter(); lines = Counter(); doc1000 = defaultdict(set); doc100 = defaultdict(set)
dom = defaultdict(Counter); seen = Counter(); sample = defaultdict(list)
files = sorted((REPO / "model_cache/babylm-150m-v3/data").glob("train-*.parquet"))
n = 0; dom_lines = Counter()
for f in files:
    for batch in pq.ParquetFile(f).iter_batches(columns=["text", "domain"], batch_size=200_000):
        texts, doms = batch.column(0).to_pylist(), batch.column(1).to_pylist()
        for line, dm in zip(texts, doms):
            dom_lines[dm] += 1
            hits = [w for w in word.findall(line.lower()) if w in items]
            for w in hits:
                tok[w] += 1
            for w in set(hits):
                lines[w] += 1; doc1000[w].add(n // 1000); doc100[w].add(n // 100); dom[w][dm] += 1
                seen[w] += 1
                if len(sample[w]) < K:
                    sample[w].append((n, dm, line))
                else:
                    j = rng.integers(seen[w])
                    if j < K:
                        sample[w][j] = (n, dm, line)
            n += 1
    print(f"{f.name}: {n:,} lines", flush=True)
doms = sorted(dom_lines)
rows = []
for w in sorted(items):
    r = dict(item=w, tokens=tok[w], lines=lines[w], cd1000=len(doc1000[w]), cd100=len(doc100[w]),
             n_domains=sum(dom[w][x] > 0 for x in doms))
    p = np.array([dom[w][x] / dom_lines[x] for x in doms]); p = p / p.sum()
    r["domain_entropy"] = float(-(p[p > 0] * np.log(p[p > 0])).sum())  # rate-normalized
    for x in doms:
        r["dom_" + x] = dom[w][x]
    rows.append(r)
pd.DataFrame(rows).to_csv(OUT / "counts.csv", index=False)
print("domains:", dict(dom_lines), "total lines", n, flush=True)

nlp = spacy.load("en_core_web_sm", disable=["ner"])
occ = []
for w in sorted(items):
    S = sample[w]
    for (lid, dm, _), doc in zip(S, nlp.pipe((s[2] for s in S), batch_size=512)):
        toks = list(doc)
        for t in toks:
            if t.lower_ != w:
                continue
            lo, hi = max(0, t.i - WIN), min(len(toks), t.i + WIN + 1)
            ctx = [x.lemma_.lower() for x in toks[lo:hi] if x.i != t.i and x.is_alpha]
            occ.append((w, lid, dm, t.pos_, t.dep_, t.head.lemma_.lower(), t.head.pos_, t.i - t.head.i, ctx))
    print(w, len(S), "lines", flush=True)
with open(OUT / "occurrences.pkl", "wb") as fh:
    pickle.dump(occ, fh)
print("wrote", len(occ), "occurrences", flush=True)
