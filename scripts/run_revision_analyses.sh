#!/usr/bin/env bash
# Every analysis added in the ARR revision, in dependency order:
#   the cross-model agreement of per-item interactions (Appendix K), the Experiment 3 usage
#   regressions (Appendix L), and the toy agreement between initializations (Appendix E). See the README table for which output feeds which paper element.
#
#   bash scripts/run_revision_analyses.sh                    # all stages
#   STAGES="analyze usage stats" bash scripts/run_revision_analyses.sh
#
# Stages (each resumable or cheap to rerun; nothing here deletes results):
#   extract   all-layer reps for 6 models x {pretrained, random} -> data/crossmodel_reps (~395 GB,
#             gitignored; GPU, several hours). Same settings as the paper's extraction: 300k words,
#             seed 0, batch 32 (pinned: auto-sizing would differ across models), no truncation.
#   items     per-item interaction / item-effect sizes, full sample + 20 outer sentence splits
#             -> data/llm_item_interaction/*.csv.gz (CPU, ~5 h; three jobs in parallel)
#   counts    Pile counts for the POS and role items via the infini-gram API (free; ~10 min)
#   usage     BabyLM-corpus counts + spaCy-parsed occurrence sample (~1 h), then the usage
#             measures and the regression dataset -> data/llm_usage/
#   analyze   cross-model / within-model / trained-vs-random correlations with reliability
#             ceilings and partials -> data/llm_item_interaction/summary_pairs.csv (~20 min)
#   stats     brms usage models (scripts/stats/usage_brms.Rmd -> .html, effects CSV; fits cached
#             in data/llm_usage/fits), the quadratic frequency check
#             (usage_brms_frequency.Rmd) and the Pythia frequency-sign diagnostic
#   toy       toy seed-agreement check: train + measure (GPU, ~40 min), then summarize
#
# Interpreters (set these to your own paths): PY_GPU needs CUDA torch + spaCy; PY needs scipy (on
# Windows, a CUDA env's scipy can crash, so this is a separate env); RSCRIPT needs brms + cmdstanr.
set -uo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$REPO_ROOT"
PY_GPU="${PY_GPU:-python}"
PY="${PY:-python}"
RSCRIPT="${RSCRIPT:-Rscript}"
CONLLU="${CONLLU:-data/ud/en_all-ud.conllu}"
REPS="${REPS:-data/crossmodel_reps}"
STAGES="${STAGES:-extract items counts usage analyze stats toy}"
THREADS="${THREADS:-4}"
has() { [[ " $STAGES " == *" $1 "* ]]; }

if has extract; then
  mkdir -p "$REPS/_scratch"
  for m in pythia-160m opt-babylm-125m pythia-410m opt-babylm-350m pythia-1.4b opt-babylm-1.3B; do
    echo "=== extract $m $(date +%H:%M:%S)"
    "$PY_GPU" scripts/llm/extract_ud.py --conllu "$CONLLU" --max-tokens 300000 \
        --batch-size 32 --max-length 0 --models "$m" --reps-dir "$REPS" --scratch-dir "$REPS/_scratch"
    rm -rf "$REPS"/_scratch/repscratch_*   # extraction's memmap scratch is not removed on Windows
  done
fi

if has items; then
  echo "=== per-item measurement $(date +%H:%M:%S)"
  export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS"
  # Three disjoint file sets, so no two jobs ever write the same output.
  for files in "160m 125m 410m 350m" "pythia-1.4b" "1.3B"; do
    "$PY_GPU" scripts/llm/item_interaction.py --reps-dir "$REPS" --conllu "$CONLLU" \
        --out-dir data/llm_item_interaction --files $files &
  done
  wait
fi

if has counts; then
  "$PY" scripts/llm/pile_counts.py pos
  "$PY" scripts/llm/pile_counts.py role
fi

if has usage; then
  [ -f data/llm_usage/occurrences.pkl ] || "$PY_GPU" scripts/llm/usage_sample.py
  "$PY" scripts/llm/usage_measures.py
  "$PY" scripts/llm/usage_dataset.py
fi

if has analyze; then
  "$PY" scripts/llm/analyze_item_interaction.py
fi

if has stats; then
  "$RSCRIPT" -e 'rmarkdown::render("scripts/stats/usage_brms.Rmd")'
  "$RSCRIPT" -e 'rmarkdown::render("scripts/stats/usage_brms_frequency.Rmd")'
  "$RSCRIPT" scripts/stats/pythia_freq_check.R
fi

if has toy; then
  "$PY_GPU" scripts/toy/seed_agreement.py --device cuda
  "$PY" scripts/toy/seed_agreement.py --analyze
fi
echo "=== done $(date +%H:%M:%S)"
