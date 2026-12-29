# representation-separability

**Question.** Is a word's in-context representation in a language model abstract, combination-specific,
or both? We decompose a word-in-class representation `M[item, class]` into a grand mean, an **item
component** (*walk* in any use), a **class component** (verbs in general), and their **interaction**
γ, which measures **combination-specific information** (what is specific to *walk* as a verb), and
ask how the three are organized and where the combination-specific part comes from.

**Findings.**
- **Experiment 1 (artificial languages).** Small MLPs trained on languages with planted item, class
  and interaction effects. A ReLU learner builds a small γ even from purely additive input, but
  networks trained on identical data from different initializations do not agree on which items
  carry it; with a planted interaction they do.
- **Experiment 2 (six pretrained LMs, part of speech and grammatical role).** γ is present in every
  model, grows with depth, and, unlike the nearly orthogonal item and class components, overlaps
  with both. Models trained on different corpora agree on how much of it each word carries, even
  after removing item-effect size; randomly initialized models do not.
- **Experiment 3 (usage).** For part of speech, words whose noun and verb uses differ more in context
  diversity carry more γ, with item-effect size held constant. For grammatical role, no usage
  measure predicts it.

The rendered paper (review build) is in [`paper/`](paper/); its Quarto source is withheld while the
work is under double-blind review.

## Repository structure

Only scripts that produce something in the paper live under `scripts/`.

```
representation-separability/
├── paper/                          # rendered PDF and refs.bib (source withheld during review)
├── scripts/
│   ├── separability.py             # THE measure (numpy): decomposition, sizes, overlaps, 200-re-split CI
│   ├── separability_gpu.py         # torch per-spec backend (LLM + toy re-measure); SEP_DEVICE=cuda
│   ├── separability_batch.py       # torch batched backend (validation): same-shape specs in one batch
│   ├── verify_backends.py          # checks the two GPU backends match numpy, component by component
│   ├── run_all_measurements.sh     # every measurement in one command; resumable, deletes nothing
│   ├── csv_repair.py               # repairs a killed run's CSV and migrates a stale header
│   ├── check_paper_data.py         # columns the paper reads vs the data; and what goes unreported
│   ├── check_paper_renders.R       # runs the paper's R against the data, no LaTeX needed
│   ├── check_between_bias.py       # why the between-grid share is a variance component, not raw
│   ├── run_revision_analyses.sh    # every analysis added in the ARR revision, in order
│   ├── stats/
│   │   ├── usage_brms.Rmd               # usage predictors of per-item interaction (brms)
│   │   ├── usage_brms_frequency.Rmd     # check: is the family frequency difference one curve?
│   │   └── pythia_freq_check.R          # diagnostic: Pythia's negative frequency coefficient
│   ├── toy/
│   │   ├── artificial_language_grid.py  # Experiment 1
│   │   ├── remeasure_from_runs.py       # re-measures the grid from saved states, no retraining
│   │   ├── validate_measure.py          # Appendix C: components planted directly in a representation
│   │   └── seed_agreement.py            # Appendix E: do networks trained from different initializations agree?
│   └── llm/
│       ├── build_ud_corpus.py           # concatenate 6 UD English treebanks -> one CoNLL-U
│       ├── extraction.py                # the extraction library: forward passes, alignment, labels
│       ├── extract_ud.py                # drive extraction over UD for the model set (GPU)
│       ├── extract_vua.py               # the same for VUA20 metaphor (GPU; not used by the paper)
│       ├── measure.py                    # constructions: pos, role, morphology (also metaphor, unused by the paper)
│       ├── measure_output_layer.py      # Appendix I: the same measure after the unembedding
│       ├── decode_from_interaction.py   # Appendix M: probe for class information in the interaction
│       ├── residual_test.py             # Appendix J: is the interaction predictable from context?
│       ├── run_residual_test.sh         # driver for residual_test.py over the model set
│       ├── run_prev_context_control.sh  # the context-only magnitude control (supports the appendix)
│       ├── summarize_prev_context.py    #   its summary table
│       ├── dataset_stats.py             # the counts quoted in the Dataset/Stimuli sections,
│       │                                #   plus the per-item stimulus lists (stimuli_items.csv)
│       ├── test_measurement_pipeline.py # regression test for the chain (seconds, no GPU)
│       ├── item_interaction.py          # per-item interaction sizes, with outer sentence splits
│       ├── analyze_item_interaction.py  # Appendix K: cross-model agreement on per-item interaction
│       ├── pile_counts.py               # Pile frequencies of the items (infini-gram API)
│       ├── usage_sample.py              # BabyLM-corpus counts + parsed occurrence sample
│       ├── usage_measures.py            # context dissimilarity (`opacity`), context-diversity gap (`gap`), other measures
│       └── usage_dataset.py             # item-level dataset for the Experiment 3 regressions
├── data/                           # result CSVs are tracked; reps and corpora are gitignored
├── notes/                          # drawio sources for the appendix figures (exports gitignored)
├── old/                            # CSVs a rerun superseded, timestamped; gitignored, kept on disk
└── archive/                        # earlier versions, gitignored (see archive/README.md)
```

## Which script produced which result

Most of these are produced by `scripts/run_all_measurements.sh`; the context control is a separate
command. The third column is what to run for just one of them.

| paper element | data file | script |
|:--|:--|:--|
| Experiment 1 (Appendices A, D) | `artificial_language_grid.csv` | `toy/artificial_language_grid.py` |
| Experiment 1, agreement between initializations (Appendix E) | `toy_seed_agreement/*.csv.gz`, `toy_seed_agreement_summary.csv` | `toy/seed_agreement.py` |
| Experiment 2, part of speech | `llm_unified_form.csv` | `llm/measure.py pos --item-key form` |
| Experiment 2, grammatical role | `llm_role.csv` | `llm/measure.py role` |
| Experiment 2, agreement across models (Appendix K): per-item interactions | `llm_item_interaction/*.csv.gz` | `llm/item_interaction.py` |
| — agreement, reliability ceilings, controls | `llm_item_interaction/summary_pairs.csv` | `llm/analyze_item_interaction.py` |
| — Pile frequencies (frequency control; Experiment 3) | `llm_item_freq/pile_{pos,role}_items.csv` | `llm/pile_counts.py {pos,role}` |
| Experiment 3, usage measures (Appendix L) | `llm_usage/counts.csv`, `llm_usage/usage_measures.csv` | `llm/usage_sample.py`, `llm/usage_measures.py` |
| — regression dataset | `llm_usage/usage_dataset.csv` | `llm/usage_dataset.py` |
| — Bayesian regressions | `llm_usage/usage_brms_effects.csv`, `llm_usage/usage_brms_item_var.csv` | `stats/usage_brms.Rmd` |
| — quadratic frequency check (Appendix L) | `llm_usage/usage_brms_quadratic.csv` | `stats/usage_brms_frequency.Rmd` |
| — frequency-sign diagnostic (Appendix L) | `llm_usage/freq_spec_check.csv` | `stats/pythia_freq_check.R` |
| Dataset and stimulus counts (Appendix F) | `methods_grid_stats.csv`, `stimuli_items.csv` | `llm/dataset_stats.py` |
| Appendix C: validating the measure | `validate_measure.csv.gz` (uncompressed is gitignored) | `toy/validate_measure.py` |
| Appendix I: deepest layer and output layer | `llm_unified_form.csv`, `llm_role.csv`, `llm_output_layer.csv` | `llm/measure.py`, `llm/measure_output_layer.py` |
| Appendix J: ruling out context | `llm_residual_pos.csv`, `llm_residual_role.csv` | `llm/run_residual_test.sh` (separate from `run_all`) |
| Appendix M: class information in the interaction (probe) | `llm_decode_pos_form.csv`, `llm_decode_interaction.csv` | `llm/decode_from_interaction.py` |

The agreement analyses (Appendices E and K) and Experiment 3 were added in the ARR revision and are
run by `scripts/run_revision_analyses.sh`, not by `run_all_measurements.sh`; see **Revision
analyses** below. `llm_morph.csv` (`llm/measure.py morphology`) is still produced by
`run_all_measurements.sh` but is no longer reported in the paper.

## The measure

`M[item, class] = μ + α(item) + β(class) + γ(item, class)`, a geometric two-way decomposition on
per-dimension-standardized representations (the standardization defends against transformer *rogue
dimensions*). We report the components' **shares** of the between-cell structure and **two
overlaps**: how much of the item marginal lies in the class subspace, and how much of the
interaction lies in the span of the two marginals. Both are read against a chance level of subspace
rank over width, which is measured rather than assumed in the validation appendix.

Because a squared length has a positive noise floor, **each of the three sizes** (item, class and
interaction) is estimated as a **cross product of two independent half-estimates** of the same grid,
whose null is exactly zero. Significance is a **200-draw re-split confidence interval**: the split of
each cell's observations is redrawn 200 times and a size counts as present when that interval
excludes zero, calibrated to a about 5% false-positive rate on planted zeros. The two overlaps are read
against a random-orientation null instead. Both experiments obtain the halves the same way, so the
toy and the language models are measured by the same function with the same arguments. The paper's
first appendix gives the formal statement.

The measure runs identically on CPU (numpy) or GPU (torch): set `SEP_DEVICE=cuda` and every
measurement routes through the torch backends (`separability_gpu.py` per-spec, `separability_batch.py`
batched for the validation grid), which `verify_backends.py` checks against numpy component by
component. The default is CPU.

## Reproducing

Extract the representations once, then run everything else with one command:

```bash
# once: build the corpus and extract. Needs a GPU and downloads the models.
export HF_HOME=$TMPDIR/hf                       # the default cache is often read-only
python scripts/llm/build_ud_corpus.py --out data/ud/en_all-ud.conllu
python scripts/llm/extract_ud.py  --conllu data/ud/en_all-ud.conllu --device cuda
python scripts/llm/extract_vua.py --device cuda

# everything the paper reads, in dependency order
mkdir -p logs
nohup setsid bash scripts/run_all_measurements.sh > logs/all.out 2>&1 &
tail -f logs/all.out
```

That produces the data files the paper reads, runs Experiment 1 on the GPU, and finishes by reporting
how many values landed in each column and whether every construction covers all six models. It is
resumable and deletes nothing: a superseded file is moved to `old/` with a timestamp. (The context
control is run separately; see below.)

It also writes two directories of artefacts, both gitignored:

| | what | size |
|:--|:--|:--|
| `data/toy_runs/` | per toy cell: the hidden states the measure ran on, and the raw null draws | about 8 GB |
| `data/llm_nulls/` | per model and construction: the raw null draws | a few hundred KB |

These exist so that a change to how a number is *summarised* never costs another measurement pass.
Twice it has, and once it cost retraining the whole toy grid, because only one quantile of a null
distribution had been written down. `--no-save-runs` skips the 8 GB if you do not want it.

### Running one piece

**Experiment 1 and the validation appendix** (GPU helps, not required):
```bash
python scripts/toy/artificial_language_grid.py     # ~7.5k cells; resumable
python scripts/toy/validate_measure.py          # ~250k runs; resumable, parallel
```

**Experiment 2 and the probe appendix.** Extraction needs a GPU; measurement runs on CPU by default, or on GPU with
`SEP_DEVICE=cuda`:
```bash
python scripts/llm/measure.py pos --reps-dir data/llm_reps --conllu data/ud/en_all-ud.conllu \
       --item-key form --out data/llm_unified_form.csv
python scripts/llm/measure.py role  --reps-dir data/llm_reps --conllu data/ud/en_all-ud.conllu --out data/llm_role.csv
python scripts/llm/measure.py morphology --reps-dir data/llm_reps --conllu data/ud/en_all-ud.conllu --out data/llm_morph.csv
python scripts/llm/decode_from_interaction.py --reps-dir data/llm_reps --conllu data/ud/en_all-ud.conllu \
       --out data/llm_decode_interaction.csv
```

**The context control (Appendix J)**, measured on the existing word reps (no re-extraction):
```bash
bash scripts/llm/run_residual_test.sh          # writes data/llm_residual_{pos,role}.csv
```
It asks, per layer, how much of the item×class interaction is predicted by an item-independent
carry-over of the left context; the residual is the part the context cannot supply. CPU-only and
resumable per model. `MAP=mlp` repeats it with a nonlinear carry-over as a robustness check.

`python scripts/llm/test_measurement_pipeline.py` checks that whole chain on synthetic data in a few
seconds without a GPU. Worth running before spending hours on an extraction.

### Revision analyses

```bash
bash scripts/run_revision_analyses.sh                        # every stage, in order
STAGES="analyze usage stats" bash scripts/run_revision_analyses.sh   # just some
```

Stages, in dependency order (the script's header has the details):

| stage | what | cost |
|:--|:--|:--|
| `extract` | all-layer reps, 6 models x {pretrained, random}, the paper's settings (300k words, seed 0, batch 32, no truncation) into `data/crossmodel_reps/` (gitignored) | GPU, several hours, ~395 GB |
| `items` | per-item interaction and item-effect sizes, full sample plus 20 random sentence splits (each sentence to half 1 or 2, the same split for every model; seeds 964-983) | CPU, ~5 h |
| `counts` | Pile counts of the analysis items through the infini-gram API | ~10 min |
| `usage` | BabyLM-corpus counts and a spaCy-parsed sample of up to 5,000 lines per item, then the usage measures and the regression dataset | ~1 h |
| `analyze` | cross-model agreement on how much interaction each item carries, with split-half reliability ceilings, bootstrap intervals and partials | ~20 min |
| `stats` | brms models of interaction size on context dissimilarity, context-diversity gap and frequency; fits cached in `data/llm_usage/fits/` | ~20 min uncached |
| `toy` | two languages identical except for a planted interaction (weight 0 or 1); three simulated datasets each, each learned by ReLU and linear networks of width 32 and 128 from 8 initializations (192 networks) | GPU, ~40 min |

Two environment notes. The per-item and toy stages run in a CUDA environment whose numpy needs
torch imported first on Windows (`seed_agreement.py` does this); the scipy-based stages run in a
separate environment because scipy crashes in that one. `pile_counts.py` imports the
rate-limit-aware `query_count` from the sibling `binom-corpus-pls` repository.

## Notes

- **Stimuli:** the words the Experiment 2 grids are built from are listed in
  `data/stimuli_items.csv`, one row per kept item per model, with its two class labels and the
  token count behind each grid cell of it (`pos_noun_verb_form`: 78 noun/verb conversion forms
  like *run*, *hit*, *claims*; `role_nsubj_obj`: 49 UD nouns attested as both subject and
  object). Both are same-token, keyed on the lowercased surface form, min 10 tokens
  per class. Regenerate with `python scripts/llm/dataset_stats.py` on the box holding the reps;
  the paper's Stimuli section and Appendix F summarize the same file.
- **Data policy:** result CSVs under `data/` are versioned, the one exception being the
  validation grid, which is versioned compressed (`validate_measure.csv.gz`; its uncompressed
  working copy is gitignored). Representation directories (`data/*_reps/`) and corpora
  (`data/ud/`) are gitignored, being large and regenerable.
- **Item keying:** every construction in the paper keys the item on the **surface form**, so the
  token is identical at both levels of a distinction. Keying part of speech on the lemma instead
  pools inflected forms and inflates the layer-0 interaction by 50–100×, which is a fact about
  tokenization rather than representation. `measure.py` defaults accordingly.
- **Reps carry their extraction parameters.** Token order depends on `batch_size`, `seed` and
  `max_length`, so those are saved in each `.npz` and used when labels are re-derived. Files written
  before that change are handled by trying the batch sizes this project has used and keeping the one
  that reproduces the saved labels exactly.
- **Figures:** the two diagrams are drawio sources; Quarto cannot read those, so `bash paper/make-figures.sh` exports the PDFs the qmd includes. Re-run it after editing a diagram.
- **Paper:** `paper/separability.qmd`, built with the bundled ACL template in
  `paper/_extensions/acl/`. `bash paper/_extensions/acl/render-both.sh separability.qmd`
  (run from `paper/`) produces all three deliverables from the one source:
  `*_anonymous.pdf` (review mode: no authors, line numbers, the anonymized code URL),
  `*_camera_ready.pdf` (authors and real URLs), and `*_arxiv.zip` (the `.tex`, a
  pre-built `.bbl` since arXiv does not reliably run bibtex, the style files, and only
  the figures and `\input` files the `.tex` actually uses). Plain `quarto render` gives
  the review build alone.
- **Author block:** `paper/authors.tex`, written by hand and pulled in by the template.
  `acl.sty` separates authors with `\And`, which carries a 1in minimum gap, and the
  Quarto extension emits it for every author regardless of width. With five authors the
  names need 441pt and the gaps 288pt against 436pt of text width, so a single row cannot
  hold them and the last two overlap with no error from LaTeX. The file uses `\AND` to
  break the row. Keep it in sync with the `author` list in the YAML, which still supplies
  the metadata; it is excepted from the `paper/*.tex` ignore rule because it is a source.
