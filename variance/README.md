# Variance experiments

Rerun the paper's combinations 4 times and measure the spread between runs.

| Tier | Paper tables | Combos (CIFAR-10 + CelebA) | Configs per replicate |
|------|--------------|----------------------------|-----------------------|
| 1 (first) | Table 4 baselines, Table 9 pairwise | 22 + 25 | 11 (`var_t1_*`) |
| 2 | rest of Tables 10 / 11 | 8 + 10 | 8 (`var_t2_*`) |

Not runnable: `AR_dep` (DDS) alone and `AR_in / AR_dep`, because no DDS deployment tool exists in `configs/tools.yaml`.

## How it works

- `combos.py` holds the combos, the technique-to-tool map and the paper values. For each (dataset, in-training group, replicate) it writes `configs/pipeline/variance/var_t<tier>_<ds>_<group>_r<k>.yaml` (the backend discovers that folder too, see `DISCOVERED_SUBDIRS` in `src/backend/config_discovery.py`). Each file is the paper's `fin-run/*poisoned*` config with the same pipeline block, plus `combinations: include:` (one exact rule per combo) and `replicate: k`. Because the pipeline block is unchanged, `comb_NNN` ids match the original paper runs. CelebA Uchida has no fin-run config, so it is derived from the trades one.
- `replicate: k` (new in `PipelineConfig`) is added to every tool task's config. That gives each replicate its own task identities and cache keys: replicates recompute everything, while a restart of the same replicate still uses its cache. Outputs are uploaded as usual. Do **not** use `use_cache=false`: those runs never upload outputs (POST_DEADLINE_ISSUES #18).
- Within a replicate, configs that share a prefix (e.g. `pre_watermarkbn` → `in_noop`) share one computation through the cache, just as they did in the paper runs.

## Run

```bash
python variance/combos.py list
python variance/combos.py write --tier 1,2 --reps 1-4 --check   # --check needs pydantic
# deploy this branch to the backend host and restart the backend (it must know `replicate`)
python lsm.py run-batch var_t1_ --dry-run     # from landseer-fin/, then without --dry-run
python lsm.py run-batch var_t2_               # later
```

## Analyse (on the backend host, read-only DB)

```bash
python3 -I variance/analyze.py --db $LANDSEER_DB_PATH --orig <paper run ids...>
```

This writes `variance/out/summary.csv` (n, mean, std, min/max, range and CV per combo × metric, plus the paper-run value and the paper value), `reldiff.csv` (Table 9 Rel Diff for each replicate, with the number of replicates whose sign agrees with the paper; |rel| ≤ 0.02 counts as no change) and `long.csv`.

It warns when trained combos have identical clean accuracy across replicates. That means the backend ignored `replicate` (pydantic drops unknown fields), so every replicate replayed the same cached run.

Paper-metric mapping is in `combos.METRICS`. `m_OR` → `sanitization.xgbod_train_roc_auc` is a guess; check it against the paper run before trusting that column.
