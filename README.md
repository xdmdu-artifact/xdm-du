# XDM-DU artifact

This repository contains the implementation paths used for the paper's reproducible results: VFL base training, four backdoor attacks, XDM-DU, the NTL post-hoc baseline, VFLIP, and table builders. Campaign schedulers, host setup, ledgers, and unrelated standalone modules are not included. The command line exposes only the paper methods; shared training and evaluation modules retain dormant compatibility branches. FILTER, CONFIRM, and GBD baseline materials are documented under baselines/; the FILTER authors source is not included or modified.


## Script guide

- `code/main.py` starts VFL training; `code/train_new.py` contains the training and shared-base execution paths. `code/train_new_v2.py` is a compatibility loader for the locked pipeline.
- `code/data.py` loads the four datasets; `code/train_model_structure.py` defines the VFL models. `code/Attack.py`, `code/generate_vec.py`, and `code/search_vec.py` implement the four attacks and the TIFS vector helpers.
- `code/Defense.py`, `code/defense_model_structure.py`, `code/reference_cleaning.py`, `code/reference_purity.py`, `code/reference_threshold_rules.py`, and `code/dualgate_utils.py` implement detection, reference cleaning, calibration, repair, and VFLIP. `code/ntl_lmae_defense.py` implements NTL. `code/eval.py` computes clean and poisoned metrics; `code/manifest_config.py` restores settings from a base manifest.
- `tools/run_xdm_du.py` runs post-hoc XDM-DU and optional per-query dumps; `tools/fit_xdm_du.py` configures XDM-DU from a base manifest; `tools/fit_shared_base_v2.py` runs the shared-base fit. `tools/run_ntl.py` and `tools/run_vflip.py` launch their post-hoc methods.
- `experiments/ablation/` runs Table 4 detector ablations, leave-one-out attribution, and post-hoc equal-FPR diagnostics (`run.py`, `hooks.py`, `summarize.py`). `experiments/adaptive/` runs Table 5 and Table 9 adaptive reference-cleaning arms for Layer 1 baselines/A1-A4 (including sparse decoys `a3_rho0p0005` through `a3_rho0p005`) and Layer 2 full-training retraining (`run.py`, `manipulations.py`, `summarize.py`).
- `experiments/hardening/` runs Table 10 in-training random-epoch reference collection under decoy schedules `none`, `all`, `window`, and `two`, at 1% and sparse (`--decoy-rho 0.0005` / `0.001`) decoy rates (`run.py`, `hooks.py`, `summarize.py`).
- `experiments/scaling/` runs Table 11 inference-time trigger scaling across `lambda` in `{0.1, ..., 1.0}` on fitted XDM-DU checkpoints (`run.py`).
- `baselines/gbd/` runs our port of GBD (`gbd.py`, `run_cell.py`, `summarize.py`) on the 35 two-party Table 3 cells.
- `tools/rebuild_tables.py` rebuilds the paper summary tables; `tools/rebuild_reference_table.py` rebuilds the per-seed reference-cleaning CSV; `tools/anon_scan.py` checks anonymization. The two scripts under `tests/equivalence/` compare pipeline outputs and short training runs.

## Environment

Create the pinned environment with:

```sh
conda env create -f environment.yml
conda activate xdm-du-artifact
```

The environment pins Python 3.10.19, PyTorch 2.4.0 with CUDA 12.4, torchvision 0.19.0, and the imported scientific packages. Full image experiments need a CUDA GPU with about 24 GB memory. Epochs/batch size: BM 40/128, CIFAR-10 and CINIC-10 50/500, Imagenette 50/64. On the study GPU runs, post-hoc XDM-DU fitting had a 5.4 minute median and a 66 minute 90th percentile per run; dataset and party count affect the duration. A complete 280-run study can take multiple days on one GPU. CPU is suitable for the short training check only.

## Dataset placement

Set `DATA_ROOT` to a writable folder. Pass it with `--data-root`; the loader uses this location for all datasets.

- CIFAR-10: `torchvision` downloads the dataset into `DATA_ROOT` on first use.
- CINIC-10: place the extracted dataset at `DATA_ROOT/cinic-10/{train,test}/<class>/`. The loader can also download and extract the archive when the directory is absent.
- Imagenette: place the 160-pixel variant at `DATA_ROOT/imagenette2-160/{train,val}/<class>/`. The loader downloads this variant when needed.
- Bank Marketing: place the comma-separated source file at `DATA_ROOT/bank-market/bank-market.csv`. It must include the `deposit` target and the 16 source features. Categorical expansion and the paper's party allocation are performed by the loader.

CIFAR-10, CINIC-10, and Imagenette use the standard ten-class folder or torchvision layout. Do not reorder samples or class folders after preparing the data.

## Train a base model

The CIFAR-10 example uses 50 epochs, batch size 500, learning rate 1e-3, poison ratio 0.03, embedding dimension 50, top architecture `ubd_bn`, and Bank Marketing allocation `active_gets_dur`:

```sh
export DATA_ROOT=dataset-root
python code/main.py \
  --data-root "$DATA_ROOT" --D CIFAR10 --P 8 --epochs 50 --batch_size 500 --seed 0 \
  --lr_main 0.001 --DM NONE --AM VILLIAN --AN 1 --AL C --label 0 \
  --poison_ratio 0.03 --bottomModel_output_dim 50 --top_model_arch ubd_bn \
  --bm_alloc active_gets_dur --protocol shared_base \
  --output_root outputs/base --checkpoint_root checkpoints/base
```

Set `--D`, `--P`, `--seed`, and `--AM` for each matrix cell. Supported attack names are `VILLIAN`, `TIFS`, `BadVFL`, and `TECB`. The run manifest records the checkpoint path; pass that manifest and checkpoint to the post-hoc scripts.

## Run XDM-DU, NTL, and VFLIP

XDM-DU uses the base run manifest and checkpoint. The following command uses the paper's purity-gated cleaning and calibration settings and saves per-query outputs:

```sh
python tools/run_xdm_du.py \
  --source-manifest outputs/base/RUN/run_manifest.json \
  --base-checkpoint checkpoints/base/<checkpoint>.pt \
  --output-dir outputs/xdm-du/RUN \
  --checkpoint-root checkpoints/xdm-du \
  --badvfl-eval-cache-root outputs/cache/badvfl \
  --result-json outputs/xdm-du/RUN/fit_result.json \
  --run-timestamp local --device cuda \
  --shap-reference-source received \
  --reference-cleaning purity_gated_top_d \
  --reference-calibration purity_excluded \
  --data-root "$DATA_ROOT" \
  --per-query-dump outputs/xdm-du/RUN/queries/per_query.npz
```

Train the NTL post-hoc baseline from the same base model:

```sh
python tools/run_ntl.py \
  --data-root "$DATA_ROOT" --D CIFAR10 --P 8 --epochs 50 --batch_size 500 --seed 0 \
  --lr_main 0.001 --AM VILLIAN --AN 1 --AL C --label 0 \
  --poison_ratio 0.03 --bottomModel_output_dim 50 --top_model_arch ubd_bn \
  --bm_alloc active_gets_dur --base_run_dir outputs/base/RUN \
  --base_checkpoint_path checkpoints/base/<checkpoint>.pt --shared_base_strict \
  --output_root outputs/ntl/RUN --checkpoint_root checkpoints/ntl
```

Run VFLIP from the same base model:

```sh
python tools/run_vflip.py \
  --data-root "$DATA_ROOT" --D CIFAR10 --P 8 --epochs 50 --batch_size 500 --seed 0 \
  --lr_main 0.001 --AM VILLIAN --AN 1 --AL C --label 0 \
  --poison_ratio 0.03 --bottomModel_output_dim 50 --top_model_arch ubd_bn \
  --bm_alloc active_gets_dur --base_run_dir outputs/base/RUN \
  --base_checkpoint_path checkpoints/base/<checkpoint>.pt --shared_base_strict \
  --output_root outputs/vflip/RUN --checkpoint_root checkpoints/vflip
```

The NTL and VFLIP wrappers use the shared-base path and retain all attack and data settings from the base manifest. Use a separate output directory for every dataset, attack, party count, and seed.

## Rebuild paper tables

To build per-run, aggregate, reference-cleaning, NTL comparison, and VFLIP CSVs from saved outputs:

```sh
python tools/rebuild_tables.py \
  --base-root outputs/base --xdm-du-root outputs/xdm-du \
  --ntl-root outputs/ntl --vflip-root outputs/vflip \
  --out-dir outputs/tables
```

This writes per-run and comparison exports. The output filenames preserve the script's earlier naming and do not define paper table numbers; the mapping is listed in Scope. To rebuild the per-seed reference-cleaning table from the three saved evaluation roots:

```sh
python tools/rebuild_reference_table.py \
  --paper-setting-root outputs/reference/paper-setting \
  --honest-received-root outputs/reference/honest-received \
  --received-cleaning-root outputs/reference/received-cleaning \
  --out-csv outputs/tables/paper_received_ashman_new_per_seed.csv
```

The run matrix in `configs/runs.csv` contains 280 cells: the 14 dataset/attack combinations in the paper, party counts 2, 4, 8, and 16, and seeds 0 through 4. Dataset/attack combinations are CIFAR-10 and CINIC-10 with all four attacks; Bank Marketing with VILLAIN, TIFS, and BadVFL; and Imagenette with VILLAIN, TIFS, and TECB.

## Scope

| Paper table | Script(s) and required inputs | Inclusion |
| --- | --- | --- |
| Table 1 | `tools/rebuild_reference_table.py`; saved `fit_result.json` files for the pre-attack-reference and received-reference settings, at P=8 for four settings and five seeds. The output also includes the received-reference cleaning arm as an audit comparison. | Generator included. The two no-cleaning reference arms supply the paper comparison. |
| Table 2 | `tools/rebuild_tables.py`; base, XDM-DU, and NTL outputs for the 280 attacked runs. Its per-run export contains ASR, ACC, and FPR inputs by dataset, attack, party count, and seed; aggregate over P and seeds by dataset and attack for the paper rows. | Per-run metric generator included; final paper-specific aggregation and formatter are not included. |
| Table 3 | `baselines/confirm/summarize.py`, `baselines/gbd/run_cell.py` + `baselines/gbd/summarize.py`, and the FILTER fixed-query/native evaluators; the 35 P=2 cells, their fixed-query inputs, and saved summaries. | Included; see Table 3 baselines below. |
| Table 4 | `experiments/ablation/run.py` and `experiments/ablation/summarize.py`; base DM=NONE manifest, base checkpoint, and dataset root. Covers CIFAR-10, P=8, He et al. (TIFS) and BadVFL, seeds 0-4 across `full`, `margin_only`, `probability_only`, `passive_only`, `active_only`, `no_multiplicity_calibrated`, `no_multiplicity_full_threshold`, `no_multiplicity_alpha05`, `loo`, and `equal_fpr`. | Included; see Table 4 below. |
| Table 5 & Table 9 (appendix) | `experiments/adaptive/run.py` and `experiments/adaptive/summarize.py`; base DM=NONE manifest, dataset root, and base checkpoint (Layer 1). Covers BM and CIFAR-10, P=8 across baselines (`B0_uncleaned`, `B1_standard`, `B2_oracle_clean`), Layer 1 adaptive families (`A1`-`A4`, including sparse decoys `a3_rho0p0005` to `a3_rho0p005`), and Layer 2 full-training retraining (`retrain_*`). | Included; see Table 5 and Table 9 below. |
| Table 6 (appendix) | `tools/tables/success_conditioned_detection.py`, `tools/tables/clean_false_target_rate.py`, and `tools/tables/make_dispersion_table.py`; XDM-DU/NTL ASR and ACC mean +/- sample SD over seeds, XDM-DU detection on all and successful triggered queries, and the clean false-target floor. Inputs are 280 main-study XDM-DU query dumps/endpoints, the per-run NTL observed CSV, and the clean false-target CSV. | Generators included; raw run data and the NTL analysis CSV are not bundled. |
| Table 7 (appendix) | `tools/tables/vflip_legacy_comparison.py`; VFLIP vs XDM-DU on the 123 same-model runs, using the same-model provenance CSV, legacy VFLIP clean/poisoned summaries, and the main-study XDM-DU output from `success_conditioned_detection.py`. | Generator included; provenance and legacy run data are not bundled. |
| Table 10 (appendix) | `experiments/hardening/run.py` and `experiments/hardening/summarize.py`; base DM=NONE recipe manifest and dataset root. Covers CIFAR-10 and BM, P=8, He et al. (TIFS) and VILLAIN, seeds 0-2 across `none` (paired post-training and random-epoch), `all` (1%), `window` (1%, 0.1%, 0.05%), and `two` (1%, 0.1%, 0.05%). The A3 (pass) comparison rows use `experiments/adaptive/run.py` (`a3_rho0p01`). | Included; see Table 10 below. |
| Table 11 (appendix) | `experiments/scaling/run.py`; fitted XDM-DU `fit_result.json` + checkpoint and dataset root (plus BadVFL cache for BadVFL). Evaluates `lambda` in `{0.1, ..., 1.0}` on the 70 P=8 models without retraining. | Included; see Table 11 below. |

The four scripts under `tools/tables/` accept input paths and an output directory on the command line. A CPU smoke check for each uses tiny synthetic inputs; full paper reconstruction requires the saved study outputs described above.

Example invocations:

```sh
python tools/tables/success_conditioned_detection.py --runs-root outputs/xdm-du --out-dir outputs/tables
python tools/tables/clean_false_target_rate.py --runs-root outputs/xdm-du --out-dir outputs/tables
python tools/tables/make_dispersion_table.py \
  --success-csv outputs/tables/success_conditioned_detection.csv \
  --ntl-csv inputs/ntl_main_observed.csv \
  --floor-csv outputs/tables/clean_false_target_rate.csv \
  --out-dir outputs/tables
python tools/tables/vflip_legacy_comparison.py \
  --provenance-csv inputs/legacy_vflip_provenance.csv \
  --xdm-csv outputs/tables/success_conditioned_detection.csv \
  --legacy-root inputs/legacy_vflip --out-dir outputs/tables
```

The artifact contains source code and run instructions, but not trained model checkpoints, run manifests, dataset files, or cached query sets. Prepare the datasets as described above, regenerate base checkpoints with the `Train a base model` command, and run the relevant post-hoc commands to recreate method outputs. XDM-DU writes per-query arrays when `--per-query-dump` is supplied and creates reusable BadVFL query caches on first evaluation under `--badvfl-eval-cache-root`; rerun the matching BadVFL source cell, target, seed, and query-selection settings to regenerate the same cache. Pass its `poisoned_eval_*.pt` file to `reeval_filter_models.py --query-cache` for fixed-query FILTER evaluation. Table rebuilding itself is CPU-only. Base training, post-hoc defense runs, and the Table 3 baseline runs use CUDA for the full study; the short training equivalence check can run on CPU.

## Equivalence checks

`tests/equivalence/README.md` documents the GPU comparison against the locked source pipeline. `tests/equivalence/run.py` compares every recorded per-query prediction, detector flag, metric endpoint, cleaning diagnostic, and removed reference-row index. `tests/equivalence/training_compare.py` runs the short CPU training check and compares scalar loss traces and model tensors bitwise.

Run the anonymization check before sharing the artifact:

```sh
python tools/anon_scan.py
```


## Table 3 baselines

The Table 3 comparison contains 35 P=2 runs: CINIC-10 with BadVFL, TECB, TIFS, and VILLIAN, plus Imagenette with TECB, TIFS, and VILLIAN; each setting uses seeds 0 through 4.

### CONFIRM

baselines/confirm/ contains our CONFIRM port, the auxiliary model, the cell runner, the paired summary builder, and confirm_config.json. No public CONFIRM implementation was available. The config file is the single record of fixed method settings.

The runner uses the received training embeddings as its reference set. For each class it takes the highest-confidence 20% of correctly classified rows, runs two-cluster KMeans (n_init=10, Euclidean distance, cell seed), and chooses the class with the largest center distance as the target class. It then forms the clean set from up to 200 highest-confidence correctly classified rows per non-target class.

One perturbation model is trained for every parameterized Linear layer of the top model. The P=2 ubd_bn top model has three such layers, so each cell trains three perturbation models. Each copy updates only its selected layer. Per-sample wrong labels are drawn uniformly from the other classes once and reused across epochs. Training uses SGD with learning rate 3e-4, momentum 0.6, batch size 64, and up to 100 epochs; it stops when mean confidence on the true labels falls below 0.4. Each epoch halves the learning rate when confidence drops by more than 0.05 and multiplies it by 1.5 when the drop is below 0.005, clamped to [1e-5, 1e-2]. Perturbations with a mean confidence drop below 0.1 are discarded. The threshold uses the largest mean confidence among each retained model's highest-confidence 10% of the clean set.

The response model copies the active-party bottom model, resets its parameters, and adds a Linear classifier. It uses SGD at learning rate 0.02, batch size 64, and 60 epochs. The per-cell auxiliary model cache is keyed by dataset and seed and validates the ordered active-party feature content.

To run a cell, supply the original run-output roots, dataset root, and a compatible source tree containing the locked V2 collector modules. The runner verifies the source train_new.py hash before collecting embeddings:

```sh
export FILTER_OUTPUT_ROOT=inputs/filter
export FILTER_BATCH1_ROOT=inputs/filter/batch1
export FILTER_LEGACY_ROOT=legacy-filter-root
export DATA_ROOT=inputs/datasets
export SOURCE_ROOT=inputs/source
python baselines/confirm/run_cell.py \
  --cell cinic10_badvfl_p2_seed0 \
  --root-map "$FILTER_LEGACY_ROOT=$FILTER_OUTPUT_ROOT" \
  --source-root "$SOURCE_ROOT" --data-root "$DATA_ROOT" \
  --out outputs/confirm/cinic10_badvfl_p2_seed0 --device cuda
python baselines/confirm/summarize.py \
  --confirm-root outputs/confirm --filter-csv inputs/filter/table3_per_run.csv \
  --out-dir outputs/confirm/summary
```

baselines/confirm/provenance.json records the frozen source digests. The prose design document is not redistributed.

### FILTER

baselines/filter/ contains the native training port used for the final runs, the model adapter, configuration builder, fixed-query evaluator, payload capture wrapper, and checkpoint helpers. filter_config.json records the run settings. The supplied official repository snapshot had no LICENSE file, so its source is not copied into the artifact; no edits or patch were applied to it. The adapter constructs configurations and evaluates native model checkpoints and attack payloads outside that source tree.

Both batches used the included train_filter.py and filter_defense.py port. The five CINIC-10 BadVFL cells (batch 1) use one fixed cached set of triggered queries, with query identities matched across arms. The other 30 cells (batch 2 native execution) use the native evaluation path with a fixed clean query loader and native attack payloads.

Final-version evidence is summarized in baselines/provenance.json: batch 1 is bound to its version manifest digest; batch 2 is the verified 30-cell cohort, bound to its ledger and the final config builder, model adapter, evaluator, and payload wrapper hashes. run_filter_campaign.py was the batch-1 training entry point. Campaign launchers, the batch-1 attestation producer, and ledger machinery are not included; the batch-1 producer hash is recorded in provenance, and portable fixed-cache evaluation is provided by reeval_filter_models.py. The batch-2 payload wrapper calls the included port.

A local copy of the official FILTER repository had no Git metadata, and no commit hash was recorded for the runs. The files in that local copy have preserved mtimes of 2026-11-15; this is the available estimate for when the copy was obtained, not a recorded acquisition timestamp. `clone_official.sh` requires a full commit hash supplied through `FILTER_COMMIT`; it cannot recreate the experiment-time revision without that value. It does not patch source files. The official implementation reproduction check in our environment did not match the paper's published numbers within the stated tolerance; the Table 3 results use the disclosed adapter and port path.

For a fixed cached BadVFL evaluation bundle, invoke:

```sh
python baselines/filter/reeval_filter_models.py \
  inputs/filter/off_bundle.pt inputs/filter/on_bundle.pt \
  --mode fixed --query-cache inputs/filter/badvfl_queries.pt \
  --data-root inputs/datasets --output-dir outputs/filter/fixed \
  --seed 0 --repeats 1 --batch-size 500
```

For the native batch-2 evaluator, build the per-arm JSON configs from the run roster, native run products, and fixed clean loader with build_native_configs.py; then call native_attack_eval.py --config CONFIG --output-dir OUTPUT --device cuda. The JSON config explicitly identifies the model adapter, attack artifact, fixed loader, target, attackers, and dataset preprocessing.

Use clone_official.sh DESTINATION with FILTER_COMMIT set to a known full commit before preparing a clean checkout. The included adapter and port do not alter the cloned repository.

### GBD

`baselines/gbd/` contains our port of GBD's CAP/CAC test-time detector (`gbd.py`), the CONFIRM-aligned cell runner (`run_cell.py`), and the summary builder (`summarize.py`), evaluated on the same 35 two-party cells with default algorithm parameters (`T=6`, `sigma=2`, batch size 64) at trigger prevalences `0.1` (six triggered queries per batch of 64) and `0.5` (half the batch).

```sh
python baselines/gbd/run_cell.py \
  --cell cinic10_badvfl_p2_seed0 \
  --confirm-root outputs/confirm \
  --root-map "$FILTER_LEGACY_ROOT=$FILTER_OUTPUT_ROOT" \
  --source-root "$SOURCE_ROOT" --data-root "$DATA_ROOT" \
  --out outputs/gbd/cinic10_badvfl_p2_seed0 --device cuda
python baselines/gbd/summarize.py \
  --gbd-root outputs/gbd --out-dir outputs/gbd/summary
```

## Table 4: Detector ablation, LOO, and equal-FPR

Run one Table 4 variant from a trained DM=NONE base checkpoint (for `no_multiplicity_full_threshold`, pass `--full-result-json outputs/ablation/full/result.json` or `--fixed-threshold`):

```sh
python experiments/ablation/run.py \
  --source-manifest outputs/base/RUN/run_manifest.json \
  --base-checkpoint checkpoints/base/<checkpoint>.pt \
  --data-root "$DATA_ROOT" \
  --output-dir outputs/ablation/RUN_margin_only \
  --variant margin_only --device cuda

python experiments/ablation/run.py \
  --source-manifest outputs/base/RUN/run_manifest.json \
  --base-checkpoint checkpoints/base/<checkpoint>.pt \
  --data-root "$DATA_ROOT" \
  --output-dir outputs/ablation/RUN_loo \
  --variant loo --device cuda

python experiments/ablation/run.py \
  --source-manifest outputs/base/RUN/run_manifest.json \
  --base-checkpoint checkpoints/base/<checkpoint>.pt \
  --data-root "$DATA_ROOT" \
  --output-dir outputs/ablation/RUN_equal_fpr \
  --variant equal_fpr --target-fprs 0.03 0.04 0.05 --device cuda

python experiments/ablation/summarize.py \
  --results-root outputs/ablation --out-dir outputs/tables
```

Supported `--variant` values: `full`, `margin_only`, `probability_only`, `passive_only`, `active_only`, `no_multiplicity_calibrated`, `no_multiplicity_full_threshold`, `no_multiplicity_alpha05`, `loo`, and `equal_fpr`.

## Table 5 and Table 9: Adaptive attacks and sparse decoys against reference cleaning

Run a Layer 1 baseline or adaptive arm (`A1`-`A4`) on a trained DM=NONE base checkpoint:

```sh
python experiments/adaptive/run.py \
  --source-manifest outputs/base/RUN/run_manifest.json \
  --base-checkpoint checkpoints/base/<checkpoint>.pt \
  --data-root "$DATA_ROOT" \
  --output-dir outputs/adaptive/RUN_a3_rho0p01 \
  --variant a3_rho0p01 --device cuda
```

Run a Layer 2 full-training adaptive arm from a base training recipe manifest (no `--base-checkpoint` required):

```sh
python experiments/adaptive/run.py \
  --source-manifest outputs/base/RUN/run_manifest.json \
  --data-root "$DATA_ROOT" \
  --output-dir outputs/adaptive/RUN_retrain_tifs_a3 \
  --variant retrain_tifs_a3_decoy0p01_resample --device cuda

python experiments/adaptive/summarize.py \
  --results-root outputs/adaptive --out-dir outputs/tables
```

Supported Layer 1 `--variant` values: `B0_uncleaned`, `B1_standard` (alias `B1_standard_v2`), `B2_oracle_clean`, `a1_sigma0p0001`, `a1_sigma0p01`, `a1_sigma0p05`, `a1_sigma0p1`, `a2_lambda0p0`, `a2_lambda0p25`, `a2_lambda0p5`, `a2_lambda0p75`, `a2_lambdauniform_0_1`, `a3_rho0p0005`, `a3_rho0p001`, `a3_rho0p002`, `a3_rho0p005`, `a3_rho0p01`, `a3_rho0p02`, `a3_rho0p05`, and `a4_decoy1`. Supported Layer 2 `--variant` values: `retrain_tifs_a1_sigma0p05`, `retrain_tifs_a3_decoy0p01_resample`, and `retrain_villian_a3_decoy0p01_resample`.

## Table 10: In-training random-epoch reference collection

Run one Table 10 schedule from a base DM=NONE training recipe manifest (no `--base-checkpoint` required; `--schedule none` evaluates both the random training epoch and the paired post-training pass on the same trained model):

```sh
python experiments/hardening/run.py \
  --source-manifest outputs/base/RUN/run_manifest.json \
  --data-root "$DATA_ROOT" \
  --output-dir outputs/hardening/RUN_none \
  --schedule none --device cuda

python experiments/hardening/run.py \
  --source-manifest outputs/base/RUN/run_manifest.json \
  --data-root "$DATA_ROOT" \
  --output-dir outputs/hardening/RUN_window_0p0005 \
  --schedule window --decoy-rho 0.0005 --device cuda

python experiments/hardening/summarize.py \
  --results-root outputs/hardening --out-dir outputs/tables
```

Supported `--schedule` values: `none` (no decoys; evaluates both `random_epoch` and paired `post_training`), `all` (resampled decoys in every poisoning epoch), `window` (resampled decoys in all ten epochs of the recording window), and `two` (resampled decoys in two random epochs of the window; evaluates both `hit` and `miss` on the same checkpoint and reports the expected ASR and FPR). Pass `--decoy-rho 0.01` (default) for the 1% rows and `--decoy-rho 0.001` or `0.0005` for the sparse-decoy rows.

## Table 11: Inference-time trigger scaling

Sweep the linear trigger scale `lambda` in `{0.1, ..., 1.0}` on a fitted XDM-DU run (or a directory of fitted runs) without retraining:

```sh
python experiments/scaling/run.py \
  --fit-result outputs/xdm-du/RUN/fit_result.json \
  --data-root "$DATA_ROOT" \
  --out-root outputs/scaling --device cuda

python experiments/scaling/run.py \
  --runs-root outputs/xdm-du \
  --data-root "$DATA_ROOT" \
  --badvfl-cache-root outputs/cache/badvfl \
  --out-root outputs/scaling --device cuda

python experiments/scaling/run.py \
  --out-root outputs/scaling --summarize-only
```
