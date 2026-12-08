# Equivalence checks

Use the locked source snapshot that produced the supplied base models as `ORIGINAL_ROOT`; set `ARTIFACT_ROOT` to this directory. Each run writes isolated output under `WORK_DIR` and compares all per-query arrays, the ASR/ACC/FPR endpoints, cleaning diagnostics, and exact removed row indices per class. The harness disables Python bytecode writes in both trees. Use the same CUDA device, data root, and environment for both paths.

```sh
python tests/equivalence/run.py \
  --original-root "$ORIGINAL_ROOT" --artifact-root . \
  --source-manifest "$SOURCE_MANIFEST" \
  --base-checkpoint "$BASE_CHECKPOINT" \
  --data-root "$DATA_ROOT" --work-dir "$WORK_DIR/<case>" \
  --case-id <case> --device cuda
```

Run once for each of these supplied base models:

- `bm_villian_p2_seed0`
- `cifar10_villian_p8_seed0`
- `cifar10_badvfl_p8_seed0`

For the short CPU training comparison, use the same source snapshot and Bank Marketing CSV:

```sh
python tests/equivalence/training_compare.py \
  --original-root "$ORIGINAL_ROOT" --artifact-root . \
  --data-root "$DATA_ROOT" --work-dir "$WORK_DIR/training-cpu"
```

This runs two epochs with two parties, batch size 500, seed 0, and the paper base-model settings. It compares every scalar backward loss recorded and every model tensor in the saved checkpoint. Post-training poisoned-set evaluation is skipped because it is outside the two-epoch training comparison.
