# Frozen-encoder integration verification

**Status:** verified for frozen `f_g` integration; no encoder retraining or decoder run was performed.

## 1. Verified checkpoint

| Item | Verified value |
|---|---|
| Checkpoint | `drive/runs/enc_sub01/best.pt` |
| SHA-256 | `b086fdb6e3397c88de1100f01b12388b34b81df27b3e0ea33c0ff07ae2a43526` |
| Participant | `sub01` |
| Split | `ours`: variants 00–06 train, 07 validation, 08–09 test |
| Object counts | train 504, validation 72, test 144 |
| Selected epoch | 22 (from the final `saved_best` record in `metrics.jsonl`) |
| Loading test | Successfully loaded by the frozen GPU export and used to write `embeddings.npz` |

The selected `best.pt` contains **only** `model`, `epoch`, and `metrics` fields—there are no optimizer (`opt`) or scheduler (`sched`) states. It is suitable for frozen inference but cannot resume training exactly. The separate `last.pt` contains `model`, `opt`, `sched`, `epoch`, `best`, and `epochs`; it is the resumable-training artifact.

The source loader is `n3d/encoder.py:401` (`load_trained`), used by the export loop at lines 398–410. The completed export is direct evidence that the checkpoint loaded into the current encoder implementation and ran inference successfully.

### Checkpoint-selection caveat

`config.json` records the split, participant, and training settings but **does not record the selection metric**. The available metric log contains no NLL values. Its four `saved_best` events at epochs 0, 9, 17, and 22 exactly track improvements in `val_retr_cat_top1` (1/72, 2/72, 3/72, and 4/72); therefore `val_retr_cat_top1` is the supported inference for the selection criterion. It is not an explicitly preserved field, so this criterion cannot be certified with the same strength as the checkpoint path, hash, or epoch.

This also means the local artifact should not be described as an epoch-38 / validation-NLL checkpoint.

## 2. Geometry representation extracted

`n3d/encoder.py:80–85` calls the model and unpacks:

```python
f_g, shape_logits, f_a, color_logits = model(dyn, stat)
```

The cache uses only the first return, `f_g`, with 1,024 float32 dimensions. It does not condition on classification logits, `f_a`, or any hidden intermediate. The export function at `n3d/encoder.py:398–410` calls the frozen model for every split and saves the outputs. This is the geometry feature intended to condition the Neuro-3D geometry decoder.

## 3. EEG-to-object-to-geometry alignment

`n3d/data.py:53–70` loads the canonical `objects.json` list and maps every raw EEG `label` to its corresponding object index. That same index accesses the first axis of `geometry_point_cloud_simple.npy`.

Verified data assets:

| Asset | Verified shape |
|---|---|
| EEG dynamic stream | `(1728, 64, 600)` |
| EEG static stream | `(1728, 64, 250)` |
| Geometry target array | `(720, 8192, 6)` |
| Canonical objects | 720 |

The labeled cache verified exact equality between every `object_id` and `objects.json[object_index]`, and `point_cloud_row == object_index`. All rows therefore have a deterministic target point cloud: `geometry_point_cloud_simple.npy[point_cloud_row]`.

## 4. Repetition policy

`EEG3D` groups trials by `(participant, object)` (`n3d/data.py:92–100`). At evaluation, `average=True` averages each object's raw EEG repetitions **before** model inference (`n3d/data.py:105–108`). The export runs both modes:

| Cache representation | Encoder input | Rows | Repetitions |
|---|---|---:|---|
| `mean_over_repetitions` | EEG averaged before encoding | 720 | train 2, validation 2, test 4 |
| `individual_trial` | each raw EEG trial encoded separately | 1,728 | train 1, validation 1, test 1 per row |

For primitive decoding at object level, use `mean_over_repetitions`. It exactly matches the evaluation-time preprocessing expected by this checkpoint. Trial rows are retained only for analyses of trial variability.

## 5. Leakage/split compatibility

The verified split is object-disjoint by variant:

| Split | Variants | Objects |
|---|---|---:|
| Train | 00–06 | 504 |
| Validation | 07 | 72 |
| Test | 08–09 | 144 |

No object ID appears in more than one split. This is compatible with the proposed primitive-decoder 504/72/144 object-disjoint protocol, provided the decoder obtains geometry/primitive targets through the cache's `point_cloud_row` and does not recombine rows across splits.

## 6. Delivered cache

| File | Purpose |
|---|---|
| `embeddings.npz` | Unmodified frozen encoder output, including `f_g`, logits, `f_a`, and numeric labels grouped by split/repetition mode |
| `f_g_labeled_cache.npz` | Flat, decoder-ready cache containing only frozen `f_g` plus complete provenance labels |
| `f_g_labeled_cache.manifest.json` | Format, source paths, checkpoint hash, fields, and policy notes |

The labeled cache has shape **`(2448, 1024)`** and fields:

`f_g`, `object_index`, `object_id`, `category_index`, `category_id`, `variant`, `split`, `representation`, `repeat_index`, `repetitions_used`, `subject_id`, `point_cloud_row`.

The cache builder is `scripts/build_labeled_fg_cache.py`. It copies the stored frozen `f_g` values exactly; verified byte/value equality holds after concatenating the corresponding blocks from `embeddings.npz`.

## 7. Sanity checks completed

- All 2,448 `f_g` rows are finite float32 values with 1,024 dimensions.
- There are 720 unique object IDs, matching `objects.json` exactly.
- Object IDs, category IDs, and variants agree with canonical metadata.
- All point-cloud references are valid rows 0–719 of the geometry array.
- Mean-row counts are 504 / 72 / 144 for train / validation / test.
- Trial-row counts are 1,008 / 144 / 576, with repeat ordinals 0–1 for train/validation and 0–3 for test.
- The GPU export successfully loaded the checkpoint. No training, fine-tuning, architectural change, or decoder experiment was run.

## Remaining caveats

1. The selection criterion is inferred from the retained metric log rather than saved explicitly in `config.json` or checkpoint metadata.
2. The local run stopped at epoch 24 although its configuration declares 200 epochs. The `best.pt` is still a valid, loadable epoch-22 snapshot, but it is not a completed 200-epoch training run.
3. This verifies data plumbing and frozen-feature provenance. It does **not** establish that `f_g` contains sufficient instance-level geometry information for primitive reconstruction; that is the next decoder experiment's scientific question.
