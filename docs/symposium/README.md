# Project recovery · December 13, 2026

The separate [home-directory research backup](https://huggingface.co/datasets/kazumah/3deeg-packed/tree/b37390527abda005069f9343f99a708e1a549502/research-runs/2026-12-13) covers the additional semester runs. Extract the five tar files into the same empty recovery directory. Paths begin with `3deeg-runs/`, `3deeg-data/` or `Downloads/`. The records archive includes the original frozen cuboid ZIP, scripts and reports. The two array archives hold experiment outputs and checkpoints. The replay archive holds packaged evaluations. The extra archive includes staged preprocessing code and source revisions.

Each line of `inventory.jsonl` lists relative path, bytes, SHA-256, storage group and any matching upstream repository and path. For upstream files, look up the SHA-256 in `remote-files.jsonl` from the extra archive to recover the pinned revision. Source downloads, extracted model weights, licensed meshes and runtime caches may require fresh downloads or regeneration. ShapeNet requires approved access. Recreate local environments and symlinks as needed.

Start with `git clone -b codex/hf-packed-data https://github.com/kazumah1/3Deeg.git`. This branch holds the [final print PDF](3Deeg-print-1.pdf), [cuboid audit](../eeg-followup/CUBOID-VERIFICATION.md), [conference plan](../eeg-followup/CONFERENCE-PLAN-2027.md) and research records.

Use separate checkouts for the other two branches.

- `codex/archive-colab-2026-12` contains SYMPOSIUM_RESULTS.md, the model code and paired bootstrap scripts.
- `codex/archive-poster-2026-12` contains the earlier editable poster and its build scripts. The print PDF includes subsequent edits.

Restore the [packed data](../packed-data-migration.md) and [research runs](../team-research-update-2026-11-27.md) using the private dataset. Extract the [supplement](https://huggingface.co/datasets/kazumah/3deeg-packed/blob/dd8ae9f9751b35a1275d76709612874409f7ee8f/research-runs/3deeg-supplement-2026-12-13.tar.gz) at the research checkout root for the cuboid audit under `.cache/cuboid-claim-check`, the poster deck export, and run records. The archived shell scripts under `colab-pipeline-run/runs` reference the original machine's paths. Review paths and compute costs before using them.

The supplement SHA-256 is `788b61c8031d4f3717f26f80825d9a9adcfdb149410f9f3334b7d5a32425658e`. Movie analyses use `video_new.zip` from [the original release](https://huggingface.co/datasets/guozq21/neuro-3D) at `data/neuro-3d/archives/video_new.zip`.
