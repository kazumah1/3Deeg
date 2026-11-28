# EEG-weighted averaging produced a small gain over three surface controls

For each query the decoder averaged four corresponding candidate point clouds using its uncertainty across the 24 possible joint assignments. It used the same 244 objects and pooled observations as the hard assignment. The candidate movies and category were supplied.

| Comparison | Percent lower mean surface loss, primary (99% interval) |
|---|---:|
| Unchanged category shape | 1.21 [0.15, 2.44] |
| Recording-order weighted shape | 1.73 [0.08, 3.62] |
| Equally weighted candidate shape | 1.17 [0.18, 2.36] |
| Hard EEG assignment | 0.58 [−2.46, 3.62] |

The three positive lower bounds also held on the second surface sample. The implementation missed the four-comparison promotion criterion because the hard-versus-blended contrast remained uncertain. This provides an exploratory point-cloud endpoint where EEG-dependent weights helped over uniform, schedule and unchanged controls on the same objects. The improvement is small and conditional on this closed gallery. The weights were scaled within each gallery and have no validated probability interpretation. The study reused known targets, viewers and an acquisition investigated extensively; repeating surface sampling does not provide an independent replication. All 488 hard-choice costs reproduced before interpreting the blend.

[Protocol](PROTOCOL.md) · [Both samples](results.json) · [Object costs](costs.csv)
