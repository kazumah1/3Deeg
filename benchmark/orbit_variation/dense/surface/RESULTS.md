# Sampling more densely stabilized the movie measure but did not improve shape edits over ten frames

On all 305 development objects, the 40-frame input was averaged into ten consecutive blocks so the decoder saw the same number of features as before. Against the existing ten-frame decoder, mean surface error fell by 0.07% (99% category interval −0.28 to +0.42%). This missed the promotion rule. Against the unchanged category shape and against exchanging the two objects' edits, the dense movie measurements retained clear advantages.

| Dense aligned blocks compared with | Relative reduction in surface error | 99% category interval |
|---|---:|---:|
| Original ten frames | +0.07% | −0.28 to +0.42% |
| Unchanged category shape | +3.55% | +1.88 to +5.31% |
| Exchanged dense predictions | +11.27% | +7.21 to +16.05% |
| Single first frame | +1.87% | +0.37 to +3.26% |
| Averaging the entire movie to six features | +1.39% | −0.14 to +2.80% |
| Object-specific circular shift of the ten blocks | +2.01% | +0.51 to +3.36% |

The object-specific shift kept every measurement and the same model size, while changing which point in each movie occupied the first input slot. As an implementation check, applying each of nine common shifts to all objects preserved paired width predictions within 1e-10. A shared temporal reference helped this visual decoder on these development categories. The comparison cannot distinguish a common camera angle, a characteristic starting pose, or the static segments near movie endpoints. The shifted control used one predetermined shift assignment per object.

Both target movies and three other same-category meshes were provided. Whole categories were withheld from regression fitting. All 1,220 original movie and unchanged scores reproduced the archive. The 610 pairs reuse 305 objects; uncertainty resamples 61 categories.

**Decision.** Keep ten sampled frames for the existing visual surface benchmark. Use denser sampling for measuring rotation-dependent outline variation, where it passed the separate reliability test. The aligned multiview advantage over a single frame is a positive visual result; it does not measure EEG sensitivity to viewpoint.

[Locked design](PROTOCOL.md) · [All costs](costs.csv) · [Intervals](results.json) · [Common-shift check](rotation-check.json)
