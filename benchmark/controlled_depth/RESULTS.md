# A stimulus pair for separating binocular disparity from outline

Both conditions show the same rectangular opening full of random dots. Each pair uses exactly the same left-eye image. In the right eye the corresponding dots shift horizontally, with opposite signs in the two conditions. Near the top and bottom the shift is zero; in the middle it reaches three pixels. The right-eye crop retains the same random-dot distribution in either condition. The sign can therefore be recovered by comparing the eyes. This stimulus represents a depth profile varying with height at a single viewpoint.

| Pixel-level check | Result |
|---|---:|
| Exact row shift recovered from matching left/right views | 6,144/6,144 |
| Exact shift after replacing the right view with an independent dot pattern | 14.34% |
| Zero shift recovered when identical images went to both eyes | 100% |
| Aperture mask equality | Every image pair |

This is a stimulus-generation result. Three pixels has no fixed depth in centimeters or visual angle until the display and viewing distance are calibrated. Selecting among seven shifts gives 14.29% under uniform guessing, a descriptive reference for the unrelated-image check. Rows within a stimulus are correlated.

## Decision for study-team review

The first decision is whether the lab can deliver synchronized, eye-specific frames with known pixel pitch, viewing distance and crosstalk. Verify through each eye that the intended images and disparity sign reach the display. If feasible, check whether participants can distinguish the two profiles binocularly on unseen dot seeds while either eye alone provides chance-level discrimination. Fixation, eye movements, randomized order, seed-disjoint splits, and keeping the response cue outside the EEG window matter for interpreting a neural result. Select participant numbers and decision thresholds with the study team before collection. A positive EEG result would first support discrimination of this signed disparity profile under those viewing conditions. Generalization to natural object meshes would require another experiment.

[Locked software test](PROTOCOL.md) · [Generator and checks](check.py) · [Results](results.json)

A [single-eye crosstalk simulation](crosstalk/RESULTS.md) recovered the sign from a 0.5% simulated ghost image. In the monocular behavioral control both display channels should continue showing the stereo stimulus while the unused eye is physically occluded.

An [alternative stimulus using random-phase stripes](phase/RESULTS.md) eliminated the one-eye cue under ideal continuous optical mixing, but the known-model single-eye matcher recovered the label after simulating 8-bit source rounding. The hardware check remains necessary for either design.
