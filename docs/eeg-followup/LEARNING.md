# What does swapping the EEG tell us?

**Five-minute version.** Imagine two guitars. A generator trained on guitars can draw a plausible guitar from its category prior. To test what EEG contributes, start from the same average guitar, keep the random noise fixed, and exchange only the two same-category recordings. Does each surface move toward the guitar that person saw? Then check whether making the right edit actually improves on leaving the average guitar alone.

**What each component does.** The EEG readout estimates a pattern of visual features from viewing responses. FiLM uses those features to change the denoiser's internal activations. The denoiser removes noise step by step to propose 3D points. The final paired edit takes the difference in the two proposed surface changes. Nearest-surface distances grade those points against each actual object, in both directions. A large empty patch on the prediction can matter even if every predicted point is near a real point.

**Worked example.** Suppose the swapped edit has error 0.060, the correct edit 0.054, and the unchanged shape 0.050. The right EEG reduces error 10% relative to the swap. Starting with the unchanged shape still gives the closest match. That is why both comparisons are needed. The project also tests the actual movie vector (can the decoder extract shape when it gets the stimulus?) and a code predicted from the presentation schedule (how much could recording order explain?).

**Small reproduction.** Run the three commands in the [checkpoint](README.md). Open the [object-level scores](../../benchmark/diffusion_swap/object_costs.csv), filter to pooled draws, and choose one category. Compare its two correct costs to the two swapped costs. Count both objects first, then average them as one category. The total of 72 categories sets the uncertainty unit for this historical test.

**Try these predictions before opening the answers.**

1. The swap makes the error worse in 47 of 72 categories. Can we infer that most individual objects beat both the swap and the unchanged shape?
2. The fresh EEG edit and the schedule-only edit both beat an unchanged category shape. Which additional comparison would support information beyond the measured schedule?

<details><summary>Answers and how to defend the result</summary>

1. The category average hides cases where only one sibling improves. The unchanged shape is a second comparison. On the historical medoid, 66 of 144 objects beat both controls.
2. Compare the correct EEG edit directly with the schedule-only edit on the same objects and noise. A positive lower 99% bound meets the registered schedule criterion. Other acquisition or stimulus cues may still be present.

A skeptical researcher should be able to ask who supplies the category, which training stage saw which objects, how a swap is paired, why visual access is a positive control, and whether the same viewers and categories were reused. A stronger mechanism claim would need evidence isolating which EEG features carry target-specific geometry. The closest published system uses a diffusion point-cloud decoder on EEG-3D. [Neuro-3D](https://arxiv.org/abs/2411.12248v3)
</details>

Learning status: explanation provided. Practice and demonstrated understanding have not been assessed.

**Apply it to the completed test.** On the original subset the swap cost more error (+7.10% in favor of correct EEG) while the advantage over unchanged was uncertain. On the second panel both controls missed. An unchanged average is a stronger practical test than showing the output reacts to a recording. Because the actual movie also missed the controls, these results leave several possible bottlenecks. [Tables and reproducible calculations](../../benchmark/diffusion_replication/README.md)

## Why would a correct shape measurement fail to improve a surface?

A recording can correctly order two objects by elongation even when stretching a category-average surface moves the wrong points. Consider two bottles. One can look more elongated because its neck is narrower while the body widths are similar. Stretching the whole bottle to reproduce the ranking changes the body as well. Measuring width at several heights gives the decoder more localized instructions. This example illustrates the distinction; it is not a diagnosis of any individual object in the dataset.

The [mesh-width experiment](../../benchmark/height_profiles/PROTOCOL.md) gave the decoder true 3D widths. The [movie experiment](../../benchmark/height_profiles/movies/PROTOCOL.md) instead measures horizontal spans in stimulus pixels. Frame angle, perspective and the mask used to isolate the object can change those measurements. The movie readout therefore learns the mapping from image measurements to 3D widths on training objects, then uses that fixed mapping for the two unseen siblings. Correct-versus-swapped tests assignment. Comparing against whole-frame features tests the added information in measurements from different heights.
