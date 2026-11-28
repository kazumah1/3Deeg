# Correct identification can coexist with a visibly misaligned outline

The six fixed examples show the actual first frame, the extracted foreground boundary in green, and two point-projection outlines in magenta. The linked wineglass was retrieved correctly even though its projected stem runs almost horizontally and its stem in the movie runs diagonally. The matched table also has visibly displaced legs. For the mismatched shoe the linked outline follows the shoe's long axis more closely by eye than the retrieved outline in this frame. Retrieval scored all ten views, so a single-frame impression cannot overturn the ranking.

The green masks generally follow recognizable objects, although the wineglass has an interior break and fine shoe details are imperfect. The largest component contained 99.7–100% of thresholded foreground in these six frames. This rules out large disconnected threshold components in these examples; it does not measure coverage of true foreground pixels. Gross segmentation failure alone is an incomplete explanation for the visible differences. Orientation, camera roll and projection remain plausible, and the width descriptor discards contour detail.

The next controlled comparison should add a camera-roll term estimated on development data and test its effect on held-category correspondence, with identical fitting freedom for every candidate. The six examples provide a hypothesis only. The overlays use fitted position, scale and orbital phase and do not recover physical camera calibration.

[Visual comparison](examples.png) · [Selection and alignment rule](PROTOCOL.md) · [Selected objects](examples.csv)
