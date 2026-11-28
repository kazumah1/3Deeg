# Tilted projections fit the movie outlines more closely

Across 13 prespecified development movies, average silhouette overlap rose from 0.437 with a level camera to 0.462 at 30° elevation. The tilted projection won on 12 of 13 movies, meeting the prespecified 10-movie threshold. Overlap measures the fraction of the combined foreground area shared by the projection and recorded outline. Even after favorable alignment, the average overlap was below half.

These movies span 13 categories but all come from the same held-category fold. They share its roll correction. Frame position and size were normalized, and orbital phase and direction were chosen using each known target. The experiment isolates a projection difference under those freedoms. It does not establish the physical camera angle, quantify segmentation accuracy, or show that tilt improves blind surface reconstruction.

The next comparison should change elevation in the movie-to-hull reconstruction while retaining the earlier swaps, category-average baseline and surface grading. A closer 2D outline alone is insufficient for promoting a neural decoder.

[Locked design](PROTOCOL.md) · [Per-movie overlaps](scores.csv) · [First movie across ten frames](example.png). In the image the top row is level and the bottom row tilted. Green is movie foreground only, magenta is projection only and white is their overlap.
