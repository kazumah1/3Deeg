# Most omitted-category galleries contained a useful edit

Each target had four proposed surfaces. An evaluator selected the closest using one point sample from the true mesh, then scored that choice with disjoint points from the same mesh. All percentages below are reductions in surface error versus the unchanged category shape on that second sample, with 99% category-bootstrap intervals.

| How the proposal was chosen | 244 represented-category targets | 40 omitted-category targets |
|---|---:|---:|
| Best of four with access to target geometry | 13.67% [10.72, 16.32] | 8.22% [3.74, 14.44] |
| Correct movie identity | 7.51% [4.67, 10.44] | 0.83% [−1.52, 4.98] |
| Highest EEG movie score | 1.68% [−2.63, 5.29] | −1.28% [−15.66, 6.88] |

On omitted categories the evaluator-selected proposal beat unchanged for 37/40 targets. The correct movie's proposal did so for 21/40. Among the 19 where it failed, another proposal improved the surface for 16. The correct movie was the closest on the primary points for 14/40. A useful edit therefore often existed even when the movie-to-edit mapping gave that target an unhelpful edit. This finding describes the available proposals. Selecting with access to the target mesh is privileged, and disjoint point samples do not provide independent objects or prove an EEG decoder could find the useful edit.

For future model development the informative comparison is whether a movie-based predictor can close that assignment gap using only permitted inputs. The 40 transfer targets have been analyzed repeatedly and are unsuitable for tuning that predictor. Keep the category prior as a baseline and reserve new objects for confirmation.

[Protocol](PROTOCOL.md) · [Numerical results](results.json) · [Object-by-object decisions](objects.csv)
