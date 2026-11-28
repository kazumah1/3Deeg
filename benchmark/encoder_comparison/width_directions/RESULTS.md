# Movie embeddings predicted width, but the four-way EEG choices barely used these directions

A movie-only readout trained on other categories correctly ranked which of two same-category objects was wider 59.67% of the time across eight width measurements (99% category interval 55.72–63.57%). The eight fitted coefficient directions were linearly independent. The visual positive control passed.

On 244 represented-category queries, removing all eight directions changed 7 movie selections and left the correct count at 87. The relative change in surface error was −0.04% [−0.36, 0.26], where positive would mean removing the directions hurt. Removing eight random directions changed 2 choices; removing directions trained on shuffled widths changed 6. The difference in surface error between the true-width removal and either control removal remained uncertain. Keeping the width directions alone yielded 54 correct choices. The second surface sample gave the same decision.

This tests whether the frozen matching rule uses the linear subspace learned for these particular widths. The result does not characterize all geometric information in EEG, other embedding directions, or other decoders. For the talk, distinguish a visual property that can be read out from a property demonstrably used by EEG to select a movie.

[Protocol](PROTOCOL.md) · [Results](results.json) · [Selections for all five conditions](choices.csv)
