# Agreement between viewer groups did not improve the edit policy

Two groups of five viewers chose an assignment independently from their EEG and the same two candidate movies. On agreement, the decoder applied the usual pooled edit. On disagreement, it returned the unchanged category-average shape. All pairs stayed in the surface score.

| Primary result | Original 61 pairs | Second 61 pairs |
|---|---:|---:|
| Pairs edited | 34 | 33 |
| Correct among edited | 27/34 (79%) | 23/33 (70%) |
| Error reduction versus unchanged | 0.29% [−1.33, 1.80] | 2.34% [0.16, 5.23] |
| Versus always applying the pooled edit | −0.16% [−0.99, 0.67] | −0.45% [−1.52, 0.18] |
| Versus random editing at matched coverage | 0.04% [−0.77, 0.81] | 0.85% [−0.36, 2.33] |
| Versus reversing accepted edits | 1.06% [−2.22, 4.30] | 5.63% [0.73, 11.76] |

Brackets are 99% paired category-bootstrap intervals. The second panel retains some object-specific benefit, but agreement did not demonstrate better surfaces than the existing pooled decoder or random selection at the same coverage on either panel. Retain the pooled decoder as the reference. Separate viewers shared stimuli and acquisition design. This is an internal test of an abstention rule, not an independent replication.

[Locked protocol](PROTOCOL.md) · [All estimates and second point sample](results.json)
