# Why 26 more correct identifications did not reduce surface loss

Moving from independent EEG choices to one-to-one four-movie assignment corrected 57 mistakes and introduced 31. The 57 corrections reduced total surface loss by 2.09 percentage points of the independent decoder's loss. The 31 lost matches cost 2.70 points, more than all 57 corrections saved. Switching between two incorrect movies cost another 0.45 points, reproducing the 1.06% net increase.

| Change in movie identity | Objects | Shape improved | Shape worsened | Contribution to overall error reduction |
|---|---:|---:|---:|---:|
| Wrong to correct | 57 | 36 | 21 | +2.09 pp |
| Correct to wrong | 31 | 8 | 23 | −2.70 pp |
| Different wrong movie | 47 | 21 | 26 | −0.45 pp |
| Same movie | 109 | 0 | 0 | 0.00 pp |

The contributions share one denominator, the total independent decoder loss. On the second sample the three nonzero contributions were +2.09, −2.72 and −0.43. This explains the observed panel mean, whose uncertainty interval spanned zero. On 21 corrected matches the actual movie's predicted surface was farther from the mesh than the previously selected movie's surface. This comparison identifies a limitation of the movie-to-edit stage alongside the unequal costs of assignment mistakes. A loss-aware assignment method would need to predict those costs using training data; held-out target surfaces belong only in evaluation.

[Protocol](PROTOCOL.md) · [Results on both samples](transitions.csv)
