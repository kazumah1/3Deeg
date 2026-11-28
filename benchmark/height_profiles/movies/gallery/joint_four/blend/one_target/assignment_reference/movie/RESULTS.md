# Supplying the correct movie improves surfaces, but many linked proposals miss their target

On 244 objects in represented categories, choosing the proposal associated with the true movie reduced surface error by 7.48% versus unchanged [4.49, 10.33] and 5.70% versus the matched pooled EEG blend [2.86, 8.47]. Brackets are 99% category-bootstrap intervals. Access to the true movie identity is privileged. The proposal is still predicted from its silhouette and training shapes. Each of the four candidates shares the same category starting shape.

| Primary grading sample | Correct movie proposal | Matched EEG blend |
|---|---:|---:|
| Linked surface closest among four on an individual target | 93/244 | 74/244 |
| True assignment uniquely best among 24 in a whole category | 11/61 | 1/61 |
| Median rank of true assignment (1 best) | 4/24 | 9/24 |
| Gain over uniform random one-to-one assignment of these surfaces | 10.17% | 1.49% |

The independent second point sample gave the same median ranks and 5.73% lower error for the correct movie versus the matched EEG blend. The improvement establishes useful shape information in the supplied movie proposals in these represented categories. Yet for 151 of 244 targets, another movie's proposal fit the target better. Supplying movie identity changes both the reliability of the selection and the use of a single proposal in place of a blend, so the 5.70% difference cannot be assigned entirely to the EEG encoder. This visual positive control and the omitted-category visual comparison have different results and different object rosters.

[Protocol](PROTOCOL.md) · [Both grading samples](results.json) · [Complete movie-to-target scores](costs.csv)

## Where the 5.70% difference arose

Using the top EEG movie in place of the EEG blend raised mean error by 0.23% of the blend baseline. Then substituting the correct movie, with both methods returning one proposal, lowered it by 5.93% of that same baseline [2.36, 10.46]. The two steps sum to a 5.70% reduction. For the first step the 99% interval on error reduction was −3.06 to 2.17%. These are paired changes along one fixed sequence; they do not predict the benefit of retraining a classifier.

The EEG top choice was correct on 87/244 objects. Correcting the remaining 157 identities improved the surface for 98 and worsened it for 59. The helpful corrections contributed +8.34 percentage points and the harmful corrections −2.41, producing the +5.93 contribution. The second grading sample gave the same counts. A selector that corrects the 59 geometrically unfavorable errors alone could improve identity accuracy and worsen mean surface error. This is why changes to identification should be assessed with the returned meshes.

[Accounting protocol](PATH-PROTOCOL.md) · [Paired intervals and verification](path-results.json)
