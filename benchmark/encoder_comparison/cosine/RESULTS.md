# Length normalization changed few four-movie choices

Cosine scoring changed 17 of 244 choices relative to the centered dot product, correcting four identities and losing three previously correct ones (88 versus 87 correct). Among the four corrected identities, two returned a closer surface and two a worse one. Ten changes switched between incorrect identities.

| Comparator | Cosine reduction in surface error, % (99% category interval) |
|---|---:|
| Existing dot-product choice | −0.16 [−1.40, 0.79] |
| Exchanging the cosine encoder's choices | 4.20 [0.002, 8.64] |
| Unchanged shape | 1.51 [−2.77, 5.15] |

The primary swap lower bound was marginal (0.00247%). Gains over the current decoder and unchanged shape remained uncertain, missing the joint promotion rule. The second surface sample gave −0.17% versus the current decoder. Keep the original matcher. These 244 previously evaluated objects test the scoring rule while holding the frozen embedding fixed. No conclusion about training a different embedding follows from this test.

The [prediction CSV](predictions.csv) can be passed directly to the [team scorer](../README.md). [Protocol](PROTOCOL.md) · [Both samples](results.json)
