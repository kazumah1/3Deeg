# The EEG assignment carries over to fused visual edits, with wide uncertainty

On the same 61 pairs, correct EEG inputs selected fused edits with 13.58% lower mean surface error than deliberately exchanging the inputs. The same comparison against a uniform random choice yielded 7.28%. Those two contrasts express the same direction evidence: the uniform loss is the midpoint of the EEG and exchanged losses.

| Comparator | Surface-error reduction with fused edits chosen by EEG (99% interval) |
|---|---:|
| Exchanged EEG | +13.58% [0.14, 28.61] |
| Unchanged | +4.76% [−1.79, 13.03] |
| Recording-order choice | +2.89% [−4.68, 14.14] |
| Equal probability of each candidate | +7.28% [0.07, 16.69] |
| Local-width edits chosen by the same EEG | +1.35% [−3.45, 7.36] |
| Correct movie supplied directly | −3.07% [−6.79, 0.10] |

The selection advantage over exchanging EEG appears for two different visual implementations. The fused implementation missed its promotion criteria, including improvement over the local-width implementation. The same ten calibrated viewers, decisions, target pairs and primary grading points underlie the comparison. A larger swap penalty could also reflect larger errors when the wrong edit is applied. The tested scope remains two-candidate selection on reused objects. No new training or independent evaluation occurred.

[Protocol](PROTOCOL.md) · [Pair losses](category-losses.csv) · [Scorer](score.py)
