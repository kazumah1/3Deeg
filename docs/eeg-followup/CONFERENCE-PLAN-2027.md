# ICML and NeurIPS 2027 submission plan

Updated December 8, 2026. Both venues are project targets. Submission depends on the evidence and each venue's policy.

## ICML

Test whether better held-out shape reconstruction predicts greater sensitivity to the correct EEG. The starting evidence is the [single-participant cuboid audit](CUBOID-VERIFICATION.md). Its six fits cover three seeds per decoder. Additional participants are the priority for replication.

- By December 18, inventory participant checkpoints, object IDs, saved predictions and repeat counts. Lock eligible participants, independent test objects, the same-category swaps, primary metrics and uncertainty analysis before scoring. Label any previously examined panel as replication of an analysis on known objects.
- By December 31, verify all authors' OpenReview accounts and produce a first paired figure. Report each participant's architecture difference in shape error and the change under EEG swaps. Include a category template and a positive control with known object-specific shape information.
- By January 8, decide whether the matched results and uncertainty support a full empirical paper. Wide intervals leave the size of the EEG effect unresolved. Specify a meaningful effect size before claiming a negligible effect.
- January 14 is the abstract deadline and January 22 the full-paper deadline, both Anywhere on Earth. Final decisions are scheduled for May 3.

[ICML call and dual-submission policy](https://icml.cc/Conferences/2027/CallForPapers) · [Official dates](https://icml.cc/Conferences/2027/Dates)

## NeurIPS

Target Evaluations & Datasets. A distinct second paper would introduce and validate a reusable evaluation protocol. Test whether it recovers known changes in object-specific information across decoder families and whether another dataset or independent pipeline reproduces the conclusions. Release executable scoring, permissible split manifests and reference outputs. Adding subjects or repackaging the ICML figures alone would leave the central contribution shared.

If ICML declines the first paper, a revised version can instead target NeurIPS after ICML review ends, subject to the published NeurIPS 2027 rules and deadline. If ICML accepts it, pursue the distinct second contribution only if it stands on independent evidence. Recheck overlap, anonymization and disclosure requirements when the 2027 call appears. April is an internal drafting target.

[NeurIPS future meetings](https://neurips.cc/Conferences/FutureMeetings) · [Prior evaluation track scope](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets)
