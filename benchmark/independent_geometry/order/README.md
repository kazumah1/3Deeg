# Can the same viewer supply repeated evidence in both presentation orders?

Six presentations of each object do not establish that both sibling orders were observed. Under the illustrative assumption of six complete rounds with independently fair sibling order, exactly 62 of 64 possible sequences contain both orders (96.9%). Only 50 of 64 contain at least two observations of each order (78.1%). Explicitly counterbalancing three rounds each way would give all complete viewer–pair cells three observations per order. These are design calculations. The actual external randomization and usable round structure are unknown.

Use the locked roster JSON from design.py and a trial log with participant, trial, category, object, round and position. Round must identify a comparable repeat block from the acquisition logs, unique across sessions within participant. Position is the integer presentation order within that round. Subset the log to roster objects, retaining support-object trials so a viewer with missing evaluation objects still appears. Cross-check the participants against the enrollment or epoch manifest; an entirely absent viewer cannot be inferred here. If rounds cannot be established from logs, report the round-based comparison as unavailable. Assigning rounds by arbitrary CSV row order could create spurious reversals.

Run `python audit.py roster.json trials.csv` from this directory. Output covers every observed viewer and locked pair, counting earlier, later, incomplete and ambiguous rounds. An ambiguous round has repeated observations of either sibling and is excluded from the direction counts. Inspect these counts and the trial-to-asset and epoch joins before locking an inference rule. A successful audit establishes opportunity to compare orders. It cannot certify independent randomization or a neural effect.

[Audit](audit.py) · [Verification on all six-round orders](verify.py)

## Proposed schedule for a new acquisition

For a new study the team controls, generate six planned rounds per viewer with the [crossover generator](crossover.py). Randomize three complete rounds separately for each viewer. Three rounds later, exchange the positions of the two objects in each evaluation pair and shuffle support objects within the remaining positions. Each sibling appears once per round. Each is earlier three times, and the two siblings occupy exactly the same multiset of six slots. Averaging a fixed slot-only response therefore gives identical values for both siblings, even for a nonlinear slot response. A fixed round-only effect also cancels. Round-by-position interactions, carryover, adaptation, and missing or rejected trials can still distinguish the siblings.

From this directory run:

    python3 crossover.py roster.json --participants V1 V2 --seed 1042 > planned-trials.csv

Choose and record the study seed before collection. Preserve the generated CSV and capture actual display order, timing and usable EEG epochs separately. Audit the observed sequences after artifact rejection; scheduled balance can disappear. The repeat on paired slots introduces a dependency between rounds, so any randomization analysis must preserve that pairing. Review practical round duration, rest breaks and display timing with the acquisition team. This proposal is for a new recording. The delivered MindSpace3D logs, when available, must be evaluated exactly as recorded.

[Verification](verify_crossover.py) exercised twenty seeds on a synthetic six-category roster with 78 objects and three viewers, verifying 1,440 viewer–pair schedules, identical sibling slot histograms, 3:3 order balance, and complete rounds. No participant data were collected.

### After EEG artifact rejection

Use the actual trial log in the planned CSV schema, with an additional kept column (1 for a usable epoch, 0 for a rejected epoch). The [retention audit](retained.py) takes the roster, observed CSV and explicit participant IDs. A participant missing from the log remains in the denominator. For rounds (1,4), (2,5) and (3,6), a complete crossover requires both siblings exactly once in each round, exchanged logged positions and four usable epochs. The audit emits the trial IDs for each balanced subset and the exclusion counts for every participant–pair cell. Freeze the EEG rejection procedure before scoring. Equal weighting within each selected crossover cancels additive position-only and round-only effects. Missing trials must retain their original logged positions; compacting the slot numbers after rejection invalidates the check.

    python3 retained.py roster.json observed.csv --participants V1 V2 > balanced-trials.json

| Illustrative per-epoch retention | Cells retaining ≥1 crossover | Cells retaining ≥2 crossovers | Expected balanced observations per object per viewer |
|---|---:|---:|---:|
| 95% | 99.36% | 90.95% | 4.89 |
| 90% | 95.93% | 72.65% | 3.94 |
| 80% | 79.42% | 36.59% | 2.46 |

These planning probabilities assume independent epoch retention with constant probability p and accurately delivered crossovers. Each group of four survives with probability p to the fourth power, with three opportunities per cell. Real losses may cluster by viewer, round or object. Report coverage and exclusions on the actual data alongside any effect estimate. [Exhaustive verification](verify_retained.py) checked all 4,096 binary retention patterns in a complete 12-epoch viewer–pair cell, plus absent-viewer and incorrect-position cases.
