# Goal-start restoration and cell provenance

**Superseded history.** The accepted v6e dataset, limits and rebuild command are documented in the [Stage 2b report](STAGE-2B.md).

The held base contains **24,471 training rows and 1,354 validation rows**. All 2,482 original v6-goal rows are present in full, including 1,177 one-turn stops. Whole-row equality covers the original assistant text, Python, user observations and metadata. The wrist-directed recovery stage remains the training gate. [Training rows](../../../../runs/frontier-astra/v6c/executed/train.jsonl.xz) · [Validation rows](../../../../runs/frontier-astra/v6c/executed/validation.jsonl.xz)

## Finding E

I changed programs in the previous candidate without executing them. The replacement five-image-unit limit and 15 mm height allowance were my choices. Neither was derived from the task tolerance and a scale measured in that scene. All 563 training and 33 validation goal rewrites were terminal cells, so their SFT rows had no subsequent observation. The failure branch in those replacements had no measured pass rate. The held base restores the teacher’s actual programs.

Across *all* sources, the previous candidate had 2,679 changed training cells in 2,002 rows and 178 changed validation cells in 137 rows. Among them, 725 training and 42 validation cells had subsequent feedback inherited from the original execution. The recorded output selected the corrective branch, and the original and rewritten programs have the same syntax tree on that path. The other 1,954 and 136 were terminal in the delivered SFT transcript. None of the changed programs was replayed. The changes comprised 1,993/139 carry guard additions, 563/33 goal replacements and 123/6 placement-stop edits, in train/validation order. All 46+70 training and 2+4 validation bottle starts had original code throughout. Their edits concerned the reset prose. [Previous candidate provenance](../../../../runs/frontier-astra/v6c/revised/provenance.json)

Each entry below gives **training / validation** counts. A pair consists of a retained source cell followed by its recorded observation. For every stage in the held base, every available pair matches the original. The terminal SFT assistant target has no subsequent observation in the row. The exporter uses the recorded policy output, validates the replay cell against the native input cell and returns the recorded next observation. [Exporter](../../../../packages/abc-rl/src/abc_rl/adapters/sft_abc_code.py) · [Per-stage byte audit](../../../../runs/frontier-astra/v6c/executed/provenance.json)

| Source | Previous changed cells | Previous changed cells with inherited result | Held base changed cells | Held base original cells | Matched action/feedback pairs | Held base prefix rows |
|---|---:|---:|---:|---:|---:|---:|
| v6-goal | 563 / 33 | 0 / 0 | 0 / 0 | 4,279 / 232 | 1,929 / 100 | 0 / 0 |
| v6-scratch | 629 / 32 | 227 / 9 | 0 / 0 | 21,571 / 1,030 | 18,292 / 877 | 408 / 23 |
| v6b-reach | 0 / 0 | 0 / 0 | 0 / 0 | 18,964 / 1,008 | 16,098 / 855 | 0 / 0 |
| v6-student | 52 / 3 | 25 / 1 | 0 / 0 | 8,340 / 400 | 6,632 / 316 | 28 / 2 |
| v6-bottle | 0 / 0 | 0 / 0 | 0 / 0 | 366 / 17 | 320 / 15 | 0 / 0 |
| v6b-v5 | 123 / 6 | 37 / 1 | 0 / 0 | 970 / 48 | 814 / 40 | 92 / 5 |
| v7-scratch | 812 / 70 | 261 / 23 | 0 / 0 | 29,454 / 1,836 | 25,820 / 1,604 | 568 / 48 |
| v7-student | 500 / 34 | 175 / 8 | 0 / 0 | 12,173 / 723 | 10,376 / 611 | 343 / 26 |
| v7-bottle | 0 / 0 | 0 / 0 | 0 / 0 | 666 / 39 | 596 / 35 | 0 / 0 |
| gwarm (perception answers) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| **Total** | **2,679 / 178** | **725 / 42** | **0 / 0** | **96,783 / 5,333** | **80,877 / 4,453** | **1,439 / 104** |

Where the *original* carry code could claim a hold without checking the live finger gap, the row ends before the first such cell. The same rule applies to the original v5 placement programs that could release and immediately declare the object placed and clear. Every such prefix is marked incomplete and excluded from success counts. This preserves the recorded evidence up to that point and costs 2,170/146 source cells. Clean stop trajectories are kept whole. In 3,250/174 complete trajectories, the only assistant-text change is removal of the hidden displacement from the restored-start description. Another 371/28 prefixes contain the same prose edit. All 8,565/474 perception answers match their source. [Build dispositions](../../../../runs/frontier-astra/v6c/executed/build.json)

## Known priors

The original v6-goal program uses a fixed workspace-centre camera scale. In `grab_from_clutter.reach-s4339-strong-hold1056-teach-t01`, the reset image is followed by this code in the first cell.

```python
S = np.array([[0.0, -670.0], [-780.0, 0.0]])  # image units per metre, table scale
```

The call `np.linalg.solve(S, np.subtract(tgt_uv, pix[0]))` converts the displacement between target (585,586) and gripper (585,582) into a metric error. The guard compares that error and the live tool height with its stop tolerances. The teacher supplies the same prior before any per-episode motion. All 2,482 source rows contain the literal at reset, and together they use it across 4,511 gates. The scan found zero other source groups with that literal, including the excluded trajectory stage and the three raw v7 stages. The other eleven nested numeric literals in v6-traj were lists of image coordinate pairs. [Teacher definition and comment](../../../../packages/abc-rl/src/abc_rl/teacher/policy.py#L77) · [Cross-source matrix scan](../../../../runs/frontier-astra/v6c/executed/matrix-audit.json)

The archival audit reconstructs the perturbed top camera from each native record and differentiates its projection at the pickup target. All 4,511 pairs of projected gripper and target coordinates round to the recorded image readings. Applying the original matrix reproduces every executed branch. The following scales give image-grid units per centimetre of workspace displacement along each axis, weighted once per episode. The nominal gains are 7.80 for X and 6.70 for Y.

| Perturbation | Episodes | X 5th / median / 95th percentile | Y 5th / median / 95th percentile |
|---|---:|---:|---:|
| Mild | 1,260 | 6.89 / 7.71 / 9.33 | 6.08 / 6.60 / 7.40 |
| Strong | 1,222 | 6.72 / 7.74 / 9.49 | 5.88 / 6.67 / 7.63 |

The camera prior changes an initial decision in **8/2,482 rows (0.32%)**. Including later decisions observed in those same records, **109/2,482 rows (4.39%)** differ at least once. The comparison changes only the camera matrix. Both alternatives below preserve each original cell’s XY tolerance and vertical band.

| Difference from the executed teacher decision | Mild | Strong |
|---|---:|---:|
| Local camera map, rows with a different reset decision | 4 / 1,260 | 4 / 1,222 |
| Local camera map, rows with any different decision | 52 / 1,260 (4.13%) | 57 / 1,222 (4.66%) |
| Local camera map, individual gates differing | 54 / 2,245 | 58 / 2,266 |
| Of those gates, prior said stop and local map said correct | 32 | 36 |
| True 3D positions, rows with any different decision | 77 / 1,260 (6.11%) | 82 / 1,222 (6.71%) |
| True 3D positions, individual gates differing | 83 / 2,245 | 92 / 2,266 |

The lead accepted the executed base at `e5cff94c` with this camera prior. Goal regeneration is deferred until after training starts, if time remains. The next integration uses the teacher’s recorded wrist-recovery and full-family stages.

The local camera comparison retains the same rounded image observations and estimated height. The 3D comparison also removes projection effects from differing gripper/target heights and uses the true target height. At the 2,482 recorded stops, the native task evaluator already passed in 2,481 states. It also already passed in 610 of 2,029 states where the original policy continued. Its reach criterion is looser than the teacher’s own stop gate. These are decisions at recorded states. A changed decision could produce a different later trajectory, whose outcome is unmeasured. [Per-perturbation scales and decision confusion counts](../../../../runs/frontier-astra/v6c/goal-audit/goal-calibration.json)

## Height supervision

The prose describing an estimated object top encodes a rounded simulator label. Every one of the 15,904 training and 880 validation height labels equals the source reset height rounded to the nearest 5 mm and floored at 10 mm. The verbal estimates all agree with their code literals. Two further training episodes contain no pickup-height label. Absolute error against the full-precision top height, in millimetres, was 0.878 mean, 0.704 median, 2.260 at the 95th percentile and 4.324 maximum for training. Validation was 0.825, 0.639, 2.206 and 3.177 respectively. The 10 mm floor explains all 84 training and 3 validation errors above 2.5 mm. The raw heights are used only for the offline audit. [Per-stage height audit](../../../../runs/frontier-astra/v6c/executed/height-audit.json)

## Coverage, recovery and stopping

| Full-task training family | Complete settled passes | Complete failures | Incomplete prefixes |
|---|---:|---:|---:|
| Put-relative | 357 | 65 | 86 |
| Grab-from-clutter | 102 | 11 | 6 |
| Bottle placement, last-bottle starts | 76 | 6 | 0 |
| Bottle throw, last-bottle starts | 30 | 4 | 0 |
| Handover | 0 | 0 | 0 |

The 1,134 backwards-solved v6-traj rows remain excluded. The [previous source accounting](REVIEW-2.md) applies to the other source groups, with all v6-goal rows reinstated and the prefix counts updated above. The perception share is 8,565/24,471 training rows and 474/1,354 validation rows (35.00% and 35.01%). There are no authentic Astra action rows in this base.

| Executed event | Train | Validation |
|---|---:|---:|
| Episodes with an empty close | 290 | 15 |
| Episodes with a negative pre-close wrist reading | 61 | 2 |
| Episodes with either miss | 340 | 17 |
| Either miss followed by a fresh pickup reading | 84 | 2 |
| Either miss followed by a raised fresh reading and settled success | 11 | 0 |
| Grasp-related episodes with fresh pickup readings after turn two | 865 / 7,886 | 48 / 465 |
| Negative pre-close wrist decisions | 177 / 5,985 (2.96%) | 6 / 362 (1.66%) |
| Negative wrist, raised fresh reading and settled success | 2 | 0 |
| Immediate wrist-measured lateral correction | 0 | 0 |

The two successful wrist recoveries share a seed. No full-task episode demonstrates the strict recovery sequence. Truncating the unsupported carry-stop cells removes two complete recovery examples from the previous count of 13. [Event definitions and results](../../../../runs/frontier-astra/v6c/executed/recovery.json)

## Standing checks and reproduction

| Check | Train | Validation |
|---|---:|---:|
| Rows with absolute first XYZ or a known backward-solved probe | 0 | 0 |
| Rows claiming an injected lateral correction | 0 | 0 |
| Rows with assertions, a premature alignment verdict or a missing correction branch | 0 | 0 |
| Error checks with both branches | 46,204 | 2,498 |
| Holding-claim sites with a live width check | 5,493 | 311 |
| Holding-claim sites lacking that check | 0 | 0 |
| Episodes with a wrist frame / action episodes | 5,501 / 15,906 | 348 / 880 |
| Wrist frames | 16,600 | 1,001 |
| Assistant label spans | 105,348 | 5,807 |
| Maximum actual Gemma input tokens | 24,564 | 24,206 |

Every row has the unaided contract-v3 system prompt. The content audit found zero visible turn budgets, forbidden seeds or overlap in seed, row ID, episode ID or image path between splits. The image inventory resolved all 158,552 references. The tokenizer and label check covers every row. The production pixel collator also checks one complete training example from each source against the token and label arrays. [Content](../../../../runs/frontier-astra/v6c/executed/content-audit.json) · [Image inventory and header checks](../../../../runs/frontier-astra/v6c/executed/image-audit.json) · [Runtime lengths and labels](../../../../runs/frontier-astra/v6c/executed/labels.json)

From `abc-halo/`, run `bash experiments/frontier/astra/v6c/executed.sh`. The script uses the pinned review-2 split pair, its original source recordings and the local training tokenizer. It builds the rows, checks provenance and runs the data audits, including the goal-camera diagnostic. That diagnostic uses read-only access to the archived native v6-goal records or its existing local cache. Training must use the explicit split pair and image roots as described in the [base README](README.md).

| Split | Compressed SHA-256 |
|---|---|
| Train | `3e2d64ef6ec47849b1c24d54559abe1cfe07f4a04d0c8239acf34c646597c721` |
| Validation | `e783eec40f62ec395576a8d410617b28a20dfae53347e6e70606a5423e51ed7e` |
