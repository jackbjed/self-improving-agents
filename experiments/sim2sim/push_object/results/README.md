# Object pushing: result data and table scripts

The numerical records behind the object-pushing results of the report (Sections 4.2-4.4 and Appendices
D, F and G), reduced to four CSV files, and a script that regenerates the tables and the paired
statistics from them. [The report's tables](#the-reports-tables) maps the script's output to the report.

All results are simulation to simulation. The programs practise and plan in MuJoCo worlds and are
judged in ManiSkill 3 (two ARX X5 arms push a letter-shaped object onto a matching region within
100 s of robot time). They perceive through RGB-D images with noise-free depth and known camera
calibration, and SAM3 segmentation. Oracle-MPC replaces a program's own MuJoCo world by a
privileged copy of the ManiSkill target. Nothing here was run on a physical robot.

## Files

| File | Content |
|---|---|
| `data/episodes.csv` | one row per evaluation episode (4,740) |
| `data/sessions.csv` | one row per evaluated program and its development session (17) |
| `data/decisions.csv` | the 635 planning decisions of the counterfactual analysis (prediction error and ranking) |
| `data/excluded_attempts.csv` | 66 attempts that were set aside and enter no result |
| `push_object_tables.py` | prints the tables (Markdown) |

The files were reduced from the full experiment records, which are not public.

## What the data cover

`episodes.csv` holds every episode of the completed evaluations of the 17 evaluated programs, none left out: the
primary evaluations on the 90 held-out scenes of each protocol with all their variants, the stress test, the pinned
ablation on both, and the counterfactual re-runs behind the prediction diagnostics. No episode of these evaluations
ended in a harness failure. The two episodes the harness stopped at their wall-clock limit before a verdict are kept
and counted as failures (`wall_clock_stop`).

Attempts set aside during the experiments are listed in `excluded_attempts.csv` and enter no count: four
standard-protocol sessions whose first launch failed in the harness (each was run again, its name ending in `r`);
episodes of evaluations stopped during a GPU out-of-memory incident or with a stopped batch (those evaluations were
started again, and the reported runs cover every scene); and episodes moved aside after a harness error and run
again in place, whose new run is the one in `episodes.csv`. Each row quotes the reason recorded when the attempt was set aside. Smoke tests and pipeline checks
on development scenes are not listed: none of them ran a held-out episode of a reported program and variant.

Two additions were made after the first release (`v1.0`, 2026-12-10) and published on 2026-12-11; both are post hoc.

The standard protocol's C session, `C_1` (condition `C`: practice in the unchanged standard starting world), was
launched after the original standard results had been seen, with the same code, caps ($80, 10 h) and evaluator as the
other standard sessions, and its final program was evaluated on the same 90 primary and 50 stress scenes (140 rows in
`episodes.csv`, one in `sessions.csv`). In its first primary pass 34 episodes failed in the harness (GPU memory and device
errors: too many episodes at once on a shared GPU); they were moved aside and run again in place with fewer at once (34
rows in `excluded_attempts.csv`).
Sessions are identified by protocol and name: the standard `C_1` and the high-precision `C_1` are different sessions.

The high-precision Oracle-MPC runs
of the two EVO-MPC sessions (`oracle`, `EVO_MPC_1` and `EVO_MPC_2`) first covered the 30 `test_id` scenes. The other
60 primary scenes (`ood_dynamics`, `ood_geometry`, `ood_combinations`) were run after those 30-scene results had been
seen, with the same frozen programs and worlds, oracle code, budgets and scoring; the 30 earlier episodes are kept
unchanged (120 rows added, none changed). The two new runs ran at the same time, under a higher machine load than the
earlier ones, which ran one session at a time; their wall times are not directly comparable.

## Regenerating the tables

```
.venv/bin/python -I experiments/sim2sim/push_object/results/push_object_tables.py
.venv/bin/python -m pytest tests/sim2sim/test_push_object_results.py   # the statistics, scoring rules and counts
```

The script needs only Python 3.11 with numpy and scipy (the repository's `.venv` has both).

It prints the tables listed below, each under a descriptive heading, the paired comparisons within
programs, and the world-model budget overruns with the results under strict scoring. The intervals of
the prediction-error tables come from 2,000 resamples of whole scenes (`--seed`, `--resamples`); their
ends vary by a few hundredths between seeds.

### The report's tables

Elsewhere the repository names the object-pushing tables by title; this is their one mapping to the
report's numbers.

| Report | The script's heading |
|---|---|
| Table 1, object-pushing success on primary and hard scenes | "Success on primary scenes" and "Success on hard scenes (stress test)" |
| Table 5, object-pushing success rates by evaluation distribution | "Success rates by evaluation distribution (%)" |
| Table 6, inference-time ablations | "Inference-time ablations (successes of 90)" |
| Table 7, prediction error and ranking on matched decision states | "Prediction error and ranking on matched decision states", one per protocol |
| Table 8, high-precision object-pushing costs | "High-precision costs" |
| The paired tests of Sections 4.3 and 4.4, including the 90-scene high-precision Oracle-MPC comparisons | "Paired comparisons within programs (same scenes)" |
| The budget overruns of Appendix G | "World-model budget overruns" and the two "Strict scoring" tables |
| Supplementary, not in the report | "Supplementary: standard-protocol costs"; "Supplementary: agreement between original and diagnostic reruns" (its `counterfactual` rows are the reruns' agreement that the report states with Table 7 and in Appendix F) |

The report's Table 4 (development conditions) and Figures 3, 10 and 11 are not printed by the script.

Conventions. Success is the judge's verdict at the protocol's coverage threshold. An episode that the
harness stopped at its 1,500 s wall-clock limit before a verdict counts as a failure (two stress-test
episodes). A count is shown only when the run covers all scenes of its evaluation. High-precision
rates are means of the two session rates. Paired comparisons use the scenes common to both runs:
exact two-sided McNemar tests on the discordant scenes; robot- and wall-time differences are medians
of the per-scene differences (variant minus reference) over the scenes both runs solved, with
two-sided Wilcoxon signed-rank tests (scipy defaults, zero differences dropped). All tests are
exploratory and uncorrected. Strict scoring counts a success as a failure when the episode's charged
world-model computing exceeded the 600 s budget.

## Terms

- **Protocols**: `standard` (90 % coverage, five submissions on five development scenes) and
  `high_precision` (95 %, three submissions). They have different starting programs, practice worlds
  and primary scenes.
- **Conditions**: `A` the shared zero-shot starting program; `B` target feedback only; `C` a fixed
  practice world (the standard protocol's C session was added later, see above); `EVO` an editable practice world; `EVO-MPC` adds simulated
  planning, with the simulator's physical parameters fixed within an episode; `Ada-EVO-MPC` may also
  update them during execution. Sessions: one per condition in the standard protocol (names ending in `r` are re-runs of a
  first launch that failed in the harness, see `excluded_attempts.csv`), two at high precision.
- **Evaluations**: `primary`, the 90 held-out scenes (splits `test_id` 30, `ood_dynamics`,
  `ood_geometry` and `ood_combinations` 20 each); `stress`, the exploratory 50-scene stress test
  (`hard` 30, `hard_ext` 20; the same scenes in both protocols), introduced after the standard
  experiment began and never used in development; `pinned` and `stress_pinned`, the Ada-EVO-MPC
  `final` program on the same scenes with its parameter updates removed. In the standard protocol this
  keeps the initial friction and mass, removes the identification replays and the analytical
  corrections derived from the fitted parameters ("without online identification"). At high precision
  the friction and mass sent to the simulator are held at their initial values, while identification
  still runs and geometric entries still change ("without friction and mass updates").
- **Variants** of a frozen program: `final`, with its own final world; `disabled`, without
  simulation (the program's analytical fallback; for Ada-EVO-MPC also without replay identification);
  `init`, with the shared initial world instead of its own (standard MPC programs; that world lacks
  their reconstruction function, so no rollout was made and the results equal `disabled`); `locked`,
  with the framework's dynamics lock, which refuses changes to the simulated physical parameters after
  the first build; `oracle` (Oracle-MPC) and `oracle_locked`, the simulation requests answered by the
  privileged target copy, whose computing is not charged to the budget (high precision: `oracle`
  only, for the two EVO-MPC sessions; their 60 out-of-distribution scenes were added post hoc, see
  above); `shadow` and `shadow_locked`, diagnostic re-runs in which the program's own world answers
  and the oracle is also queried inside each call, its answers unused;
  `counterfactual`, a shadow re-run of `final` that recorded the decision states for the prediction
  diagnostics (standard: `test_id` and `ood_dynamics`; high precision: session 1, `test_id`).

## Columns

`episodes.csv`

| Column | Meaning |
|---|---|
| `protocol`, `evaluation`, `split`, `condition`, `session`, `variant` | as above |
| `scene` | `split/ep_NN`; the same scene for every program and variant of a protocol |
| `success` | 1 if the judge's verdict was success |
| `wall_clock_stop` | 1 if the harness stopped the episode before a verdict (counted as a failure) |
| `robot_s` | target robot time used, s (limit 100) |
| `wall_s` | wall-clock time of the episode, s (a shared workstation under varying load) |
| `final_coverage` | judged coverage of the goal region at the end |
| `wm_simulate_calls` | simulation calls of the program |
| `wm_rollouts` | simulated actions, identification replays included |
| `wm_replays` | re-simulations of executed actions under candidate parameters |
| `wm_sim_s` | simulated time, s |
| `wm_wall_s` | world-model computing charged to the 600 s budget, s |
| `oracle_wall_s` | oracle computing, not charged (oracle, shadow and counterfactual runs), s |
| `budget_overrun` | 1 if `wm_wall_s` exceeded 600 s (the budget is checked when a call starts) |
| `stress_group` | `turn`, `relay`, `tight`, `distractors`, `obstacles` or `combined` (stress scenes) |
| `command_digest` | SHA-256 prefix of the ordered robot commands with their arguments |
| `candidate_digest` | SHA-256 prefix of the ordered candidate counts of the simulation calls |

The world-model columns are empty when the episode had no world model (programs without one,
`disabled`) and for the two wall-clock stops. The digests serve the supplementary agreement counts
between original and diagnostic reruns.

`sessions.csv`: `protocol`, `condition`, `session`; `cost_usd`, the API-equivalent cost of the
development session's model use; `practice_episodes` and `world_check_episodes`, simulator episodes
of practice and of checks of the agent's own world; `dev_wall_s`, the session's duration;
`target_submissions` and `target_episodes` used; `program_sha256`, SHA-256 prefix of the evaluated
program (equal to the one recorded in every episode). The development columns are empty for `A`,
which was not developed.

`decisions.csv`: `protocol`, `session`, `scene`, `decision` (index within the episode), `candidates`
compared, and `pose_informative` / `coverage_informative` (1 if the oracle's outcomes differ between
the candidates). Each metric has an `_initial` and a `_fitted` column, from the same decision state and
candidates re-simulated with the initial and with the identified parameters: `translation_mm` and
`rotation_deg`, median prediction error against the oracle over the candidates; `*_rank`, Spearman
correlation between predicted and oracle objective; `*_top1`, 1 if the model's best candidate is best
under the oracle; `position_regret_mm`, `pose_regret` (tolerance units) and `coverage_regret`
(coverage share), the oracle's objective of its best candidate minus that of the model's choice. An
empty rank correlation is undefined (equal oracle outcomes).

`excluded_attempts.csv`: `level` (`session` or `episode`), its `outcome` (`not evaluated`, `success`,
`failure` or `no result`), the `cost_usd` of a session, what `replaced_by` it, and the `reason` quoted
verbatim from the record written when it was set aside.

## Not included

Episode logs, world-model logs, images, videos, trajectories, session transcripts and agent notes
(the evaluated programs, their worlds and the scene files are in `../programs` and `../scenes`).
Results that need these records are not regenerated here,
for example the friction-estimate correlations, the pushes and failures after the first 90 % coverage
estimate (the dashed curves of the report's Figure 3) and the trust-gate counts.
