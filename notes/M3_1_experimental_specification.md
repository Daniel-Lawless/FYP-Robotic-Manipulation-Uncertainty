# M3.1 experimental specification: the main stochastic development dataset

Status: specification of the development dataset contract and its configuration
`m3_dev_v1`. Implemented in `src/robot_uncertainty/stochastic/devplan.py` (planning) and
`devset.py` (assembly, validation, guarded loading), with execution through the existing
stochastic runner as stage `D`. Only a separately named diagnostic acceptance has been
executed. The main population has **not** been frozen or generated.

This document adds to the historical record. It does not replace it:
`FYP_Final_Proposal.md`, `M2_1_experimental_specification.md` and `M2_1_dataset_schema.md`
are unchanged and remain the record of what M2 assumed. The file layout and loader contract
are in `M3_1_dataset_schema.md`.

## 1. Purpose and scope

M3.1 defines the smallest production extension that turns the accepted stochastic execution
machinery (Option C perturbations, outcome rules 3, the Stage A/B runner) into a structured,
variable-clutter **development** dataset for relational models. The dataset supplies training,
validation and calibration examples.

Out of scope:

- the relational network, its features and its architecture;
- any formal evaluation population, its repeated-rollout budget, or the formal H1 analysis;
- main generation.

## 2. M2 assumptions that no longer apply

| M2 assumption | Status in M3.1 |
|---|---|
| Deterministic labels (one unperturbed execution per decision, `require_unperturbed`) | **Replaced.** A label is the outcome of one Option C stochastic execution of a nominal action. The label is a Bernoulli draw of the action's success probability under perturbation, not a deterministic fact about the scene. The deterministic dataset path (`robot_uncertainty.dataset`) keeps its guards unchanged and still refuses perturbed records; the development dataset is a separate schema. |
| Separation-band shift (in- vs out-of-distribution by target–distractor separation) | **Not used.** Splits are exchangeable draws from one broad population per count. No shift split is defined here. |
| Fixed one-distractor population | **Replaced** by the variable-clutter broad population with D ∈ {0, 1, 2, 3, 4} distractors and equal quotas per count. |
| Required `flat42` projection | **Not required.** Models receive the raw ragged decision observation plus the nominal action. Fixed-width projection, preprocessing and relational feature choice are left to the model milestone. The loader fits nothing. |

Unchanged from earlier work:

- the formal, physical-risk-matched H1 design;
- the exact decision observation (`PreActionObservation`);
- configuration B;
- the nominal top-grasp action family.

## 3. Configuration `m3_dev_v1`

| Item | Value |
|---|---|
| Study (seed namespace) | `m3_dev_v1` |
| Noise label | `s1_5mm_3deg` |
| Geometry entropy label | `robot_uncertainty/m3_dev_v1/geometry` (new namespace; no reuse of pilot geometry streams) |
| Root ids | `m3d1-d{D}-{index:07d}` |
| Population | `broad`, D = 0…4 |
| Admitted roots per count | 3,000: training 2,100, validation 450, calibration 450 |
| Frozen nested training subsets | first 525 ⊂ first 1,050 ⊂ all 2,100 training roots per count, by subset rank |
| Actions per root | the two existing explicit nominal top-grasp alternatives (`plan.nominal_actions`) |
| Stochastic executions per action | 1 (rollout 0) |
| Deterministic reference | none |
| Audits | 10 roots per (split, D) cell, both actions retained: 150 roots, 300 records |
| Repeats | 2 audit roots per cell, both actions re-executed: 30 roots, 60 executions, R4 reproduction required |
| Schedule | 15,000 roots, 30,000 primary attempts + 60 repeats = 30,060 units |
| Technical halt | units // 100 = 300 technical failures |
| Disk stop | 5 GiB free (`validate.MIN_FREE_BYTES`, unchanged) |

Technical attempts stay unlabelled, so **30,000 attempts do not guarantee 30,000 labels**.

### 3.1 Physical contract (unchanged; serialised into the plan)

The plan's `physical` object holds the complete resolved configuration, generated from the code
and verified as equal on every load. It is bound to the R3 compatibility id of each count (model
and controller) and to the execution identities of the run and records (sources, semantic
versions, configuration, dependencies and runtime). It contains:

- **Configuration B geometry:**
  - target 0.04 × 0.04 × 0.08 m and distractor 0.05 × 0.05 × 0.11 m, both with density 1000
    and friction (1.0, 0.005, 0.0001);
  - target region x ∈ [−0.10, 0.10], y ∈ [−0.20, 0.06];
  - enlarged distractor region x ∈ [−0.15, 0.25], y ∈ [−0.26, 0.25];
  - broad proposal box;
  - exact rotated-footprint goal exclusion 0.14 m around (0.0, 0.18);
  - minimum inter-object separation 5 mm.
- **Placement parameters**, carry clearance 0.13 m included.
- **Task fields.**
- **Observation schema** (`PreActionObservation`, exact model only).
- **Option C noise:**
  - law `option_c_truncated_gaussian_v1`, perturbation version 1;
  - σ_xy = 0.005 m, σ_yaw = radians(3);
  - truncation at 3σ;
  - seed key `(study, noise_label, root_id, "rollout=0")`; one draw per root, shared by both
    actions.
- **Outcome rules 3:**
  - bilateral finger–target contact and no external support;
  - grip-frame slip threshold 0.010 m (inclusive loss);
  - grasp reference at the end of closing, transport reference at the end of the grasp;
  - contact sampled at control-step endpoints;
  - carry and lower evaluated, release excluded.
- **HELD_RADIUS:** recorded with its diagnostic/continuation role only.
- **Evaluation id.**

No simulator, controller or outcome code changed in M3.1. `sim/`, `stochastic/plan.py` and
`stochastic/diagnostics.py` are byte-identical to the pre-M3.1 baseline (see the evidence
report). The two new modules are listed in `validate.RUNNER_SOURCES`, so the physical contract
hash of v3 records is unchanged by their addition.

## 4. Planning

### 4.1 Proposal and admission

- **Proposal distribution.** The accepted broad proposal distribution (`plan.propose`) is reused
  exactly. There are no geometric repairs, no outcome-conditioned selection and no resampling of
  perturbations.
- **Order of the walk.** For each count D, proposals are drawn in index order from the new
  geometry namespace and checked in this order:
  1. geometric validity (the proposal's own reasons);
  2. near-duplication against admitted roots of the same count;
  3. near-duplication against declared predecessor geometry of the same count;
  4. canonical admission.
- **Canonical admission.** Admission uses R3 `prepare_decision` on the canonical root: build,
  restore, observe. An `InadmissibleDecision` refusal is recorded and that proposal is skipped.
  For an admitted root, the planner:
  - stores the R3 snapshot;
  - stores the exact `PreActionObservation`, taken from the restored environment and checked
    against the snapshot witness;
  - derives the two nominal actions, and checks they equal the actions re-derived from the
    stored observation alone.
- **Bounds and accounting.** Proposals are bounded by `max_proposals` (200,000 per count for
  `m3_dev_v1`), and planning fails explicitly beyond the bound. Every rejection reason,
  near-duplicate (with its matched key) and inadmissible proposal is counted in `plan.json`
  (`accounting`, `exclusions`, `inadmissible`).
- **Freezing.** Roots are admitted before the plan is frozen. After freezing, restoration failure
  is fatal, and executed roots and committed technical outcomes are never replaced.

A simulator-free walk at full scale (no admission) needed 25,971 proposals for 15,000 roots
(D = 4 accepts 3,000 of 9,553). Internal near-duplicates are concentrated at D = 0, where the
layout is the target alone (61 internal, 3 predecessor near-duplicates). Admission is estimated
at about 0.2 s per root serially, so roughly 50 minutes for the main plan. That is an
extrapolation from the acceptance plan, not a measurement.

### 4.2 Near-duplicate exclusion

- **Predicate.** The existing `plan.near_duplicate` is used unchanged. It requires the same
  object count and the target matched to the target. Distractors are matched by optimal
  assignment, so the test is insensitive to permutation and naming. Every matched pose must be
  within 2 mm and 2° (yaw modulo π/2).
- **Scope.** A new root is checked against all earlier admitted roots of the same count, whatever
  their eventual split, and against the declared predecessor geometry. Predecessors are
  declared by name, format and sha256 in the spec, including planned reserve slots:
  - `stoch_pilot_v1` (stochastic plan);
  - `m2_pilot_v1`, `m2_dev1_v1` and `m2_dev2_v1` (M2 `roots_planned.jsonl`, reserves included);
  - `clutter_geometry_v3` and `clutter_feasibility_v2` (probe plans, accepted rows).
- **Historical exclusion uses planned geometry only.** It never decodes, relabels or
  re-evaluates v2 records under v3.
- **Exact-preserving index.** `GeometryIndex` buckets rows by (count, ⌊x/4 mm⌋, ⌊y/4 mm⌋) of the
  target and searches the 3 × 3 neighbourhood. The cell (4 mm) exceeds the 2 mm tolerance, so
  any match is inside the neighbourhood. Candidates are tested with the exact predicate in
  insertion order, so the index returns exactly what the exhaustive scan (`exhaustive_find`)
  returns. This is tested on random and boundary layouts. No approximate nearest-neighbour
  search is used.

### 4.3 Splits, subsets, audits and repeats

All selections are computed before any outcome exists. They read only identifiers, and are
salted by study and purpose (`plan.selection_hash`):

- **Family.** The family is the root: there is one canonical decision per family, and
  `family_id = root_id`.
- **Splits.** Within each count, families are ranked by `selection_hash("split", family_id)`.
  Ranks 0–2,099 are training, 2,100–2,549 validation and 2,550–2,999 calibration. Quotas are
  therefore exact, and a family belongs to exactly one split.
- **Training subsets.** Training families are ranked by
  `selection_hash("training-subset", family_id)`. Rank < n defines the n-root subset, so the
  subsets are nested and frozen. A family never moves after the plan is frozen.
- **Audits and repeats.** Within each (split, D) cell, the first 10 roots by
  `selection_hash("audit", root_id)` are audits. The first 2 audits by
  `selection_hash("repeat", root_id)` are repeats.

### 4.4 Perturbations and paired common random numbers

- **Seed key.** Each root has one Option C draw with seed key
  `("m3_dev_v1", "s1_5mm_3deg", root_id, "rollout=0")`. The key holds no action slot, so both
  actions see the identical perturbation (paired common random numbers).
- **Independent restoration.** Each action independently restores the same canonical snapshot.
- **Recorded draw.** The complete reconstructible draw (seed key, perturbation id and offsets) is
  stored in the plan. The runner recomputes it and refuses any mismatch.
- **Repeats.** Repeats use the same key and state, in reversed action order.

## 5. Information boundary

- **Predictor inputs.** Inputs are only the stored decision observation and the nominal action.
  The observation is object roles, positions, yaws, sizes and placed flags, the per-root
  robot/goal/task fields, and the action's closing heading and target object index.
- **Never inputs.** None of the following is a model input: perturbations, seeds, ids, split,
  population, action slot, baseline designation, subset rank, object names, trajectories or any
  post-action information.
- **Where the rest goes.** Labels and the labelled mask are a separate loader output. All other
  information is metadata.
- **D = 0.** A scene with no distractors is valid, with one object row.
- **Batching.** Batches pad objects to the batch maximum and return an explicit object mask.
- **No preprocessing.** No fixed-width projection and no fitted preprocessing are provided.

## 6. Execution

- **Stage D.** The development plan carries its own stage definition. Each root runs rollouts
  [0, 1] with no reference. An audit root retains its rollout-0 record, and repeats run in order
  [1, 0]. The runner itself is shared with Stages A and B:
  - durable attempt-level commits, locking and interruption recovery;
  - retention of technical and partial records;
  - fatal stops, source-change detection and bounded workers;
  - R4 repeat resolution;
  - retention of anomalies (capped).
- **Technical-halt threshold.** Bound to the schedule as units // 100.
- **Stage D preflight** (additional). Before any dispatch:
  - the current implementation id must equal the run's;
  - a scientific run must have a clean committed identity and `OMP_NUM_THREADS`,
    `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` set to 1.
- **Who may create scientific runs.** A scientific stage-D run can only be created for the
  `m3_dev_v1` study. Diagnostic studies, the acceptance among them, run only in diagnostic mode,
  and the training loader refuses their bundles.
- **Deterministic guards.** The deterministic dataset guards are unchanged. There is no
  `allow_stochastic` path.

## 7. Assembly, validation and loading

- **Assembly.** Assembly is allowed only after a complete, unstopped run whose aggregate
  validates. The checks are:
  - exact schedule identities and every attempt accounted for;
  - all repeats approved;
  - one physical contract;
  - every executed snapshot and action aligned with the plan;
  - each retained record's snapshot witness matched against the stored observation.
- **Rows the bundle keeps.**
  - Technical rows keep a null label and `labelled = False`.
  - A valid example from an incomplete pair is kept.
  - Repeats are reported separately and are never training labels.
- **Finalisation.** The bundle is immutable and finalised atomically: manifest plus marker,
  read-only files, and a rename from a staging directory.
- **Validation.**
  - `check_bundle` validates the bundle on its own: inventory, hashes and semantics.
  - `validate_bundle` re-derives the bundle byte for byte from its plan and run.
- **Loading.** The guarded loader validates once per call, writes nothing, fits nothing, and
  refuses diagnostic bundles for training.

## 8. Departures and decisions to note

These departures affect the scientific distribution, identity contract, information boundary
or failure handling:

1. **σ_yaw = `math.radians(3.0)`.** This is 0.05235987755982989, one ulp from `math.pi/60`. It is
   the accepted pilot's value, kept bit for bit (`plan.STUDY.sigma_yaw`).
2. **Family = root.** No two roots share a family, because each root is one canonical decision.
3. **D = 0 near-duplicates.** These compare the target pose only (no distractors exist). They are
   therefore more frequent: 61 internal rejections at full scale.
4. **Proposal bound.** The acceptance configuration uses a smaller proposal bound (5,000).
   `m3_dev_v1` uses the accepted 200,000.
5. **Repeat discrepancies are fatal.** Assembly requires every repeat to be approved (R4
   reproduction), so an unresolved or disagreeing repeat blocks finalisation instead of being
   reported in the bundle. A disagreement is already fatal in the runner.
6. **Witness alignment scope.** The witness check against the stored observation is done
   directly on retained records, because only they keep their snapshot bytes. Every other record
   is bound through the snapshot id chain. The runner verifies the record's snapshot id against
   the plan's at execution time, and assembly checks the summary's snapshot id and the shared
   perturbation and seed key. Admission had already checked the planned snapshot's witness
   against the stored observation.
7. **Serial planning.** Admission (R3 builds) runs in one process. Execution remains bounded
   multi-worker.
8. **New runner modules.** `devplan` and `devset` are runner sources (`RUNNER_SOURCES`), not
   physical-contract sources. Changing them changes the implementation id, which the stage-D
   preflight refuses mid-run, but not the physical contract.
9. **Acceptance repeat placement.** The acceptance configuration places repeats in the
   validation split only (one per D). `m3_dev_v1` places 2 per (split, D) cell as specified.
10. **Baseline designation.** In every acceptance root, `is_baseline` falls on action slot 1. It
    follows the existing `nominal_actions` definition. It is metadata, never an input.

## 9. Authorisation boundary

Owner authorisation is required for each of the following:

- committing the implementation;
- freezing the main `m3_dev_v1` population (`dev-plan` with the declared predecessor files from
  a clean commit);
- launching main generation;
- accessing formal data;
- training models.

Formal evaluation populations and repeated-rollout budgets remain unspecified here by design.
