# M3.1 dataset schema: `stochastic_relational_dataset/v1`

This is the companion to `M3_1_experimental_specification.md`. The M2 schema
(`M2_1_dataset_schema.md`, `robot_uncertainty.dataset`) is unchanged and separate. It remains
deterministic-only and refuses perturbed records.

There are three directories, each with its own role:

| Directory | Producer | Role |
|---|---|---|
| plan | `python -m robot_uncertainty.stochastic dev-plan` | frozen, admitted canonical roots, observations, actions, selections and the stage-D schedule |
| run | `run --stage D` / `resume` (the shared stochastic runner) | durable attempt-level evidence: shards, records, retained replays and stop records |
| bundle | `dev-assemble` | immutable dataset tables that reference the run's replays by path and hash (never copied) |

## 1. Plan directory

Every file in the plan directory is read-only (chmod 444) and listed in `SHA256SUMS`.

| File | Contents |
|---|---|
| `plan.json` | canonical JSON (see below) |
| `observations.npz` | ragged `PreActionObservation` arrays for all roots, in plan order (`dataset.storage._ragged` layout: `root_id`, `object_offset`, object arrays, per-root arrays) |
| `snapshots/<root_id>.snapshot` | R3 canonical snapshot of each admitted root |
| `predecessor_geometry.json` | the declared predecessor layouts (name, format, sha256, rows) |
| `planning_meta.json` | timings, command and identity status (outside the plan hash) |

`plan.json` keys:

- **Plan metadata:**
  - `plan_kind` (`stochastic_development_dataset`), `dev_plan_version` and `schema`;
  - `spec` (the `DevSpec`) and `physical` (the resolved physical configuration);
  - `compatibility_ids` (per count) and `evaluation_id`;
  - `predecessors` and `predecessor_geometry_sha256`;
  - `observations {file, sha256}`.
- **`roots`** (plan order: count, then proposal index). Each root has:
  - identity: `root_id`, `family_id`, `scene_id`, `count`, `component`, `index`, `position`;
  - geometry: `layout`, `proposal` and `geometry`;
  - `snapshot {file, sha256, bytes, snapshot_id, state_id, compatibility_id}`;
  - `observed {hand_half_extent}` and `observation {row, digest}`;
  - `actions[2]`, each with `slot`, `action_id`, `closing_heading`, `executed_heading`,
    `wrist_turn`, `c_grasp_mm` and `is_baseline`;
  - selections: `split`, `split_rank`, `subset_rank`, `audit` and `repeat`;
  - `perturbations[1]`, holding `seed_key`, `perturbation_id`, `dx`, `dy` and `dyaw`.
- **`inadmissible`, `exclusions` and `accounting`:** every refused and excluded proposal, with
  reason and match.
- **`stage`:** the stage-D definition (per-root rollouts, audits and repeats). The run's schedule
  is derived from it.

`dev-verify-plan --plan DIR [--rebuild N]` re-derives the proposal walk, selections, schedule,
observation rows and actions, and checks every hash. With `--rebuild N`, it also re-admits N
roots in R3 and requires byte-identical snapshots, observations and actions.

## 2. Run directory

The run directory is the existing stochastic runner layout (`run.json`, `shards/<root_id>/`,
`attempts/`, `INFLIGHT.json`, `COMPLETE.json`, `replays/`, `technical/`, `progress.jsonl`,
`interruptions.jsonl` and the `LOCK`/`OWNER` files, plus `FATAL.json`/`HALTED.json` on a
stop).

Units:

- primary: `<root_id>/r00/a<slot>`;
- repeat: `<root_id>/rep00/a<slot>`.

`run.json` binds `stage: "D"`, the plan sha, the `schedule_sha256` of the exact unit list, the
unit count, the mode, the implementation id and the stop conditions (`technical_halt`
= units // 100, `min_free_bytes`).

## 3. Bundle directory

The bundle holds exactly the files below, and nothing else is allowed:

| File | Format | Rows / contents |
|---|---|---|
| `bindings.json` | JSON | the bundle's bindings (see §3.1) |
| `roots.jsonl` | JSONL | one per root, in plan order |
| `observations.npz` | NPZ | the plan's observation file, byte for byte |
| `examples.jsonl` | JSONL | one per (root, action), ordered by root then slot |
| `outcomes.jsonl` | JSONL | aligned 1:1 with `examples.jsonl` |
| `diagnostics.jsonl` | JSONL | aligned 1:1 with `examples.jsonl` |
| `repeats.jsonl` | JSONL | one per repeat execution (never a label) |
| `identities.jsonl` | JSONL | distinct execution identities, serialised |
| `accounting.json` | JSON | planning and execution accounting |
| `MANIFEST.json` | JSON | `{schema, files: {name: sha256}}` |
| `FINALISED.json` | JSON | `{schema, manifest_sha256}`, written last |

The bundle's files are read-only, the directory is created by an atomic rename, and the bundle
must be outside both the plan and the run.

### 3.1 `bindings.json`

- **Schema:** `schema` and `diagnostic`.
- **Plan:**
  - `study`, `spec`, `plan_sha256` and `dev_plan_version`;
  - `physical_configuration` and its sha256;
  - `compatibility_ids` and `predecessors`;
  - the observations, stage and schedule hashes, and `units`.
- **Run:** `run_id`, `run_mode`, `implementation_id`, `identity_statuses`,
  `physical_contract_sha256`, `semantic_versions` (outcome rules 3), and the aggregate and
  executions hashes.

### 3.2 `roots.jsonl`

Each row has:

- identity: `root_id`, `family_id`, `scene_id`, `count`, `population`, `proposal_index` and
  `position`;
- selections: `split`, `split_rank`, `subset_rank`, `audit` and `repeat`;
- observation: `observation_row`, `observation_digest` and `hand_half_extent`;
- `snapshot` (the plan's association);
- `perturbation` (the planned draw).

### 3.3 `examples.jsonl`

Each row has:

- associations: `example_id` (`<root_id>/a<slot>`), `root_id`, `slot` and `unit_id`;
- the nominal action: `target`, `approach` (`top`), `closing_heading`, `action_id`,
  `executed_heading`, `wrist_turn` and `c_grasp_mm`;
- `is_baseline`;
- `subset_rank`.

### 3.4 `outcomes.jsonl`

Each row has `example_id`, `unit_id` and the following fields:

- **`status`:** one of `success`, `failure`, `abort` or `technical`.
- **`y`:** 1 for success and 0 for failure or abort. It is **null** for technical attempts.
- **Physical failure:** `failure_stage`, `abort`, `dropped` and `flags`.
- **Technical failure:** `technical_cause` and `error`.
- **Associations:** `record_id`, `outcome_id`, `final_state_id`, `identity_id`,
  `implementation_id`, `identity_status` and `has_record`.

### 3.5 `diagnostics.jsonl`

Each row has `example_id`, `unit_id`, the realised `perturbation` and `seed_key`, and
`retained`. `retained` is null or `{file: "shards/<root_id>/replays/<name>.replay", sha256,
reasons}`. A reference is valid only under its own root's shard.

Each row also has a `summary` with the runner's per-attempt diagnostics:

- the v3 contact and slip checks;
- proximity, scene and placement values;
- timeouts and controller diagnostics;
- anomalies and timing.

### 3.6 `repeats.jsonl`

Each row has `unit_id`, `root_id`, `slot`, `of` (the original unit), `status`, `record_id`,
`outcome_id`, `resolution`, `verdict`, `approved`, `same_record_id`, `anomalies` and
`retained`.

Assembly requires every repeat to be approved and to have the same record id as its original.

### 3.7 `accounting.json`

- **`planning`:** per-count proposals, admissions and rejection reasons, inadmissible
  proposals, and near-duplicate exclusions, separated into internal and predecessor matches.
- **Per-cell (`<split>|d<D>`) counters:**
  - statuses, labelled examples and technical causes;
  - pairs complete, incomplete and unlabelled.
- **Totals:** examples, labelled, technical, statuses, anomalies, repeat anomalies, repeat
  resolutions, retained replays and executions.

## 4. Validation

### 4.1 `check_bundle`

`check_bundle(bundle)` needs only the bundle. It checks:

- **Files:** the exact inventory, the marker and manifest hashes, and that there are no links.
- **Versions and contracts:**
  - schema `stochastic_relational_dataset/v1`;
  - semantic versions equal to the current code, so outcome rules 2 (v2) labels are refused;
  - spec and physical configuration equal to the code's registered study;
  - execution identities rebuilt and validated, sharing one physical contract and
    implementation;
  - a consistent `diagnostic` flag.
- **Rows:**
  - quotas, frozen subset ranks, audits and repeats;
  - observation digests and object counts;
  - row alignment, with actions re-derived from the stored observation;
  - exactly one baseline per root;
  - label/status rules;
  - record and identity associations;
  - planned perturbations and seed keys;
  - safe, root-scoped references and unique record ids;
  - repeats.
- **Accounting:** recomputed and compared.

### 4.2 `validate_bundle`

`validate_bundle(bundle, plan, run)` runs `check_bundle` and then a byte-for-byte re-derivation
of every table from the plan and the run.

## 5. Guarded loader

`devset.load(bundle, purpose="training" | "diagnostic") -> LoadedDataset(inputs, labels,
metadata)`:

- It validates the bundle once (`check_bundle`).
- `purpose="training"` refuses diagnostic bundles.
- It never writes, fits no preprocessing, and returns read-only arrays.

The three outputs are kept separate:

- **`inputs`:**
  - `objects`: `object_role`, `object_position`, `object_yaw`, `object_size` and
    `object_placed`, ragged;
  - `object_offset`;
  - `roots`: per-root robot/goal/task fields;
  - `example_root`, the example's row index into roots;
  - `action_closing_heading`;
  - `action_target_object`, the target's index within its root's objects.
- **`labels`:** `y` (float, NaN when unlabelled) and `labelled` (bool).
- **`metadata`:** bindings, examples, roots, outcomes, diagnostics, repeats, `object_name` and
  `observation_model`. Metadata is never a model input.

Two helpers work on a loaded dataset:

- **`devset.select(ds, split, training_subset=None, labelled_only=False)`** returns example
  indices by split, by frozen training subset (training only, with sizes from the spec) and,
  optionally, labelled examples only.
- **`devset.batch(ds, indices)`** returns `(inputs, labels)`. Objects are padded to the
  batch's maximum count, with `object_mask` (B × N_max, True for real rows). D = 0 examples have
  one real row. Padding values are zero.

The deterministic M2 loaders (`dataset.validate`, `dataset.storage`) refuse these bundles, and
`devset` refuses M2 bundles.
