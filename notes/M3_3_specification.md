# M3.3 specification: relational deep ensembles, bounded search and learning curves

Status: implemented and accepted on synthetic fixtures plus a bounded real-data probe
(evidence: `/home/daniel/fyp-data/m3/m3.3-implementation.BlhX7I/REPORT.md`). **Not executed:**
the scientific search, the final repetitions and the learning curves. The 129-fit budget is
provisional until the owner approves the measured throughput.

Code:

| Module | Role |
|---|---|
| `ensemble/relational_features.py` | feature contract, preprocessing (NumPy only) |
| `ensemble/relational.py` | configuration, seed namespace, network, initialisation, inference |
| `ensemble/fit.py` | the optimisation loop shared with the flat model (extracted from `flat.train_member`, bit-identical) |
| `ensemble/relational_training.py` | guarded dataset integration, fitting, evaluation, checkpoints, reuse/recovery, probe |
| `ensemble/search.py` | manifest, selection operator, shortlist, schedule, stages, learning-curve analysis |
| `ensemble/relational_cli.py`, `scripts/train_m3_relational.py` | commands |

Tests are under `tests/ensemble/test_relational_*.py`, with the helper
`relational_synthetic.py`.

## 1. Inputs and information boundary

- **Dataset.** The only scientific input is the M3.2 bundle `m3_dev_v1`
  (`~/fyp-data/m3/m3_dev_v1/dataset`). `open_scientific` performs one guarded
  `devset.load(purpose="training")` per invocation and refuses any departure from the expected
  bindings:
  - schema, study, plan SHA-256, run id and finalised manifest SHA-256;
  - `diagnostic=false`;
  - example counts of 21,000/4,500/4,500;
  - training subsets of 525/1,050/2,100 roots for every count;
  - 60 repeats, none of them supervised.
- **Acceptance path.** `open_acceptance` is a separate, explicit path that loads diagnostic
  bundles only (`purpose="diagnostic"`). The production guard is unchanged: the training loader
  still refuses diagnostic bundles.
- **Rows used.** Only labelled training and validation rows are batched. Calibration rows are
  never batched, featurised, used in optimisation, scored, used in selection or exported.
  Technical rows are excluded, never zeroed. The valid half of an incomplete pair is kept.
  Repeats are never rows.
- **Feature input.** `build_features` accepts only `devset.batch`'s model-input dictionary,
  checked key for key. It refuses a `LoadedDataset`, extra keys and metadata.
- **Metadata.** Ids, splits, subset ranks and scene counts are used only for:
  - selection (`devset.select`);
  - row identity (SHA-256 of example ids);
  - per-count reporting;
  - a consistency check that the observed distractor count equals the scene count.

## 2. Feature contract `m3_relational_features/v1`

**Notation.**

- p_t, p_i, p_e, p_g are the target, distractor, end-effector and goal positions (world frame).
- R_b, p_b are the base rotation and position. β is the base yaw.
- a is the nominal closing heading.
- θ = `actions.execution_heading(a, ψ_t, ψ_e)` is the nominal resolved gripper yaw from the
  pre-action observation. It is not the realised perturbed heading.

**Base check.** The base must be upright: |R[2,2] − 1| and the off-axis z terms ≤ 1e-9.
Otherwise the features are refused (never read as yaw alone). β = atan2(R[1,0], R[0,0]).

The context c has 30 dimensions, in this order:

| # | Names | Value |
|---|---|---|
| 1 | `target_base_{x,y,z}` | R_bᵀ(p_t − p_b) |
| 2 | `target_size_{x,y,z}` | target size |
| 3 | `target_yaw4_{sin,cos}` | sin/cos 4(ψ_t − β) |
| 4 | `goal_minus_target_base_{x,y,z}` | R_bᵀ(p_g − p_t) |
| 5 | `goal_radius` | goal radius |
| 6 | `eef_minus_target_base_{x,y,z}` | R_bᵀ(p_e − p_t) |
| 7 | `eef_yaw_{sin,cos}` | sin/cos(ψ_e − β) |
| 8 | `gripper_width` | |
| 9 | `joint_0` … `joint_6` | stored order |
| 10 | `closing2_{sin,cos}` | sin/cos 2(a − β) |
| 11 | `heading_{sin,cos}` | sin/cos(θ − β) |
| 12 | `wrist_turn` | θ − ψ_e |

Each relation r_i ∈ ℝ⁸ has `distractor_action_{x,y,z}`, `distractor_size_{x,y,z}` and
`distractor_yaw4_{sin,cos}`:

- position R_z(−θ)(p_i − p_t), i.e. x' = cosθ Δx + sinθ Δy, y' = −sinθ Δx + cosθ Δy, z' = Δz;
- size_i;
- sin/cos 4(ψ_i − θ).

**Count.** The count n is the number of real distractors (`distractor_count`). It is never
clipped.

**Selection rules.**

- The target is the row `action_target_object`. It must be real, have role `target`, and be the
  scene's only target.
- Every other real row must have role `distractor`. Any other role (for example `overhang`) is
  refused by v1.
- Rows are selected by role only. Names, storage order, indices and role codes never become
  numbers.
- Relations are compacted to the front of a (B, M, 8) array, M being the batch's largest count
  (M = 0 allowed). Padding is exact zeros.

**Omitted in v1** (kept in the raw dataset): approach type, placed flags, task counters.

**Not added:** clearances, nearest-neighbour truncation or any other handcrafted feature.

## 3. Architecture

For each member:

- h_i = g([c, r_i]);
- s = Σ m_i h_i;
- v = W s + b;
- z = LayerNorm(v) if enabled, else v;
- ℓ = ρ([c, z, ñ if enabled]).

**Encoder and head.** g and ρ are ReLU MLPs. Their width and depth (number of hidden layers,
≥ 1) are configured independently. The encoder output is linear, and there is no sigmoid
inside the model.

**Masking.**

- Padded encoder inputs are replaced by zeros before g, and g's outputs are masked again, so
  biases cannot contribute on padding.
- For D = 0 the sum is exactly zero, and the projection gives its bias.

**Layer norm and count.** LayerNorm is affine over E, with ε = 1e-5. Weight and bias are
initialised to one and zero. The count enters the head only.

**Ownership.** Each member owns its encoder, projection, normaliser and head.

**Provisional configuration:**

- encoder 38-64-64-32;
- projection 32→32;
- LayerNorm off, count off;
- head 62-64-64-1;
- 18,049 parameters.

**Tensors:**

| Tensor | Shape |
|---|---|
| context | (B, 30) |
| relations | (B, M, 8) |
| mask | (B, M) |
| encoder input | (B, M, 38) |
| encoded relations | (B, M, E) |
| embedding | (B, E) |
| head input | (B, 30 + E + include_count) |
| member logits | (B,) |
| ensemble logits | (B, K) |

**`RelationalConfig`.** Its fields are:

- `embedding_dim`, `encoder_width`, `encoder_depth`, `head_width`, `head_depth`;
- `layer_norm`, `layer_norm_eps`, `include_count`;
- `learning_rate`, `weight_decay`, `batch_size`;
- `activation` (`relu`), `aggregation` (`sum`).

`from_json` refuses unknown or missing fields and invalid types or values. `config_id` is the
SHA-256 of canonical JSON under `m3_relational_config/v1`.

## 4. Preprocessing

The preprocessing is fitted on the labelled training rows of one subset only. It is refitted
for 525, 1,050 and 2,100, and shared by every member and configuration trained on that
subset. It is never fitted on validation, calibration or synthetic out-of-distribution
examples.

- **What is fitted.**
  - Context moments: once per example (so they are not weighted by count).
  - Relation moments: over valid distractor rows (padding excluded).
  - Count moments: over examples. They are always fitted, so preprocessing does not depend on
    the configuration, but used only when `include_count` is set.
- **Convention.** Population SD. A feature is constant when ¬(σ > 1e-12 · max(1, |μ|)).
  Constant features get scale 1 and output exactly 0.
- **No relation observations.** An all-D0 training set has no relation rows. It gets neutral
  relation preprocessing (mean 0, scale 1), recorded as "no relationship observations". No
  observations are manufactured, and no validation statistics are borrowed.
- **Inference support.** Departures from constant-feature support are reported per example
  (context, relation, count), together with relations seen without training observations.
  The training count range is also reported. Nothing is excluded or clipped.
- **Stored.** `preprocessing.npz` holds the feature version, names, moments, scales, constant
  masks, the observed flag, the training count range and a content SHA-256.

## 5. Training and reproducibility

**Runtime.** CPU and float64. Deterministic algorithms. One intra-op and one inter-op thread.
`OMP/OPENBLAS/MKL_NUM_THREADS=1` are forced by the script before NumPy loads; commands refuse
otherwise. The runtime is configured at command entry. Python, NumPy, PyTorch, platform, CPU,
the thread settings and the source SHA-256s are recorded.

**Optimisation.**

- unweighted mean `BCEWithLogitsLoss`;
- Adam (0.9, 0.999, 1e-8), learning rate and weight decay from the configuration, batch 128;
- every labelled training row once per epoch, in a fresh permutation from the order seed, with
  the partial last batch;
- full validation loss after each epoch;
- at most 300 epochs, patience 25, strict improvement, earliest exact tie kept, best weights
  restored;
- a non-finite training or validation loss fails the fit;
- no resampling, class weighting, dropout or label smoothing.

**Shared loop.** `fit.fit_model` is the loop `flat.train_member` always ran. The flat member
now calls it, and the extraction was verified bit-identical: state hashes and loss histories
on three reference fits, one of them stopped by patience. Two options are off for the flat
model: the finite-training-loss check and a deadline checked at batch boundaries.

**Initialisation.** An explicit generator, in module order, with the flat convention: Kaiming
uniform with a = √5, and bias U(±1/√fan_in). LayerNorm weights are 1 and biases 0. The model is
refused if any parameter is left uninitialised.

**Seed namespace.** The namespace is `robot_uncertainty/M3 relational ensemble/v1`; the entropy
is the first 16 SHA-256 bytes, read big-endian.

- **Model seeds.** `SeedSequence(entropy, spawn_key=(domain, repetition, member)).spawn(2)`:
  child 0 seeds initialisation and child 1 the minibatch order.
- **Domains.** search_manifest 1, acceptance 2, screening 3, selection 4, final 5, analysis 6.
- **Shared and paired keys.** The configuration and fraction are deliberately not part of model
  keys:
  - all screening configurations share the two-member schedule;
  - all selection configurations share the two-repetition, five-member schedule;
  - learning-curve fractions reuse the final repetition and member seeds, trained from scratch.
- **Other uses.** The final seeds are fresh. The probe uses acceptance seeds. Manifest sampling
  and the bootstrap use PCG64 streams from their own domains.
- **Recorded.** Fixed seed vectors are tested. Every fit records its namespace, key and
  realised seeds.

## 6. Outputs, checkpoints and reuse

**Fit directory.** Each member fit is one directory:

- `state.npz` (parameters as float64 arrays, with no pickle);
- `preprocessing.npz`;
- `validation.npz` (validation example ids and logits);
- `attempt.json`, the requested identity, published atomically before any computation;
- `fit.json`, written last; it binds every other file (`attempt.json` included) by SHA-256.

**`fit.json` identity:**

- format, phase, experiment, configuration and its id, parameter count;
- seeds and derivation, settings;
- feature version and order, preprocessing SHA-256;
- dataset (the producer's identity, kept separate from the trainer's);
- training and validation row identities;
- trainer sources, software and runtime.

`fit.json` also holds the result (best epoch, histories, timings, preprocessing description)
and the files' SHA-256s.

**Writing and recovery.**

- An attempt creates `<name>.partial`, publishes `attempt.json` there (a temporary file
  renamed, then the directory synced) and only then computes. The completed directory is
  renamed to `<name>`.
- A completed fit is reused only on an exactly equal identity. Any difference is refused, and
  changed trainer sources invalidate reuse.
- A failed or interrupted attempt is preserved as `<name>.failed-<k>` (with `error.json` when
  the failure was caught). Retrying needs `--recover`, and reruns under the identical
  identity and seeds; there are no replacement seeds.
- **Recovery validates every earlier attempt before computing.** An *identifiable* attempt
  (it published `attempt.json`) must carry exactly the requested identity; changed seeds,
  settings, configuration, rows, preprocessing, dataset or trainer identity are refused and
  nothing is computed. An attempt without `attempt.json` was interrupted before publishing its
  identity, so no computation had started; it is preserved and recorded as *unidentified*.
  The new `attempt.json` lists every earlier attempt with its status and recorded error.

**Reload.** `read_fit` and `load_ensemble` rebuild without refitting. They refuse:

- changed files;
- another feature version or order;
- a `config_id` that does not match its configuration;
- unknown configuration fields;
- preprocessing that is not the bound one;
- parameter names or shapes that are not the configuration's;
- validation rows that are not the bound ones;
- an `attempt.json` that is not the fit's identity (and, where required, a missing one);
- ensembles mixing configuration, preprocessing, dataset, settings, phase or repetition, or
  repeating a member.

**Signals.** Signals use `ensemble.signals`, and probabilities are averaged, never logits.
Exports:

- member logits and success probabilities;
- p̄ and P_fail;
- predictive entropy `u_tot`;
- expected member entropy `u_ale`, which is not a verified physical aleatoric estimator;
- Bernoulli Jensen–Shannon disagreement `u_epi`, an operational epistemic-disagreement signal;
- `sd` and `max_fail`.

**Validation report.** All reports are on validation rows only:

- ensemble NLL, Brier, failure AUROC, average precision and failure prevalence;
- member NLLs;
- mean JS disagreement;
- the constant training-prevalence baseline;
- per-D and pooled D1–4 blocks.

Ensemble NLL, Brier, member NLLs and the constant baseline are always defined. Failure AUROC
is `null` when either class is absent; failure average precision is `null` only when there
are no failures (a block with failures only gives 1.0).

**Inference chunks.** `member_logits`, `Ensemble.logits` and `predict --chunk-size` accept
positive integers only (None, in the API, is one pass); zero, negative, Boolean or
non-integer sizes are refused.

## 7. Search (implemented, not executed)

- **Manifest.** `manifest --search-seed S` writes the frozen `manifest.json`:
  - four anchors, the provisional configuration × (LayerNorm, count) ∈ {FF, FT, TF, TT};
  - eight unique random configurations, drawn in a documented order from the `search_manifest`
    stream, with every sampled value recorded:
    - embedding {16, 32, 64};
    - tied encoder/head width {64, 128};
    - depth 2/2;
    - LayerNorm and count Boolean;
    - learning rate log-uniform on [3e-4, 3e-3];
    - weight decay {0, 1e-4}.

  Duplicate draws, the anchors included, are rejected and redrawn. The manifest also declares
  the methodology the stages execute (`methodology`: stage sizes, seed phases, scores,
  operator, shortlist rule, curve subsets, bootstrap and the never-used criteria).
  `check_manifest` refuses any departure:
  - top-level fields other than exactly `format`, `search_seed`, `seed_derivation`,
    `search_space`, `methodology`, `draws`, `rejected_duplicates`,
    `tolerance_nats_per_example`, `settings`, `schedule` and `configurations`;
  - a `search_seed` that is not a non-negative int (Booleans and floats refused);
  - draw accounting that is not ints with `draws = 8 + rejected_duplicates`;
  - a seed derivation, search space, methodology, tolerance (float 0.002) or schedule other
    than the executed one;
  - settings that are not a valid `Settings` record (positive int patience and cap, the
    fixed loss, optimiser and stopping declarations, no extra fields);
  - in the configurations: count, ids, unknown fields, values outside the space, wrong
    anchors, colliding ids.

  A stage refuses to run when its executed settings are not the manifest's. The manifest is
  stored canonically and is never changed by results.
- **Screening** (24 fits). Two members per configuration on the full training split, with
  ordinary early stopping. The score is the NLL of the two-member mean probability on the full
  labelled validation split, not the mean member NLL.
- **Selection operator.** Over the eligible configurations:
  1. take s_min;
  2. form the near-tie set {s ≤ s_min + 0.002};
  3. pick the fewest trainable parameters;
  4. break remaining ties by lexicographic `config_id`.

  This is a set rule, not a pairwise comparator.
- **Shortlist.** The operator is applied:
  1. to all configurations;
  2. to the rest;
  3. to the rest whose (LayerNorm, count) differs from the first's, or to all the rest if none
     differ.

  Every decision is recorded.
- **Selection** (30 fits). Two five-member ensembles per shortlisted configuration (shared
  selection seeds). The score is the mean over repetitions of each ensemble's validation NLL,
  never a pooled ten-member ensemble. The chosen configuration and decision are frozen in
  `selection/result.json` before final training.
- **Restrictions.** AUROC, disagreement, calibration and OOD behaviour never affect selection.
- **Gating and validated transitions.** Before a stage computes anything, its whole
  predecessor chain is validated, without refitting:
  - each frozen record must exist, be bound to this manifest and (after screening) to its
    predecessor record's SHA-256;
  - the exact planned fit inventory is read: a missing fit is refused (never refitted), and
    an unplanned completed fit or unfinished attempt in the stage is refused;
  - every fit must carry its complete expected identity (configuration, seeds, settings,
    experiment, rows, preprocessing, dataset and trainer, so a changed trainer identity
    across stages is refused) and a matching `attempt.json`;
  - scores, member NLLs, shortlist, selection decision and chosen configuration (and, for
    the final stage, every report) are recomputed from the retained validation logits and
    must equal the frozen record; the chosen configuration must also equal the decision's.

  A failed fit leaves the stage without a record (incomplete). Records are written once; a
  rerun reuses every fit and must reproduce the record exactly.

## 8. Final repetitions and learning curves (implemented, not executed)

- **Final** (25 fits). Five distinct five-member ensembles of the chosen configuration on the
  2,100 subset, with the final seeds. Each is reported separately, never pooled. The validation
  predictions are exported to `final/validation_predictions.npz`. If that export already
  exists, its array names, dtypes, shapes, values and row associations (`example_id`,
  `root_id`, `scene_count`) must equal the arrays reconstructed from the validated fits, or
  the stage is refused.
- **Curve** (50 fits). The 525 and 1,050 subsets, five repetitions of five members each:
  - trained from scratch with the final seeds;
  - with fraction-specific preprocessing;
  - on the same validation population;
  - with no re-tuning.

  The 100% point is read from the frozen final fits (never refitted), after the full final
  validation: the complete expected identity of all 25 final fits, the recomputed final
  reports and the prediction export are checked. Reported:
  - per-repetition ensemble NLL;
  - paired repetition differences against 100%;
  - root-clustered percentile bootstrap intervals (2,000 replicates; both CRN-linked actions
    of a root resampled together; one shared resample, so differences are paired).

  The intervals are conditional on the trained ensembles.
- **Interpretation.** The curves use the configuration selected at full size. They do not
  estimate the optimally tuned architecture at each size.
- **Total.** 24 + 30 + 25 + 50 = 129 member fits. More data is not generated, and M2's
  expansion threshold is not inherited.

## 9. Commands

`python scripts/train_m3_relational.py <command>`. `--dataset` defaults to the accepted bundle.

| Command | Does | Fits |
|---|---|---|
| `probe --out D` | bounded integration and throughput probe (two configurations, ≤ 10 epochs each, 20-minute cap) | 2 capped |
| `fit --out D [--config C.json] [--members K] [--subset N] [--max-epochs E]` | individual or ensemble fitting with acceptance seeds | K |
| `manifest --out P --search-seed S` | creates the programme directory and frozen manifest only | 0 |
| `screen --programme P [--recover]` | screening and shortlist | 24 |
| `select --programme P [--recover]` | selection and frozen choice | 30 |
| `final --programme P [--recover]` | final repetitions | 25 |
| `curve --programme P [--recover]` | 25% and 50% curve | 50 |
| `predict --fit F... --out D` | validation inference from saved fits | 0 |
| `reproduce --fit F --out D` | refits one fit and compares bitwise | 1 |

## 10. Implementation decisions and deviations

1. **Shared fitting loop.** The loop was extracted into `fit.py`, and `flat.train_member` now
   uses it. The flat model's outputs are unchanged bit for bit, and its seeds, preprocessing
   and output writer are untouched.
2. **Depth ≥ 1.** Encoder and head depth must be at least 1 (depth 0 is refused).
3. **Count moments.** These are always fitted, so one preprocessor per subset serves every
   configuration.
4. **Roles.** Roles other than target/distractor, and scenes without exactly one target, are
   refused by v1 rather than silently interpreted.
5. **Training count range.** This is reported in addition to the constant-feature support
   departures; it is informational and never used to clip or exclude.
6. **Strict reuse.** The reuse identity includes the trainer's source hashes, software and
   runtime, so any code edit invalidates reuse. Committing unchanged sources does not.
7. **Checkpoint format.** Checkpoints are `npz` arrays (no pickle), bound by SHA-256 in
   `fit.json`.
8. **Failure handling.** A stage stops at the first failed fit, and nothing is skipped or
   substituted. Recovery repeats the identical request only (section 6).
9. **`predict` scope.** The command is limited to the validation split in M3.3; calibration
   export is deliberately absent.
10. **Real-data reproducibility.** Bitwise reproduction (state, histories, logits) is verified
    on synthetic fixtures. Real-data reproduction across processes has not been
    independently verified (the evidence report's original claim was corrected).
11. **Probe time cap.** The probe's wall-clock cap covers the training loop (minibatches and the
    per-epoch validation) of both probes. Loading, features and preprocessing are timed
    separately.

## 11. What this does not establish

The design is motivated by:

- Mambelli et al.'s Linear Relation Networks (arXiv:2201.13388);
- Deep Sets (arXiv:1703.06114);
- Deep Ensembles (NeurIPS 2017).

Neither the literature nor this implementation establishes compositional generalisation, useful
epistemic uncertainty, or out-of-distribution behaviour. The D5–D8 tests show only that the
interfaces accept larger counts. JS disagreement is an operational signal, and expected member
entropy is not a verified aleatoric estimator.
