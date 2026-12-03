# MoPlan core library

`moplan` implements the motion predictor and motion-conditioned generator. Run
scripts from the checkout with the repository root on `PYTHONPATH`.

MoPlan has two inference components and three training stages: motion prediction,
generator SFT on reference plans, and RAFT on generated candidates under predicted
plans (paper Sections 4.1-4.3).

## Motion predictor

The predictor makes one deterministic forward pass from the first frame, its SAM 2.1
instance masks and the prompt. Its fixed zero-motion prior is an input; the released
recipe uses no latent diffusion objective or RGB reconstruction loss. It predicts
seven cumulative displacement fields on a 160 x 160 grid, per-object affine
transforms, a dense motion probability and prompted-object scores.

The slot decoder pools and renders with the supplied SAM proposals. The config key
`oracle_instance_masks` names this input-mask mode; the masks are not simulator
labels. Supervision uses measured or rendered motion, as described in
[Stage-1 training](../docs/TRAINING_STAGE1.md).

| module | role |
|---|---|
| `flow_dit.py` | `WanFlowDiTBackend`, the Wan expert with LoRA and new input/output layers; `build_decoder` |
| `flow_dit_slots.py` | `SlotTransformDecoder`: affine slots, bounded residual flow, motion-mask and prompted-object heads |
| `flow_dit_sampler.py` | Deterministic prediction and decoding for `objective=direct`; optional sampling modes are separate experiments |
| `flow_dit_losses.py`, `flow_dit_dense_mask.py` | Displacement, direction, magnitude, trajectory and object-selection losses (Table S1) |
| `flow_dit_config.py`, `flow_dit_data.py` | Current model config, datasets, prompt padding and SAM instance inputs |
| `flow_dit_time.py`, `flow_dit_export.py` | Physical query times, exported fields and checkpoint provenance |
| `flow_dit_resume.py`, `flow_dit_checkpoint.py`, `flow_dit_coverage.py` | Resume state, weight initialization and source-cycle sampling |
| `flow_codec.py` | Flow encodings and the construction of the fixed zero-motion prior |
| `config.py`, `data.py`, `losses.py`, `video.py` | Shared config, manifest, tensor and video utilities |

## Stage-2 condition contract (`cond_v2.py`)

A condition is a tensor `[27, T, h, w]` on the Wan latent grid, with one slice
per latent frame:

| channels | name | meaning |
|---|---|---|
| 0-15 | warped latent | first-frame VAE latent, forward-splatted along the planned object flow |
| 16-17 | flow | object flow at target pixels, divided by W and H |
| 18 | target mask | object mask M_t at time t |
| 19 | visibility | visibility weight |
| 20 | `known` | 1 where the plan states the object pose at this time |
| 21 | `availability` | 1 when a plan is supplied, 0 for the null condition |
| 22 | `selector` | Stage-1 task-object score on the target footprint (metadata only) |
| 23-24 | `raw_flow_x`, `raw_flow_y` | Stage-1 dense displacement at source pixels, divided by W and H |
| 25 | `motion_prob` | Stage-1 dense motion probability |
| 26 | `source_mask` | M0, the union of the first-frame object masks |

- `BASE_CHANNELS = 20`, `EXTRA_NAMES`, `CHANNEL` (name to index) and
  `CACHE_FORMAT = "stage2_cond_v2"` define the layout.
- `KINDS` lists the four conditions a cache item can hold:
  - `real`: the measured or simulator-ground-truth reference plan. Training only.
  - `pred`: the Stage-1 plan. This is what inference uses.
  - `zero`: the same objects held at rest.
  - `null`: no plan (`null_condition`).
- `mask_extras` zeroes chosen extra channels for ablations.

`stage2_condition.py` picks the input interface from the model config:

- `legacy20`: the first 20 channels.
- `legacy27`: 20 + 7 channels, used by the released generator.
- `native5`: an explicit source-coordinate layout.

The file also has `read_cached_condition`, which reads and validates a cached
condition, and `load_adapter_state`.

## Generator

| module / class | role |
|---|---|
| `stage2.Stage2WanBackend` | One Wan expert with LoRA and motion injection, used for SFT and RAFT |
| `stage2.ExtendedOnlyFlowAdapter` | The 27-channel motion adapter, with temporal attention and residual injection in all 40 DiT blocks |
| `stage2.sample_expert_sigmas` | Noise sampling within each expert's range |
| `stage2_condition.py` | Condition validation, rendering and adapter loading |
| `artifact_identity.py` | Input identities for cache reuse, inference continuation and training resume |

Stage-2 SFT uses reference continuations and their measured or simulator-ground-truth
plans. Stage-3 RAFT selects the highest-reward candidate from each eligible group
and trains with flow matching, mixed equally with SFT replay. The released RAFT
recipe has no DPO preference loss; `dpo.py`, `kinematics.py` and `phi_lat.py` support
optional experiments.

## Entry points

| script | purpose |
|---|---|
| `scripts/infer_stage1.py` | Predict plans for any supported image/caption manifest |
| `scripts/train_stage1_flowdit.py` | Train the motion predictor |
| `scripts/infer_stage2_cond_v2.py` | Generate videos from cached conditions |
| `scripts/s2sft/v2/train_s2sft_v2.py` | Generator SFT |
| `scripts/raft/select_candidates.py`, `scripts/train_raft.py` | RAFT winner selection and generator refinement |

`legacy/model.py` and `legacy/vjepa.py` contain the archived JEPA experiment and
V-JEPA feature-extraction helpers. They are not the MoPlan predictor and are not
exported by `moplan`. The package-level `load_config` reads the current Stage-1
configuration.

## Tests

```bash
python -m pytest tests/test_core_lib.py tests/test_review_fixes.py -q
```

These CPU tests cover imports, condition channels, adapter behavior, motion
compensation and resume identities without model weights.
