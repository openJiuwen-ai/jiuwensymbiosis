# Trace Feedback Reference

[中文](../../zh/reference/trace-feedback.md)

> Category: Reference. The [Chinese source](../../zh/reference/trace-feedback.md) is authoritative.

This page is the reference for offline trace feedback: the options, exit codes, failure-clustering rules and patch-proposal
template of `scripts/analyze_traces.py`. For how to run the loop (online diagnosis + offline analysis), see
[Use the Trace Feedback Loop](../how-to/use-trace-feedback.md); for the collection layer
(`TraceRail` / trace JSON format / replay) see the [Tracing reference](tracing.md); for the design rationale see the
[Trace Feedback Loop design](../../../design/trace-feedback-loop.md).

- [CLI options](#cli-options)
- [Exit codes](#exit-codes)
- [Clustering rules: how `FailureSignature` is built](#clustering-rules-how-failuresignature-is-built)
- [Patch-proposal template: `SkillPatchProposal`](#patch-proposal-template-skillpatchproposal)

## CLI options

| Option | Default | Meaning |
|------|------|------|
| `--trace-dir <DIR>` | — | Directory of trace JSON (top-level `*.json`, not recursive) |
| `--trace <FILE>` | — | A single trace JSON (for debugging; mutually exclusive with `--trace-dir`) |
| `--out <DIR>` | `reports/trace_feedback/latest` | Output directory |
| `--min-cluster-size <N>` | `3` | Minimum cluster size; anything smaller is not reported |
| `--context-steps <N>` | `2` | Context steps kept around a failed step (evidence `before/after_context`) |

## Exit codes

| Exit code | Meaning |
|--------|------|
| `0` | Completed normally. Includes "valid traces but no failed step" — an empty report is written, which is not an error |
| `1` | Input error: path does not exist or no valid trace remains after loading |
| `2` | Argument error, for example when neither or both of `--trace` and `--trace-dir` are supplied |

## Clustering rules: how `FailureSignature` is built

Failures with the same signature cluster together. The signature is composed of these fields:

| Field | Source | Normalization |
|------|------|--------|
| `tool_name` | entry | Raw value |
| `rail_name` / `kind` | The first `success=False` rail event (only SafetyRail/reject counts as a root cause; RecoveryRail/recover is a remedy, never a root cause) | Raw value |
| `reason_norm` | `detail["reason"]` for SafetyRail, otherwise `entry.error` | `trim+lower` + numbers replaced by `<num>` (`z=-50 below z_floor=10` → `z=<num> below z_floor=<num>`) |
| `param_bucket` | The motion/vision fields of `input_params` | Order-of-magnitude buckets (see below) |

**param_bucket normalization** (only what can be decided from within the trace — env/config are never read):

- `x`/`y`/`z`/`r`: sign (`neg`/`pos`/`zero`) + magnitude (`abs<1` / `1-10` / `10-100` / `>=100`)
- `q`: length + whether any value is non-finite
- `object_name`/`target`/`prompt`: trim+lower; over 40 characters, the first 8 hex digits of `sha256` (stable across processes, unlike builtin `hash()`)
- A missing field never enters `param_bucket`; a field present but `None` is recorded as `<none>`, and non-finite numbers as `<nan>`/`<inf>`

Effect: SafetyRail rejections at `z=-50`, `z=-99` and `z=-20` with the same reason cluster into one group.

## Patch-proposal template: `SkillPatchProposal`

Each cluster produces one proposal, with the template chosen by failure pattern:

| Pattern | Suggested direction |
|---------|----------|
| SafetyRail/reject, reason contains z/floor/below | Add a `z ≥ env.z_min_safe` pre-check to SKILL.md |
| Same, contains x/y/out of bounds | Add workspace XY bound constraints |
| Same, contains joint/limit/q | Add `q` length/range validation for `move_joint` |
| A vision tool (`analyze_scene`/`get_grasp_info_simple`/`pixel_to_base_xyz`) failed | Add a visual confirmation step, or disambiguate prompt/target |
| Fallback | Re-examine reason_norm; add a guard/retry/parameter constraint |

**Global post-process**: whenever a `RecoveryRail/recover` event appears among any cluster's examples, append "suggest adding to '## Failure handling': after an action fails, re-run `get_observation` to confirm the end effector is empty and the pose is right before continuing".

`target_skill` is always `<unresolved>` in the first version — traces do not record the active skill name, and a tool_name→skill mapping is unreliable (`goto_xyzr` is shared by many skills); a wrong match is worse than a blank. The skill is decided during human review.
