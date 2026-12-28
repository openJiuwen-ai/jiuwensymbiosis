# Check the final state of a task

To check whether the arm is still at home when a task ends, pass an `outcome` to the task runner. Omitting it preserves the existing result and skips final sampling.

The runner waits for execution, recovery and callbacks to finish. It then requests new measurements in the same session, even for effectors that did not move. A grasp confirmed before lifting cannot prove that the object is still held. If a tool call was interrupted without a confirmed refusal or completion, or device work is still pending, the runner skips final reads. An otherwise successful run reports `insufficient_evidence`.

## Try it without hardware

Run these commands from the repository root. Piper's `--mock` uses an in-memory arm and an offline model.

```bash
mkdir -p outputs/outcomes
printf '%s\n' 'outcome:' '  requires: [body.home]' > outputs/outcomes/home.yaml
python examples/run_task.py --config configs/piper/piper.yaml --mock \
    --query "回到初始位" --outcome outputs/outcomes/home.yaml
```

Expect exit code 0. The mock arm starts at home. The offline model may reply `mock: no real model, task skipped`. This example checks only the final `x/y/z/r` against the home pose. It cannot prove dispatch of a `home` command. A later move can change the verdict even after a successful `home`.

Change the condition to `requires: [payload.held]` to exercise a preflight refusal. The command exits with 1 before running the task. See the [CLI reference](../reference/cli.md) for all exit codes.

## Define the checks

CLI JSON and YAML files take exactly one root key, `outcome`. In Python, pass its value directly to `run_robot_task`, `run_fast_task` or `Runtime.submit_task`. This example assumes a configured mock session. The caller owns connection and cleanup.

```python
from jiuwensymbiosis.agent import run_robot_task

with session:
    result = run_robot_task(session, "回到初始位", config, outcome={"requires": ["body.home"]})
    verdict = result.get("outcome")
    if verdict:
        print(verdict["status"], verdict["task_success"], verdict["checks"])
```

If a read times out, leaving `with session` or calling `session.close()` requests automatic cleanup once the last background operation finishes. Keep the device reserved until `session.cleanup_report().released` is true. If no work remains and cleanup failed, inspect the report's `errors` and retry `session.disconnect()` where possible. A direct `disconnect()` only attempts cleanup once.

At least one of `requires`, `forbids` or `entities` must be nonempty. Every check must pass. Duplicate keys, unknown fields, duplicate conditions and mutually exclusive required states are configuration errors.

| Field | Meaning |
|---|---|
| `requires` / `forbids` | Lists of state tokens that must be true or false, respectively. A token cannot occur in both lists. An absent measurement cannot prove a negative. |
| `effector` | Optional effector name for all `payload.*` checks. The default scope is the whole body. One occupied gripper proves holding, while an all-clear verdict needs evidence for every effector. |
| `sequence_ok` | Optional, accepts only `true`. Adds a FastAgent sequence check. StepAgent has no sequence result and cannot pass this check. |
| `entities` | List of simulation entity checks. Each entry requires exactly one of `entity_id` and a unique `name`, plus `evidence: simulation.truth`. |

The following example requires a cube whose center is at least 180 mm high and within 10 mm of the specified center in the world frame. It requires an authorized simulation scene containing the cube.

```yaml
outcome:
  entities:
    - name: cube
      evidence: simulation.truth
      min_height_mm: 180
      center_mm: [200, 0, 190]
      tolerance_mm: 10
```

`exists` defaults to `true`. For absence, set `exists: false` and omit all geometry. Supply `center_mm` as three finite coordinates together with a nonnegative `tolerance_mm`. The distance check uses 3D Euclidean distance. Both checks use the entity center. A tool pose cannot establish the entity's position.

## Check evidence availability

| Environment | Built-in state evidence | Entity evidence |
|---|---|---|
| CLI Piper `--mock` | `body.home` | No scene, unavailable |
| `SimulationEnv` | `payload.held` and `payload.clear` with ground truth enabled and scene and effectors bound | Requires enabled and authorized `simulation.truth` |
| Built-in hardware adapters | None declared by default | Simulation truth prohibited |

`payload.stowed` belongs to the shared vocabulary. No built-in environment currently measures it. Custom adapters declare measured states through the [Env contract](../reference/adapter-reference.md). Entity queries additionally require `RobotSession(environment="simulation")` or `"mock"`, authorization, capability and a query interface. The default `"unknown"` cannot authorize entity queries.

An unsupported state (`final_state_unavailable`) or unavailable simulation truth (`simulation_truth_unavailable`) stops the task at preflight with `execution_ok=None`. Missing or stale readings from a supported provider can lead to `insufficient_evidence`. Inspect the [TaskOutcome and Runtime verdict](../reference/framework-api.md) before treating a model reply as success.
