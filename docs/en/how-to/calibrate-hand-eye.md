# Calibrate Hand-Eye Geometry

> Category: How-to. The [Chinese source](../../zh/how-to/calibrate-hand-eye.md) is authoritative.

Hand-eye calibration determines the camera pose relative to the robot so image coordinates can be projected into the
robot base frame. Calibrate after the first installation, after moving the camera or bracket, or when grasp positions
show a stable directional offset.

The Piper workflow uses [calibrate_hand_eye.py](../../../scripts/calibrate/calibrate_hand_eye.py) and writes
`configs/robots/piper/calibration/piper_calib.local.json`.

**When you need to calibrate**

- installing the camera or the arm for the first time;
- after the camera, the lens, or the camera bracket has been moved;
- when visual grasping shows a stable offset (for example always too far left or too low by the same amount).

## Contents

Prepare the camera, board, and robot; collect diverse poses; solve and assess the transform; then verify it before use.
Section 7 covers the body-agnostic eye-to-hand workflow for a desk-fixed camera.
Section 8 explains how to integrate the workflows and the workbench wizard.

## 1. Prepare the system

### 1.1 Install dependencies

Install calibration and Piper dependencies:

```bash
pip install -e ".[calib,piper]"
```

The calibration code belongs to the root project's `jiuwensymbiosis.calibration` subpackage. `[calib]` provides OpenCV
and RealSense support; `[piper]` provides the Piper arm driver (if your arm is not a Piper, install the corresponding
dependencies yourself).

### 1.2 Prepare the calibration board

You need a flat board printed with a **ChArUco** pattern (recommended) or a **chessboard**.

**No board at hand? Let the program generate a printable image:**

```bash
jiuwensymbiosis-calibrate-eye-in-hand --generate-board board.png \
    --board charuco --squares-x 5 --squares-y 7 --square-size-mm 30 --marker-size-mm 22
```

**Advice for a home-made board:**

1. Print on A4 at **100% original scale**, with "fit to page / scaling" turned off.
2. After printing, **measure the actual edge length of a large black square and of a small black square with a ruler**,
   and pass those real millimetre values to `--square-size-mm` and `--marker-size-mm` respectively. **Print scaling is
   the number-one source of error.**
3. **Mount it flat on a rigid backing** (foam board / acrylic / aluminium) — no bending, no curling.
4. Keep the surface **non-reflective** (matte paper is best).
5. Remember your board parameters (square count, square size, marker size) — **generation and calibration must use the
   same set**.

For the large black squares, measuring the total length of several squares along one row and dividing by the count is
more accurate than measuring a single square.

### 1.3 Configure the robot

Edit [scripts/calibrate/calibrate.yaml](../../../scripts/calibrate/calibrate.yaml) and set the RealSense serial:

```yaml
      camera_serial: "your-camera-serial"
```

For Piper, `export CAMERA_SERIAL=your-camera-serial` overrides a YAML string or supplies an omitted serial. An explicit `camera_serial: null` disables the camera even when the variable is set. Set the SO-101 serial in its configuration. SO-101 uses a [fixed camera](calibrate-so101-hand-eye.md). Piper only accepts `eye_in_hand`.

The workbench wizard shows the effective camera serial. It applies the calibration profile to the same hardware
settings as the adapter, using a nonempty `env.cfg.low_level` or the top-level fields of a flat YAML file.

> Use this dedicated configuration for capture. The runtime configuration `piper.yaml` keeps using the shipped
> baseline until you explicitly select a new calibration in a local configuration.

## 2. Start calibration in three steps

Power the robot, bring up CAN, place the board inside the camera view, and run:

```bash
jiuwensymbiosis-calibrate-eye-in-hand --config scripts/calibrate/calibrate.yaml \
    --board charuco --squares-x 5 --squares-y 7 --square-size-mm 30 --marker-size-mm 22
```

Remember to change `--square-size-mm` and `--marker-size-mm` to the values you actually measured.

The wizard walks you through the whole flow with Chinese-language prompts.

### Step 1: Run self-checks and confirm settings

The program first checks that the camera and the arm are ready and prints a configuration confirmation card. Check the
board parameters and the output file, then press Enter to continue.

### Step 2: Collect multiple viewing angles (most important)

In manual mode you arrange the poses and the program takes the pictures:

| Key | Action |
| --- | --- |
| Enter | Capture the current view |
| `s` | Stop capture and solve |
| `u` | Remove the most recent view |
| `q` | Abort without solving |

**Capture rules — the wrist rotation must actually change; translation alone is useless:**

- Change the pose after every frame: tilt the wrist ±20–30 degrees in different directions, rotate about the axis, and
  vary the distance.
- Always keep the **entire board** clearly inside the frame.
- Collect **10–15 frames**. The program shows the number of frames captured and the rotation span in degrees in real
  time, and warns you to rotate more when the span is too small.
- After each frame it tells you "✓ accepted" or "✗ rejected" and why.

> Want the arm to move itself? Add `--auto` (this drives the robot, so **keep the E-stop within reach**; use
> `--auto-dry-run` first to see which poses it plans to visit).

### Step 3: Solve and write the file

After `s` the program solves automatically, prints a quality report (see the next section) and, once you confirm,
writes `configs/robots/piper/calibration/piper_calib.local.json` (an existing file is backed up as `.bak`).

## 3. Accept or reject the solution

Every item in the report carries ✅/⚠️/❌. The three core metrics:

| Metric | Meaning | Good (✅) | Recalibrate (❌) |
| --- | --- | --- | --- |
| **Reprojection RMS** | How accurately the board is detected | < 1 px | > 2 px |
| **Hand-eye consistency** (rotation / translation) | Whether the per-view solutions agree | < 0.5° / < 2–3 mm | materially larger |
| **Board-origin consistency** | Error between what the arm and the camera believe about the same point | std < 2–3 mm | > 3 mm |

**What if it does not pass?** In the overwhelming majority of cases it is one of these two causes:

- **Not enough rotation**: collect again and change the wrist pose more (do not just translate).
- **Wrong board size**: re-measure the square edge length with a ruler and confirm `--square-size-mm` holds the real
  value.

## 4. Verify on hardware

A check on the real robot is strongly recommended. Append `--verify-touch` to the calibration command and verification
runs right after calibration: it hovers **the fingertip about 30 mm above the board centre (no contact by default)**,
and you check by eye whether the tip lines up with the board centre — matching xy means a good calibration.

**Bare flange (no tool attached):**

```bash
jiuwensymbiosis-calibrate-eye-in-hand --config scripts/calibrate/calibrate.yaml \
    --board charuco --squares-x 5 --squares-y 7 --square-size-mm 30 --marker-size-mm 22 \
    --verify-touch
```
> When the configuration has `tool_offset_mm=0`, the program **warns loudly and asks you to confirm** that the end
> really carries no tool — because it computes the hover height treating "flange = tip".

**Tool or gripper attached:** you must pass the real flange-to-tip length in millimetres with
`--verify-tool-offset-mm`, otherwise the tool ends up lower than expected and may strike the calibration board:

```bash
... --verify-touch --verify-tool-offset-mm 95   # e.g. a 95 mm gripper
```

- Adjust the hover clearance with `--verify-hover-mm` (default 30 mm; larger is more conservative).
- Do not want to move the arm and only look at numbers? Replace `--verify-touch` with `--verify`; it only prints the
  projected robot coordinates for you to eyeball (zero motion).

**Enable the verified calibration.** The runtime loads only the file selected in the configuration.
Copy `configs/robots/piper/piper.yaml` to `piper.local.yaml` in the same directory if you do not
already have a local copy. Follow the instructions for the tool you used.

- **Workbench** — Select the local YAML first. The default output is `calibration/piper_eye_in_hand.json`
  beside that YAML. Saving alone leaves the configuration unchanged. If `env.cfg.low_level` already
  contains `calib_path`, click **启用这份标定** (Enable this calibration) to update the path.
  The safe template shipped in the wheel omits this key. In that case, add
  `calib_path: "calibration/piper_eye_in_hand.json"` under `env.cfg.low_level` in your local copy,
  substituting the actual path if you chose a different location.
- **CLI** — Set `env.cfg.low_level.calib_path` in your local copy to `calibration/piper_calib.local.json`.
  For a custom `--out`, use the output path relative to the YAML directory or its absolute path.

Confirm that the local configuration points to the verified file before running the grasp demo.

```bash
jiuwensymbiosis-run --config configs/robots/piper/piper.local.yaml
```

## 5. Troubleshoot

**Q: It keeps saying "no calibration board detected"?**

The board must be fully in frame, not too tilted or too far away, and free of reflections; check that the board
parameters in the command match the board in your hand.

**Q: It says "camera intrinsics unavailable"?**

Cameras other than RealSense have no factory intrinsics; add `--calibrate-intrinsics` (calibrate the intrinsics
together with the captured views) or pass `--intrinsics fx fy ppx ppy` explicitly.

**Q: It says "not enough valid views"?**

At least three successful frames are required; 10–15 are recommended. Change pose more and take more shots.

**Q: Chessboard instead of ChArUco?**

Replace `--board charuco --marker-size-mm ...` with `--board chessboard`; everything else stays the same. ChArUco is
more robust to occlusion and blur, so prefer it.

**Q: No hardware, but want to get familiar first?**

Run `jiuwensymbiosis-calibrate-eye-in-hand --selftest` to validate the program itself offline against synthetic data
(no arm and no camera needed).

## 6. Option reference

| Option | Meaning |
| --- | --- |
| `--config <yaml>` | Robot configuration (such as `scripts/calibrate/calibrate.yaml`) |
| `--board {charuco,chessboard}` | Board type (default charuco) |
| `--squares-x / --squares-y` | Board square counts (columns / rows) |
| `--square-size-mm` | Measured square edge length (mm; must be accurate) |
| `--marker-size-mm` | ChArUco marker edge length (mm) |
| `--auto` | Drive the arm to collect automatically (mind safety) |
| `--calibrate-intrinsics` | Also calibrate the camera intrinsics (for non-RealSense cameras) |
| `--out <path>` | Output calibration file (default `configs/robots/piper/calibration/piper_calib.local.json`) |
| `--verify` / `--verify-touch` | Real-robot verification after calibration (print coordinates only / hover the fingertip for visual check) |
| `--verify-tool-offset-mm` | Flange-to-tip length used by verify-touch (mm; required with a tool installed) |
| `--verify-hover-mm` | Fingertip hover clearance for verify-touch (mm; default 30, no contact) |
| `--generate-board <png>` | Generate a printable calibration board image |
| `--selftest` | Offline self-test (no hardware needed) |

Run `jiuwensymbiosis-calibrate-eye-in-hand --help` for the complete option set. In a source checkout you can still run
`python scripts/calibrate/calibrate_hand_eye.py ...` directly.

The mode-less wizard above, together with `--selftest`, `--generate-board` and `--verify`, are deliberately kept legacy
compatibility paths and print a notice when the command starts; `--collect-poses`, `--auto` with a waypoint archive, and
`--replay` use the body-agnostic unified workflow.

## 7. Generic eye-to-hand calibration for a desk-fixed camera

Sections 1–6 above describe **eye-in-hand** (camera on the wrist, solving `T_flange_cam`, which moves with the flange),
which corresponds to Piper plus `calibrate_hand_eye.py`.

Operators using an SO-101 with a fixed camera can read
[Calibrate an SO-101 with a Fixed Camera](calibrate-so101-hand-eye.md) directly and follow its complete hardware
preparation, teaching, automatic collection, offline re-solve and runtime-configuration flow.

This section describes **eye-to-hand**: the camera is fixed on the desk or the base and we solve `T_base_cam` (the
camera's **constant** pose in the base frame, which does not change with the flange; back-projection is
`p_base = T_base_cam @ p_cam`, and **the flange is never read per step**). The entry point is the body-agnostic
[scripts/calibrate/eye_to_hand_calib.py](../../../scripts/calibrate/eye_to_hand_calib.py), installed as
`jiuwensymbiosis-calibrate-eye-to-hand`; both Piper and SO-101 plug in through calibration adapter specs (Piper's
profile is wrist-mounted eye-in-hand, SO-101's is desk-fixed eye-to-hand), and a new device is onboarded by
implementing the calibration-owned adapter wrapper for the `jiuwensymbiosis.calibration.domain.ports` protocol family
with **zero script changes**.

Calibration is an independent boundary inside the root project: it owns the model, the solver, archiving, workflows and
the hardware Ports, does not depend on Agent/SafetyRail, and its code lives in `jiuwensymbiosis/calibration/`.
`jiuwensymbiosis.calibration.integration` provides configuration, the RobotSession lifecycle, adapter identity and
artifact read-back validation. Calibration executes an operator-confirmed controlled trajectory and never modifies the
trajectory or home automatically, nor attaches Agent Rails. The calibration module's tests live in
`tests/unit_tests/calibration/` and run with `pytest tests/unit_tests/calibration/`.

### 7.1 Two device families, two trajectory spaces

- **SO-101** (5-DoF): `trajectory.space: joint` by default (joint space). `--collect-poses` teaches manually with
  `ManualGuidance` in the same session (release the arm torque → support and move the arm → press Enter to record →
  restore torque on exit).
- **Piper** (6-DoF): joint or cartesian. It does not support `ManualGuidance`, so `--collect-poses` falls back to
  moving the arm with an external teach pendant and snapshotting, or you import a self-describing waypoint archive with
  `--import-poses`.

`camera_mount` is the **single source of truth** for how the camera is mounted: the runtime authority is the adapter's
configured `cfg.camera_mount`, which the calibration-owned adapter wrapper then exposes to workflows as
`device.camera_mount`. The current YAML loader still accepts the older `env.cfg.low_level.camera_mount` spelling; it
does not belong to the top-level `calibration:` section:

```yaml
env:
  cfg:
    low_level:
      camera_mount: "eye_to_hand"   # eye_in_hand | eye_to_hand
      camera_serial: "<desk-camera-serial>"
calibration:
  adapter_module: "jiuwensymbiosis.adapters.so101"
  trajectory: { space: joint }
```

### 7.2 Three mutually exclusive modes

```bash
# 1) Collect waypoints through same-session manual teaching (SO-101 ManualGuidance)
jiuwensymbiosis-calibrate-eye-to-hand \
    --config scripts/calibrate/so101_calibrate.yaml \
    --board charuco --squares-x 5 --squares-y 7 --square-size-mm 20.86 --marker-size-mm 15.2 \
    --collect-poses tmp/so101_wp.npz

# 2) Capture automatically along the waypoint trajectory + solve + publish (live, --config is mandatory)
jiuwensymbiosis-calibrate-eye-to-hand \
    --config scripts/calibrate/so101_calibrate.yaml \
    --board charuco --squares-x 5 --squares-y 7 --square-size-mm 20.86 --marker-size-mm 15.2 \
    --auto tmp/so101_wp.npz --n-stations 24 --confirm-estop \
    --out tmp/so101_eye_to_hand.json

# 3) Offline re-solve (two levels of meaning)
#    without --config: only a REVIEW/candidate report the runtime cannot load (no formal calibration)
#    with --config: additionally validate the adapter module/mount/frame + adapter reload smoke; publish only if it passes
jiuwensymbiosis-calibrate-eye-to-hand --replay tmp/so101_eye_to_hand.stations.npz
jiuwensymbiosis-calibrate-eye-to-hand --replay tmp/so101_eye_to_hand.stations.npz \
    --config scripts/calibrate/so101_calibrate.yaml --out tmp/so101_eye_to_hand.json
```

`--collect-poses --import-poses INPUT` connects to no hardware; it only normalises a self-describing waypoint archive
into OUTPUT (it does not guess the units, joint order or pose convention of a bare array).

### 7.3 Safety: abort when ManualGuidance recovery fails

When the `ManualGuidance` context exits it strictly enforces **preset-before-enable**: it first writes the current
joint angles as the goal, then restores torque. A failed preset does **not** re-enable torque (avoiding a jump to a
stale goal), and any failing step raises `ManualGuidanceRecoveryError` and aborts calibration — support the arm by hand,
return it home, and then continue.

### 7.4 Reload re-verification

A formal calibration (schema-2 top-level `T_base_cam`) is written only after **observability returns ACCEPT and a
`load_calibration` reload round-trip smoke test passes on the target adapter**. A REVIEW/candidate result uses a
separate schema (`artifact_kind=eye_to_hand_solve_report`, with the matrix under `candidate.T_base_cam` and **no
top-level `T_base_cam`**) that the runtime loader cannot load — with `--out result.json` the candidate is written to
`result.candidate.json`, so the formal path is never overwritten.

### 7.5 Observability with fixed, overridable thresholds

`jiuwensymbiosis.calibration.domain.quality.observability_report` assesses excitation quality from relative motion.
The first version uses fixed thresholds (override them under `calibration.observability` in
`scripts/calibrate/<adapter>_calibrate.yaml`; same-named CLI options take precedence): relative rotation ≥5°, ≥2 valid
relative rotation axes, ≥15° between the two axes, maximum relative rotation ≥20°, maximum translation baseline
≥30 mm, and a duplicate pose (rotation <2° and translation <5 mm) means REVIEW. The SVD condition number is reported
only and does not gate ACCEPT.

## 8. Integrate calibration workflows and the workbench wizard

Dependencies run one way (`calibration → core`). Core modules and hardware adapters must not import
`jiuwensymbiosis.calibration`. The workbench defers calibration imports until the tool is used so pages can load
without calibration dependencies.

Hosts can call three functions from `jiuwensymbiosis.calibration` without starting the CLI.

- `collect_waypoints(device, ...)` reads teaching commands from the terminal by default. To run without a terminal, pass a
  `prompt_fn` callback that accepts the prompt text. Return an empty string to record the current pose.
  Return `"q"` or `None` to finish.
- `execute_calibration(device, waypoint_archive, ...)` follows the waypoints in an archive.
  `replay_calibration(station_archive, ...)` recomputes the solution offline from a station archive.
  Neither reads terminal input.

For a new robot, export `CALIBRATION_ADAPTER_SPEC` from `jiuwensymbiosis/calibration/adapters/<name>.py`.
To make it available in the workbench wizard, add a `profiles.<name>` entry to
[calibration_profiles.yaml](../../../jiuwensymbiosis_gui/workbench/data/calibration_profiles.yaml).
Declare `profile.trajectory.space` there. Settings in `env_overrides` apply to the hardware or Env only during
the calibration session. For example, you can widen joint limits, use the initial pose as home, or clear the
previous calibration path.
