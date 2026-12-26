# Configuration Directory (`configs/`)

This directory holds declarative runtime configuration files (YAML / JSON) for source checkouts, organized by subsystem:

```text
configs/
├── robots/             # Per-body hardware/runtime configs + calibration/ artifacts
│   ├── piper/
│   ├── so101/
│   └── cruzr/
└── simulators/         # Local asset paths (assets.yaml, gitignored) and collision/planning profiles
```

## Boundaries

- **Only declarative runtime configs belong here.**
- Local machine overrides (`*.local.yaml`) and freshly generated calibration outputs under `configs/robots/*/calibration/` (such as `*.local.json`, `*_eye_in_hand.json`, `*_eye_to_hand.json`, `*.stations.npz`, `*.bak`) are gitignored; only shipped baseline `*_calib.json` / `*_camera_calib.json` files are tracked.

## Selecting a verified calibration

Runtime selection is explicit. Keep the shipped YAML on its baseline and select a local YAML copy
beside it for your device. A newer file in the same directory never overrides that choice automatically.

| Producer | Default file relative to the robot YAML | How to activate it after verification |
| --- | --- | --- |
| Piper CLI | `calibration/piper_calib.local.json` | Set `env.cfg.low_level.calib_path` in `piper.local.yaml` |
| Piper workbench | `calibration/piper_eye_in_hand.json` | Update `calib_path` in the local YAML as described below |
| SO-101 workbench | `calibration/so101_eye_to_hand.json` | Update `calib_path` in the local YAML as described below |
| Cruzr CLI | `calibration/cruzr_camera_calib.local.json` | Set `env.cfg.low_level.camera_calib_path` in `cruzr.local.yaml` |

In the workbench, **启用这份标定** updates an existing `env.cfg.low_level.calib_path` in the selected
local YAML. If the key is missing, as in the Piper wheel template, add `calib_path` under
`env.cfg.low_level` manually and set it to the saved file. For SO-101 CLI instructions, see the
[SO-101 calibration guide](../docs/en/how-to/calibrate-so101-hand-eye.md).

## Migrating existing configurations / 迁移已有配置

Change `--config configs/<body>/<body>.yaml` to `--config configs/robots/<body>/<body>.yaml`.
Copy custom YAML files into the new body directory and place their calibration files in
`calibration/` beside the YAML. Update `calib_path` or `camera_calib_path` relative to
the YAML file. For wheel installs, apply the same layout under `~/.jiuwensymbiosis/gui/configs/`.
Existing user files are not moved automatically. Verify the selected calibration before use.

将启动参数改为 `--config configs/robots/<本体>/<本体>.yaml`。自定义 YAML 请复制到新本体目录，
标定文件放入同级的 `calibration/` 子目录，并按 YAML 所在位置更新 `calib_path` 或
`camera_calib_path`。使用 wheel 时，在 `~/.jiuwensymbiosis/gui/configs/` 下按相同结构迁移。
程序不会自动搬移用户文件。使用前请核对实际选用的标定文件。
