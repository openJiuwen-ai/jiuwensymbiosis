# 记录和回放空间观测证据

执行 `pip install -e ".[spatial-memory]"` 安装离线检查工具。在 Linux/NVIDIA 环境打开工作台，启动 Genesis 后台，加载带 MOZ1 的场景并等待就绪。记录器连接已有后台，在结束时释放连接。[仿真指南](simulaiton-guide.md)

```bash
run=outputs/spatial-memory/room
jiuwensymbiosis-memory capture "$run/capture" --map-frame room-world --frames 30
```

下面的示例检测器按 RGB 阈值标记亮区，其参数为一个字节的阈值。回放将参数和词表的摘要、检测设置及掩码写到 `prepared/detections/` 下的逐帧编号目录。识别真实物体时可换成自己的 Discovery 检测器，并记录所用模型的来源。

```bash
python - "$run" <<'PYTHON'
import hashlib
import sys
from pathlib import Path

from jiuwensymbiosis.spatial.evidence.observation import Detection, Detections, canonical
from jiuwensymbiosis.spatial.reconstruction.replay import replay


class BrightRegions:
    def detect(self, rgb):
        threshold = 200
        label = "bright-region"
        mask = (rgb > threshold).all(axis=2)
        instances = (Detection("bright", label, 1.0, mask),) if mask.any() else ()
        return Detections(instances, canonical({
            "model_id": "rgb-threshold-v1",
            "weights_sha256": hashlib.sha256(bytes([threshold])).hexdigest(),
            "vocabulary_sha256": hashlib.sha256(label.encode()).hexdigest(),
            "inference": {"min_channel_exclusive": threshold},
        }))


run = Path(sys.argv[1])
replay(run / "capture", run / "prepared", detector=BrightRegions(), write_report=False)
PYTHON
```

```bash
jiuwensymbiosis-memory replay "$run/capture" "$run/result" --detections "$run/prepared/detections" --evidence-root "$run"
jiuwensymbiosis-memory status "$run/result/memory.sqlite"
jiuwensymbiosis-memory query "$run/result/memory.sqlite" --label chair
jiuwensymbiosis-memory visualize "$run/result/memory.sqlite" "$run/view.html" --sequence "$run/capture" --evidence-root "$run"
```

采集时每帧保存 RGB-D 和对应相机位姿。默认采集 10 帧，要求底盘停稳，两帧之间等待 0.5 秒。深度步长默认 4，可选 4–32。`--allow-motion` 允许在底盘运动时记录同步帧，`--state-dir` 指定后台套接字目录。中断后可按 `sequence.json` 回放已经提交的帧。

回放需要已保存的逐帧检测包，每个编号目录包含 `detections.json` 和 `masks.npz`，可通过 `frame_files.write_detections` 写出。Python 调用方也可通过 `Discovery` 接口提供检测器。本批不分发推理权重。请按所用模型和数据的授权条件使用。

默认回放会保存对源帧的引用。证据根目录默认为输出目录的父目录，必须包含序列的每个帧目录及其引用的 RGB-D 数据。例如，帧在 `$run/capture`、输出在 `$run/results/trial` 时，默认根为 `$run/results`。请显式指定两者的共同上级目录：

```bash
jiuwensymbiosis-memory replay "$run/capture" "$run/results/trial" --detections "$run/prepared/detections" --evidence-root "$run"
```

如果每帧自带 RGB-D 数据，也可以改用 `--inline-payload`，将默认根目录外的序列直接导入 SQLite。

输出目录须为新目录。数据库引用源帧，并引用复制到结果目录的掩码。回放和导出查看页时，使用 `--evidence-root` 指定共同的运行目录；搬迁时保留各目录的相对位置。`--inline-payload` 将数组写入 SQLite，结果目录仍保留检测副本和报告。写入失败时，数据库和失败记录保留已经提交的帧；重试请选择新输出目录。`--no-report` 跳过图片和 HTML。展示失败会在数据库回读校验后记入摘要。

使用本地外观特征时安装 `.[spatial-memory-appearance]`，通过 `--appearance` 选择 `clip`、`dinov3-cls` 或 `dinov3-patch`。`--appearance-model` 指向包含权重、`config.json` 和 `preprocessor_config.json` 的目录。`--appearance-sha256` 校验模型清单，`--device cpu` 选择 CPU，`--appearance-weight` 默认 0.15。

查看页使用中文控件。`--snapshot` 用 Matplotlib 另存 PNG。`--telemetry` 读取含采集时间及机器人位置的 JSON 轨迹；`--navigation` 读取含二维可通行掩码、XY 原点及标量分辨率的 NPZ。`query --near X Y Z` 以米为单位，默认半径 1 米；用 `entity DATABASE ENTITY_ID` 读取实体记录。

`evaluate SUMMARY ANNOTATIONS` 使用 JSON 标注。提供 `schema_version: 1`、具名 `reviewer`，以及摘要中的 `sequence_manifest_sha256`、`evidence_sha256`。至少包含一项标注。`pairs` 各项含 `first`、`second`（均含从零开始的 `frame` 和字符串 `local_id`）及 `relation`（`same` 或 `different`）。`labels` 各项含 `frame`、`local_id` 和非空 `acceptable_labels` 列表。命令成功时将 JSON 写入标准输出；参数错误或运行失败返回非零退出码。
