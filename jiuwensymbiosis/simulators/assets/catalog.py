"""Offline catalog of simulation profiles and external asset sources."""

from dataclasses import asdict, dataclass
from typing import Any, Literal

INTERIORAGENT_REPO_ID = "spatialverse/InteriorAgent"
INTERIORAGENT_REVISION = "ac599fe2d2285ed0ddfafb70ba56e489462e0650"
INTERIORAGENT_URL = f"https://huggingface.co/datasets/{INTERIORAGENT_REPO_ID}"
MOZ1_OFFICIAL_URL = "https://docs.spirit-ai.com/zh/download/moz-resources.html"
GALBOT_OFFICIAL_URL = "https://github.com/GalaxyGeneralRobotics/galbot_one_golf_description"
JUMPER_OFFICIAL_URL = "https://github.com/KingKongRobotics/jumper"
MICRODUCK_OFFICIAL_URL = "https://github.com/pollen-robotics/microduck_rl"

SourceType = Literal["git_robot", "hf_dataset", "local_import"]


@dataclass(frozen=True)
class AssetItemSpec:
    id: str
    title: str
    profile_id: str
    kind: Literal["robot", "environment"]
    required: bool
    source_type: SourceType
    root_id: str
    scanner: str
    default_folder: str
    approx_size: str
    upstream_url: str
    license_name: str
    license_note: str
    description: str
    capabilities_note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProfileSpec:
    id: str
    title: str
    subtitle: str
    backend: Literal["mujoco", "genesis"]
    hardware_summary: str
    description: str
    item_ids: tuple[str, ...]
    default_prompts: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ASSET_ITEMS: dict[str, AssetItemSpec] = {
    "jumper": AssetItemSpec(
        id="jumper",
        title="Jumper 六足机器人（官方策略）",
        profile_id="mujoco_lite",
        kind="robot",
        required=True,
        source_type="git_robot",
        root_id="jumper",
        scanner="jumper",
        default_folder="jumper",
        approx_size="约 30 MB",
        upstream_url=JUMPER_OFFICIAL_URL,
        license_name="上游开源许可（保留 LICENSE / NOTICE）",
        license_note="从 KingKongRobotics/jumper 固定提交拉取并校验 SHA256。",
        description="MuJoCo 4.0.1 原生步态策略与六足机器人模型，CPU 即可流畅运行。",
        capabilities_note="支持 MuJoCo 步态物理、手动移动、头部相机与 Agent 对话控制。",
    ),
    "microduck": AssetItemSpec(
        id="microduck",
        title="Microduck 双足机器人（官方策略）",
        profile_id="mujoco_lite",
        kind="robot",
        required=True,
        source_type="git_robot",
        root_id="microduck",
        scanner="microduck",
        default_folder="microduck_rl",
        approx_size="约 180 MB",
        upstream_url=MICRODUCK_OFFICIAL_URL,
        license_name="代码/MJCF Apache-2.0；STL 网格 CC BY-NC-SA 4.0",
        license_note="STL 网格仅限非商业用途；出厂策略权重从 HuggingFace 官方仓库逐项校验。",
        description="Pollen Robotics Microduck 双足模型与出厂行走/动作策略包。",
        capabilities_note="支持 MuJoCo 步态物理、踢球/轮滑策略场景、头部相机与 Agent 控制。",
    ),
    "galbot_one_golf": AssetItemSpec(
        id="galbot_one_golf",
        title="Galbot One Golf 轮式双臂人型（开源默认）",
        profile_id="genesis_nyx",
        kind="robot",
        required=True,
        source_type="git_robot",
        root_id="galbot_one_golf",
        scanner="galbot_one_golf",
        default_folder="galbot_one_golf",
        approx_size="约 9.5 MB",
        upstream_url=GALBOT_OFFICIAL_URL,
        license_name="Apache-2.0",
        license_note="来自 GalaxyGeneralRobotics 官方开源描述仓，直接包含 URDF、PBR GLB 视觉网格与 STL 碰撞网格。",
        description="开源全向轮双臂人型机器人模型，无需 Isaac Sim 转换，下载即加载。",
        capabilities_note="开箱支持 Genesis / Nyx 姿态检视（固定底座预览与关节结构核验）。",
    ),
    "interioragent": AssetItemSpec(
        id="interioragent",
        title="InteriorAgent 写实室内场景库（备选）",
        profile_id="genesis_nyx",
        kind="environment",
        required=False,
        source_type="hf_dataset",
        root_id="interioragent",
        scanner="content_tree",
        default_folder="InteriorAgent",
        approx_size="约 14 GB（HF 官方完整下载）",
        upstream_url=INTERIORAGENT_URL,
        license_name="InteriorAgent Terms of Use",
        license_note="从 HuggingFace 官方仓库完整拉取；使用须遵守上游 InteriorAgent 使用条款。",
        description="25 套高精度室内 USD 房屋场景，自动配置 interioragent 材质转换规则与 Nyx 光追照明。",
        capabilities_note="支持 Nyx 光追室内漫游、自由观察视角、物体点选与 MOZ1 室内场景组合。",
    ),
    "moz1": AssetItemSpec(
        id="moz1",
        title="MOZ1 轮式双臂人型（本地授权导入）",
        profile_id="genesis_nyx",
        kind="robot",
        required=False,
        source_type="local_import",
        root_id="spiritai",
        scanner="spiritai",
        default_folder="SpiritAIAssets/Robots",
        approx_size="本地目录导入",
        upstream_url=MOZ1_OFFICIAL_URL,
        license_name="千寻智能专有许可（不提供公开再分发）",
        license_note="官方资源未采用开源再分发协议；请自行获取授权资产包后在此导入包含 URDF 的本地目录。",
        description="千寻智能 MOZ1 机器人，导入本地已准备好的 SpiritAI 资产目录后自动校验登记。",
        capabilities_note="支持 Genesis 底盘物理移动、头部/双腕相机与室内场景 Agent 导航。",
    ),
}

PROFILES: dict[str, ProfileSpec] = {
    "mujoco_lite": ProfileSpec(
        id="mujoco_lite",
        title="Profile 1 · 轻量仿真（MuJoCo）",
        subtitle="CPU 友好 · Mac / Linux 通用 · 几分钟跑通物理与 Agent 控制",
        backend="mujoco",
        hardware_summary="无需 NVIDIA GPU，普通 Linux / macOS 笔记本即可运行。",
        description="基于 MuJoCo 4.0.1 经典物理与官方 ONNX 步态策略，一键下载 Jumper 与 Microduck 后即可体验画面、手动控制与 Agent 对话驱动。",
        item_ids=("jumper", "microduck"),
        default_prompts=(
            "用头部相机看看前方有什么",
            "向前走两步并停稳",
            "原地逆时针旋转 30 度",
        ),
    ),
    "genesis_nyx": ProfileSpec(
        id="genesis_nyx",
        title="Profile 2 · 写实室内仿真（Genesis / Nyx）",
        subtitle="NVIDIA GPU 光追渲染 · 开源轮式人型 + 室内写实场景",
        backend="genesis",
        hardware_summary="完整渲染与资产加载需要 Linux x86_64 + 支持 CUDA 13.0 / OptiX / NVENC 的 NVIDIA GPU。",
        description=(
            "默认内置 Apache-2.0 开源轮式人型 Galbot One Golf（约 9.5 MB，下载即检视），"
            "并按需备选 HuggingFace 官方完整 InteriorAgent 室内场景库与本地 MOZ1 导入。"
        ),
        item_ids=("galbot_one_golf", "interioragent", "moz1"),
        default_prompts=(
            "查询当前场景和机器人状态",
            "用头部相机看看前方有什么",
            "向前移动 30 厘米",
        ),
    ),
}
