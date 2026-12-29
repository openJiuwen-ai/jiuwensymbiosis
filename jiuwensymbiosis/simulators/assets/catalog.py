"""Single source of truth for simulation asset identity, pinned revisions, manifests, and presets.

Pure standard-library leaf module (no imports from other repository modules) so standalone ``-I``
entry points, preflight checks, scanners, fetchers, and UI views share one canonical catalog.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, TypedDict

SourceType = Literal["git_robot", "hf_dataset", "local_import"]


class ArenaRelease(TypedDict):
    repo: str
    revision: str
    files: dict[str, str]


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
    short_name: str = ""
    import_hint: str = ""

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


@dataclass(frozen=True)
class LaunchPresetSpec:
    scene_item: str | None
    robot_mode: str
    label: str
    card_title: str
    thumbnail_key: str
    robot_item: str | None = None
    prompts: tuple[str, ...] | None = None


@dataclass(frozen=True)
class GitRobotSpec:
    github_repo: str
    revision: str
    robot_mode: str
    name: str
    category: str
    preview_mode: str
    required_files: dict[str, str]
    base_sparse_patterns: tuple[str, ...]
    options: dict[str, Any] = field(default_factory=dict)
    policy_entry: str | None = None
    bundle_manifest: str | None = None
    file_digests: dict[str, str] = field(default_factory=dict)
    urdf_probe_role: str | None = None
    fetch_policies_on_clone: bool = False
    has_exports: bool = False

    @property
    def official_url(self) -> str:
        return f"https://github.com/{self.github_repo}"

    @property
    def git_url(self) -> str:
        return f"{self.official_url}.git"

    def sparse_patterns(
        self,
        *,
        export_files: Callable[[], Iterator[tuple[str, str, str, str]]] | None = None,
    ) -> list[str]:
        patterns = list(self.base_sparse_patterns)
        if self.has_exports:
            items = export_files() if export_files is not None else jumper_export_files()
            patterns.extend("/" + rel for _, _, rel, _ in items)
        return patterns


# --- Pinned upstream policy manifests & digests ---

MICRODUCK_POLICY_REPO = "pollen-robotics/microduck-policies"
MICRODUCK_REVISION = "236d1835b03ac7b45d962efbf2fe3a6940206112"
MICRODUCK_FILES: dict[str, str] = {
    "manifest.json": "5c6a73f95f388f131aaef570f6113f0d36b84a72d5755662cd57e67adf7fd24c",
    "velstand.onnx": "ce894d30b3343036d499bfac1102bdaa58d59a21c1b58401ecb70fb6a2f63e0a",
    "alpha_walking.onnx": "e36332d383997d51401897734cd3e79cf5038406feddb18b4d57ecfb141daa6c",
    "alpha_stand.onnx": "1569268713e40deea795dd2922dba50d3621e15a872855408b6b1b125b1c094b",
    "alpha_sitstand.onnx": "a6f102d9fd655782ba85bfffe18175c34621da719cffcdd673be7982a06fc254",
    "alpha_ground_pick.onnx": "ffbf5109982ff999b0ba53afe86b9ae731bbec679d67fb7f8ab4c52152c88872",
    "ball_kick_left.onnx": "d6928284dccd3dd61e08bf2f760effa74309fbefd97b2b31afb2a60f526d196a",
    "ball_kick_right.onnx": "147a32c388c6b19111b3ac3b550a9a6dc8b8bf267118af4d8c3712522eedb5af",
    "roulade.onnx": "3d60da08fc13f29c1b57f41977aa898132c0d60042100149d8e775affcbca32b",
    "roller.onnx": "7b581097a9bc4782a695fd7654edb0c565649ad593ae439563ddf4b2b2e8a8c7",
    "roller_crouch.onnx": "a1a084be240469c76ac9d3fa44d4792f16d4b1da60398b3ecd3cfc5e2244d990",
}

JUMPER_MANIFEST = "88a1e061ac17853837063cc3f1b69737042f4372fd931177ee6b4464172a3948"
JUMPER_EXPORTS: dict[str, dict[str, str]] = {
    "dance_waist": {
        "actor.onnx": "0a309f2268b381dc0a74467b3728a7f2fd33090f724580945698b35d395fbaa2",
        "layout.json": "a72321d9179a43b08f46fdb6110ef3ad30c3b72b18463a8b53a0ab11a106789d",
        "waist.motion.trajectory.json": "831467b2cc622230cacd0c532254c2b082ef67b43407a714ec284957b5db781b",
    },
    "ref_free_jump": {
        "actor.onnx": "e5e463dc39360de032d695b0f6be6d73dc0ca59b2e9106430df7b04667357e94",
        "layout.json": "7aef8c1300b0ce8b33bdc5f58dd0ea927870aeba65dab49d4de23247ac62fc0c",
    },
}


def jumper_export_files() -> Iterator[tuple[str, str, str, str]]:
    for mode, files in JUMPER_EXPORTS.items():
        for filename, digest in files.items():
            yield mode, filename, f"tasks/jumper/{mode}/out/example/{filename}", digest


MICRODUCK_ARENA: dict[str, ArenaRelease] = {
    "sprint_2m": {
        "repo": "pollen-robotics/microduck-sprint-2m-reference",
        "revision": "62afcc461f1d4a5ac22bfbff55ce4900c1afba32",
        "files": {
            "policy.onnx": "adbc1594ccfcafa93ecb3872ab985498207b73e4445a36c5b4f58d9d8701b924",
            "manifest.json": "e29481d3cfea399e4bb568dc87c75087fead638a33df888004a60f59a0d3a0a7",
        },
    },
    "hill_climb_1m5": {
        "repo": "pollen-robotics/microduck-hill-climb-1m5-reference",
        "revision": "d319208d92896353f581be754f6325d01f5e3732",
        "files": {
            "policy.onnx": "ea590cadd5c675bc77558e57d17e43ab1b9f084449dd0e811c33077c01f38110",
            "manifest.json": "3249f4e44ccc00488d9dd5941d97ae543a96d17d450f5bec67beb35f5cb4eeaa",
        },
    },
    "roller_sprint_2m": {
        "repo": "pollen-robotics/microduck-roller-sprint-2m-reference",
        "revision": "c72fb92594e8b415487e87dfeed509141afc5e25",
        "files": {
            "policy.onnx": "01edf63a529a8396d46dac62bb427fda1ce67685611e72ddf790bf46f610c82a",
            "manifest.json": "d5b962d4bf30090d352de8445b32483491507a71a71b6708a86c68f18623130a",
        },
    },
    "got_a_talent": {
        "repo": "pollen-robotics/microduck-got-a-talent-reference",
        "revision": "0454fe8a848526338ba6edf72b8358fbf51d6b21",
        "files": {
            "policy.onnx": "332aeaccc5a9b9963e3aa097faa6ea7de325647d17da013f2482cd7e672a93cb",
            "manifest.json": "f6b188ba6a098c3cb1179cbd0be9d344a0725c9b5bfe7e8ebf47d3c71c6946d4",
            "timeline.json": "d4f7e3c0435942c0033371ebf5394379effb326f3fe4e89a6ec74d9a566ca01b",
        },
    },
    "sock_heist_6m": {
        "repo": "pollen-robotics/microduck-sock-heist-6m-reference",
        "revision": "ee81c1368572753528c01ee493c938c6aaac3ed0",
        "files": {
            "policy.onnx": "4325ed736009b307cf1eea81794b8088f4d8d9243dd77202405ef0ae379a5ec9",
            "manifest.json": "5b25a52443a9f6ef39132a855ed5b011206450c8beea35b17e39006c46706a6d",
        },
    },
}

# --- Unified git robot sources, layouts, revisions, and digests ---

MICRODUCK_MODEL_DIR = "src/mjlab_microduck/robot/microduck"
MICRODUCK_POLICY_PATHS: dict[str, str] = {
    "policy_manifest": "policies/manifest.json",
    "walking_policy": "policies/velstand.onnx",
    "policy_reference": "scripts/infer_policy.py",
    "runtime_scene": f"{MICRODUCK_MODEL_DIR}/scene.xml",
}
GALBOT_ONE_GOLF_DIGESTS: dict[str, str] = {
    "LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    "urdf/galbot_one_golf.urdf": "8e7722191495d8b96ca8d64cc5dff918fb9cd673c74b70728641856d757e3b48",
}

GIT_ROBOTS: dict[str, GitRobotSpec] = {
    "jumper": GitRobotSpec(
        github_repo="KingKongRobotics/jumper",
        revision="198686eac0d188815d0943e9fee50de415edc80a",
        robot_mode="jumper",
        name="Jumper",
        category="hexapod",
        preview_mode="jumper",
        required_files={
            "source": "assets/jumper/jumper.xml",
            "policy_bundle": "out/bundle_example/jumper/bundle.json",
            "motor_config": "assets/jumper/motor/motor_config.yaml",
        },
        base_sparse_patterns=("/assets/jumper/", "/out/bundle_example/jumper/", "/LICENSE", "/NOTICE", "/licenses/"),
        policy_entry="assets/jumper/jumper.xml",
        bundle_manifest="out/bundle_example/jumper/bundle.json",
        has_exports=True,
    ),
    "microduck": GitRobotSpec(
        github_repo="pollen-robotics/microduck_rl",
        revision="0daab160d3fb1c2cbaba16a4a19052f36709dd9e",
        robot_mode="microduck",
        name="Microduck",
        category="biped",
        preview_mode="microduck",
        required_files={
            "source": f"{MICRODUCK_MODEL_DIR}/robot_walk.xml",
            "scene": f"{MICRODUCK_MODEL_DIR}/scene_walk.xml",
            "code_license": "LICENSE",
            "model_license": "LICENSE-MODELS.md",
        },
        base_sparse_patterns=(
            f"/{MICRODUCK_MODEL_DIR}/",
            f"/{MICRODUCK_POLICY_PATHS['policy_reference']}",
            "/LICENSE",
            "/LICENSE-MODELS.md",
        ),
        policy_entry=MICRODUCK_POLICY_PATHS["runtime_scene"],
        fetch_policies_on_clone=True,
    ),
    "galbot_one_golf": GitRobotSpec(
        github_repo="GalaxyGeneralRobotics/galbot_one_golf_description",
        revision="2d496b053f0d4e9e2688f59fac66022f447226be",
        robot_mode="inspection",
        name="Galbot One Golf",
        category="wheeled_humanoid",
        preview_mode="urdf",
        required_files={
            "source": "urdf/galbot_one_golf.urdf",
            "genesis_urdf": "urdf/galbot_one_golf.urdf",
            "license": "LICENSE",
        },
        base_sparse_patterns=("/urdf/galbot_one_golf.urdf", "/urdf/meshes/", "/LICENSE", "/README.md"),
        options={"file_meshes_are_zup": False},
        file_digests=GALBOT_ONE_GOLF_DIGESTS,
        urdf_probe_role="genesis_urdf",
    ),
}

REVISIONS: dict[str, tuple[str, str]] = {body: (spec.git_url, spec.revision) for body, spec in GIT_ROBOTS.items()}

INTERIORAGENT_REPO_ID = "spatialverse/InteriorAgent"
INTERIORAGENT_REVISION = "ac599fe2d2285ed0ddfafb70ba56e489462e0650"
INTERIORAGENT_URL = f"https://huggingface.co/datasets/{INTERIORAGENT_REPO_ID}"
MOZ1_OFFICIAL_URL = "https://docs.spirit-ai.com/zh/download/moz-resources.html"

# --- Catalog cards, profiles, and launch presets ---

ASSET_ITEMS: dict[str, AssetItemSpec] = {
    "jumper": AssetItemSpec(
        id="jumper",
        short_name="Jumper",
        title="Jumper 六足机器人（官方策略）",
        profile_id="mujoco_lite",
        kind="robot",
        required=True,
        source_type="git_robot",
        root_id="jumper",
        scanner="jumper",
        default_folder="jumper",
        approx_size="约 30 MB",
        upstream_url=GIT_ROBOTS["jumper"].official_url,
        license_name="上游开源许可（保留 LICENSE / NOTICE）",
        license_note="从 KingKongRobotics/jumper 固定提交拉取并校验 SHA256。",
        description="MuJoCo 4.0.1 原生步态策略与六足机器人模型，CPU 即可流畅运行。",
        capabilities_note="支持 MuJoCo 步态物理、手动移动、头部相机与 Agent 对话控制。",
        import_hint="选择包含 assets/jumper/jumper.xml 的 Jumper 目录。",
    ),
    "microduck": AssetItemSpec(
        id="microduck",
        short_name="Microduck",
        title="Microduck 双足机器人（官方策略）",
        profile_id="mujoco_lite",
        kind="robot",
        required=True,
        source_type="git_robot",
        root_id="microduck",
        scanner="microduck",
        default_folder="microduck_rl",
        approx_size="约 180 MB",
        upstream_url=GIT_ROBOTS["microduck"].official_url,
        license_name="代码/MJCF Apache-2.0；STL 网格 CC BY-NC-SA 4.0",
        license_note="STL 网格仅限非商业用途；出厂策略权重从 HuggingFace 官方仓库逐项校验。",
        description="Pollen Robotics Microduck 双足模型与出厂行走/动作策略包。",
        capabilities_note="支持 MuJoCo 步态物理、踢球/轮滑策略场景、头部相机与 Agent 控制。",
        import_hint="选择包含 src/mjlab_microduck/robot/microduck/scene.xml 和 policies 的 Microduck 目录。",
    ),
    "galbot_one_golf": AssetItemSpec(
        id="galbot_one_golf",
        short_name="Galbot",
        title="Galbot One Golf 轮式双臂人型（开源默认）",
        profile_id="genesis_nyx",
        kind="robot",
        required=True,
        source_type="git_robot",
        root_id="galbot_one_golf",
        scanner="galbot_one_golf",
        default_folder="galbot_one_golf",
        approx_size="约 9.5 MB",
        upstream_url=GIT_ROBOTS["galbot_one_golf"].official_url,
        license_name="Apache-2.0",
        license_note="来自 GalaxyGeneralRobotics 官方开源描述仓，直接包含 URDF、PBR GLB 视觉网格与 STL 碰撞网格。",
        description="开源全向轮双臂人型机器人模型，无需 Isaac Sim 转换，下载即加载。",
        capabilities_note="开箱支持 Genesis / Nyx 姿态检视（固定底座预览与关节结构核验）。",
        import_hint="选择包含 urdf/galbot_one_golf.urdf 的目录。",
    ),
    "interioragent": AssetItemSpec(
        id="interioragent",
        short_name="InteriorAgent",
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
        license_note="须事先获批，仅限非商业研究与教育，禁止转发全部或部分数据，发表成果须引用。",
        description="25 套高精度室内 USD 房屋场景，自动配置 interioragent 材质转换规则与 Nyx 光追照明。",
        capabilities_note="支持 Nyx 光追室内漫游、自由观察视角、物体点选与 MOZ1 室内场景组合。",
        import_hint="选择包含 kujiale_XXXX 场景文件夹的 InteriorAgent 目录。",
    ),
    "moz1": AssetItemSpec(
        id="moz1",
        short_name="MOZ1",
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
        import_hint="选择包含 moz1/config.yaml 和导出 URDF 的 Robots 目录，也可填写 moz1 目录。",
    ),
}

PROFILES: dict[str, ProfileSpec] = {
    "mujoco_lite": ProfileSpec(
        id="mujoco_lite",
        title="Profile 1 · 轻量仿真（MuJoCo）",
        subtitle="CPU 友好 · Mac / Linux 通用",
        backend="mujoco",
        hardware_summary="无需 NVIDIA GPU，普通 Linux / macOS 笔记本即可运行。",
        description="基于 MuJoCo 4.0.1 经典物理与官方 ONNX 步态策略，一键下载 Jumper 与 Microduck 后即可体验画面、手动控制与 Agent 对话驱动。",
        item_ids=("jumper", "microduck"),
        default_prompts=("用头部相机看看前方有什么", "向前走两步并停稳", "原地逆时针旋转 30 度"),
    ),
    "genesis_nyx": ProfileSpec(
        id="genesis_nyx",
        title="Profile 2 · 写实室内仿真（Genesis / Nyx）",
        subtitle="NVIDIA GPU 光追渲染",
        backend="genesis",
        hardware_summary="完整渲染与资产加载需要 Linux x86_64 + 支持 CUDA 13.0 / OptiX / NVENC 的 NVIDIA GPU。",
        description=(
            "默认推荐下载 Apache-2.0 开源轮式人型 Galbot One Golf（约 9.5 MB，下载即检视），"
            "并按需备选 HuggingFace 官方完整 InteriorAgent 室内场景库与本地 MOZ1 导入。"
        ),
        item_ids=("galbot_one_golf", "interioragent", "moz1"),
        default_prompts=("查询当前场景和机器人状态", "用头部相机看看前方有什么", "向前移动 30 厘米"),
    ),
}

LAUNCH_PRESETS: dict[str, tuple[LaunchPresetSpec, ...]] = {
    "mujoco_lite": (
        LaunchPresetSpec(
            "microduck",
            "microduck",
            "Microduck · 官方步态策略",
            "Microduck 双足步态",
            "microduck",
            prompts=("用头部相机看看前方有什么", "描述头部画面里能看到什么"),
        ),
        LaunchPresetSpec("jumper", "jumper", "Jumper · 官方步态策略", "Jumper 六足步态", "jumper"),
        LaunchPresetSpec(None, "inspection", "MuJoCo · 动态物理演示", "动态物理演示", "mujoco-demo", prompts=()),
    ),
    "genesis_nyx": (
        LaunchPresetSpec(
            "interioragent",
            "moz1_wheels",
            "InteriorAgent 室内场景 + MOZ1 底盘物理",
            "室内移动与探索",
            "interioragent-moz1",
            robot_item="moz1",
        ),
        LaunchPresetSpec(
            "interioragent",
            "inspection",
            "InteriorAgent · Nyx 室内场景漫游",
            "写实室内漫游",
            "interioragent",
            prompts=("查询当前场景状态",),
        ),
        LaunchPresetSpec(
            "galbot_one_golf",
            "inspection",
            "Galbot One Golf · URDF 姿态检视",
            "Galbot 姿态检视",
            "galbot_one_golf",
            prompts=("查询当前机器人状态",),
        ),
        LaunchPresetSpec("moz1", "moz1_wheels", "MOZ1 · 底盘物理", "MOZ1 底盘移动", "moz1"),
        LaunchPresetSpec(
            None,
            "inspection",
            "Genesis · 动态物理演示",
            "动态物理演示",
            "genesis-demo",
            prompts=("查询当前场景状态",),
        ),
    ),
}

_EXTRA_ROBOT_MODES: dict[str, str] = {"interioragent": "inspection", "moz1": "moz1_wheels"}


def git_robot_ids() -> tuple[str, ...]:
    return tuple(GIT_ROBOTS)


def asset_backend(item_id: str) -> Literal["mujoco", "genesis"]:
    return PROFILES[ASSET_ITEMS[item_id].profile_id].backend


def robot_mode_for(item_id: str) -> str:
    if item_id in GIT_ROBOTS:
        return GIT_ROBOTS[item_id].robot_mode
    return _EXTRA_ROBOT_MODES[item_id]


def root_entry(item_id: str, path: Path) -> dict[str, Any]:
    spec = ASSET_ITEMS[item_id]
    entry: dict[str, Any] = {
        "id": spec.root_id,
        "path": str(path.expanduser().resolve()),
        "scanner": spec.scanner,
    }
    if item_id == "interioragent":
        entry["material_rules"] = "interioragent"
        entry["families"] = {".": {"kind": "environment", "preview_depth": 2}}
    return entry


def is_runnable_asset(item_id: str, asset: Any) -> bool:
    if item_id in GIT_ROBOTS:
        return bool(asset.preview_mode == GIT_ROBOTS[item_id].preview_mode)
    if item_id == "interioragent":
        return bool(asset.kind == "environment" and asset.preview_mode == "static_usd")
    if item_id == "moz1":
        return bool(asset.kind == "robot" and asset.category == "moz1" and asset.preview_mode == "urdf")
    return False


def policy_sources(
    body: str,
    *,
    revision: str | None = None,
    export_files: Callable[[], Iterator[tuple[str, str, str, str]]] | None = None,
) -> Iterator[tuple[str, str, str]]:
    if body == "jumper":
        spec = GIT_ROBOTS["jumper"]
        pinned = spec.revision if revision is None else revision
        items = export_files() if export_files is not None else jumper_export_files()
        for _, _, relative, digest in items:
            yield relative, f"https://raw.githubusercontent.com/{spec.github_repo}/{pinned}/{relative}", digest
        return
    if body != "microduck":
        return
    for name, digest in MICRODUCK_FILES.items():
        yield (
            f"policies/{name}",
            f"https://huggingface.co/{MICRODUCK_POLICY_REPO}/resolve/{MICRODUCK_REVISION}/{name}",
            digest,
        )
    for name, release in MICRODUCK_ARENA.items():
        for filename, digest in release["files"].items():
            url = f"https://huggingface.co/{release['repo']}/resolve/{release['revision']}/{filename}"
            yield f"policies/arena/{name}/{filename}", url, digest


def build_candidate_presets(
    profile_id: str,
    items_state: Mapping[str, Mapping[str, Any]],
    *,
    platform: str | None = None,
) -> list[dict[str, Any]]:
    profile = PROFILES[profile_id]
    current_platform = sys.platform if platform is None else platform
    strip_prompts = profile.backend == "genesis" and current_platform != "linux"
    candidates: list[dict[str, Any]] = []
    for preset in LAUNCH_PRESETS[profile_id]:
        if preset.scene_item is not None and not items_state[preset.scene_item]["installed"]:
            continue
        if preset.robot_item is not None and not items_state[preset.robot_item]["installed"]:
            continue
        candidates.append(
            {
                "backend": profile.backend,
                "scene_id": "demo" if preset.scene_item is None else items_state[preset.scene_item]["sample_scene_id"],
                "robot_mode": preset.robot_mode,
                "robot_id": "" if preset.robot_item is None else items_state[preset.robot_item]["sample_scene_id"],
                "label": preset.label,
                "card_title": preset.card_title,
                "thumbnail_key": preset.thumbnail_key,
                "prompts": ()
                if strip_prompts
                else (profile.default_prompts if preset.prompts is None else preset.prompts),
            }
        )
    return candidates
