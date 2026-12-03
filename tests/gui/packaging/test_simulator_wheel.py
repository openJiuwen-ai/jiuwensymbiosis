"""Installed simulator assets, imports, and browser routes from local wheels."""

import sys


def test_installed_assets_cli_and_index(installed_wheel, run, tmp_path):
    assets_probe = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
root = Path(sys.argv[1])
user_dir = Path.cwd() / "user"
Path.home = classmethod(lambda cls: user_dir)
import yaml
from jiuwensymbiosis.simulators.assets import AssetLibrary, build_index, initialize_config, load_config
from jiuwensymbiosis.simulators.assets import config as asset_config
assert Path(asset_config.__file__).is_relative_to(root)
config_path = asset_config.default_config_path()
assert config_path == user_dir / ".jiuwensymbiosis/simulators/configs/simulators/assets.yaml"
assert not config_path.exists()
initialize_config()
assert load_config().index == AssetLibrary().index
source = user_dir / "assets/background/room/demo/background.usda"
source.parent.mkdir(parents=True)
source.write_text('#usda 1.0\\n')
data = yaml.safe_load(config_path.read_text())
data["roots"][0]["path"] = str(user_dir / "assets")
config_path.write_text(yaml.safe_dump(data))
assert build_index(load_config())["total"] == 1
library = AssetLibrary()
assert library.index.is_relative_to(user_dir)
assert library.resolve(library.search().items[0].id).paths["source"] == source
assert not (root / "outputs").exists()
assert not (root / "configs").exists()
"""
    run([sys.executable, "-I", "-c", assets_probe, str(installed_wheel)])
    assets_cli = installed_wheel / "jiuwensymbiosis/simulators/assets"
    run(
        [sys.executable, "-I", str(assets_cli), "init-config"],
        environment={"JIUWENSYMBIOSIS_SIMULATOR_HOME": str(tmp_path / "custom-data")},
    )
    assert (tmp_path / "custom-data/configs/simulators/assets.yaml").is_file()
    isolated_probe = """
import sys
sys.path.insert(0, sys.argv[1])
import assets
assert not {"jiuwensymbiosis", "openjiuwen", "torch", "genesis", "pxr"} & sys.modules.keys()
"""
    run([sys.executable, "-I", "-c", isolated_probe, str(assets_cli.parent)])


def test_installed_simulator_imports_are_isolated(installed_wheel, run):
    motion_probe = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from jiuwensymbiosis.simulators.genesis import OrbitCamera, PreviewSettings
from jiuwensymbiosis.simulators.genesis import omni_base
from jiuwensymbiosis.simulators.common import base_motion
root = Path(sys.argv[1])
assert Path(base_motion.__file__).is_relative_to(root)
assert Path(omni_base.__file__).is_relative_to(root)
base_motion.validate_move(0.1, 0.2, 0.3)
omni_base.validate_twist(0.1, 0.1, 0.1)
assert OrbitCamera().snapshot()["up"] == [0.0, 0.0, 1.0]
assert PreviewSettings().dt > 0
assert "genesis" not in sys.modules
"""
    run([sys.executable, "-I", "-c", motion_probe, str(installed_wheel)])

    scene_probe = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from jiuwensymbiosis.simulators.genesis import appearance, material_baking, material_repair, material_surface, source_lighting, usd_probe
from jiuwensymbiosis.simulators.genesis.material_rules import interioragent
root = Path(sys.argv[1])
for module in (appearance, material_baking, material_repair, material_surface, interioragent, source_lighting, usd_probe):
    assert Path(module.__file__).is_relative_to(root)
for path in (appearance.PROFILE_PATH, source_lighting.PROFILE_PATH):
    assert path.is_relative_to(root) and path.is_file()
assert appearance.load_appearance_profile("unlisted").color_management.tone_mapper == "reinhard"
assert source_lighting.load_source_lighting(root / "not-needed.usda", "unlisted") is None
assert "genesis" not in sys.modules
"""
    run([sys.executable, "-I", "-c", scene_probe, str(installed_wheel)])
    # A standalone entry must also work with no source checkout or core import.
    standalone_probe = """
import sys
sys.path.insert(0, sys.argv[1])
import usd_probe
from scene_catalog import material_rules_for_asset
from types import SimpleNamespace
assert material_rules_for_asset(SimpleNamespace(asset=SimpleNamespace(material_rules="interioragent")))
assert not material_rules_for_asset(SimpleNamespace(asset=SimpleNamespace(root_id="interioragent")))
assert not {"jiuwensymbiosis", "openjiuwen", "torch", "genesis", "pxr"} & sys.modules.keys()
sys.argv = ["usd_probe", "--help"]
usd_probe.main()
"""
    assert "--inventory" in run(
        [sys.executable, "-I", "-c", standalone_probe, str(installed_wheel / "jiuwensymbiosis/simulators/genesis")]
    )

    media_probe = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
root = Path(sys.argv[1])
from jiuwensymbiosis.simulators.common import preview
from jiuwensymbiosis.simulators.common import stream
from jiuwensymbiosis.simulators.genesis import robot_cameras, robot_materials
from jiuwensymbiosis.simulators.common import startup_diagnostics
for module in (preview, stream, robot_cameras, robot_materials, startup_diagnostics):
    assert Path(module.__file__).is_relative_to(root)
assert preview._WORKER.is_relative_to(root) and preview._WORKER.is_file()
assert (preview._WORKER.parent / "web/assets/metrics.mjs").is_file()
assert not {"genesis", "torch", "gs_nyx", "aiortc", "av"} & sys.modules.keys()
"""
    run([sys.executable, "-I", "-c", media_probe, str(installed_wheel)])
    worker_probe = """
import sys
sys.path.insert(0, sys.argv[1])
import worker
assert not {"jiuwensymbiosis", "openjiuwen", "torch", "genesis", "gs_nyx", "av"} & sys.modules.keys()
"""
    run([sys.executable, "-I", "-c", worker_probe, str(installed_wheel / "jiuwensymbiosis/simulators/common")])


def test_installed_viewer_routes_and_agent_outputs(installed_wheel, run):
    gui_simulator_probe = """
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
os.environ.pop("JIUWENSYMBIOSIS_SIMULATOR_HOME", None)
sys.path.insert(0, sys.argv[1])
root = Path(sys.argv[1])
user_dir = Path.cwd() / "simulator-user"
Path.home = classmethod(lambda cls: user_dir)
from jiuwensymbiosis.simulators.common import agent
from jiuwensymbiosis.simulators.common import vision
from jiuwensymbiosis.agent.config import ModelSpec
from jiuwensymbiosis.simulators.common.web.routes import install_simulation_routes
from fastapi import FastAPI
from fastapi.testclient import TestClient
assets = root / "jiuwensymbiosis/simulators/common/web/assets"
for filename in ("viewer.html", "viewer.css", "viewer.js", "navigation.mjs", "selection.mjs", "policy-controls.mjs", "workbench.css"):
    assert (assets / filename).stat().st_size > 0, filename
result = vision.save_result({"jpeg": b"filesystem-probe"}, "probe", model="stub", duration_s=0)
assert vision.OUTPUT_DIR.is_relative_to(user_dir)
assert vision.latest_result()["id"] == result["id"]
preview = SimpleNamespace(status=lambda: {"state": "ready", "cameras": []})
class ProbeAgent:
    deep_config = SimpleNamespace(auto_create_workspace=True)

    async def invoke(self, inputs):
        assert self.deep_config.auto_create_workspace is False
        return {"output": "probe"}

with patch.object(agent, "_simulation_model", return_value=object()), patch.object(agent, "build_robot_agent", return_value=ProbeAgent()):
    result = agent.run_agent_query(preview, ModelSpec(), "probe", actions_enabled=False)
assert result["reply"] == "probe"
output = user_dir / ".jiuwensymbiosis/simulators/outputs/genesis-agent"
assert (output / (result["id"] + ".json")).is_file()
app = FastAPI()
install_simulation_routes(app)
with TestClient(app) as client:
    assert client.get("/genesis/viewer").status_code == 200
    assert client.get("/genesis/assets/viewer.js").status_code == 200
assert not (root / "outputs").exists()
assert not {"genesis", "torch", "gs_nyx", "aiortc", "av"} & sys.modules.keys()
"""
    run([sys.executable, "-I", "-c", gui_simulator_probe, str(installed_wheel)])
