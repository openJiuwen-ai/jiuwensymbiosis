"""Nyx material overrides can be checked without USD."""

import pytest


@pytest.mark.parametrize("transmissive", [True, False])
def test_native_glass_sets_supported_double_sided_material(tmp_path, monkeypatch, transmissive):
    import sys
    from enum import IntFlag
    from types import SimpleNamespace

    flags = IntFlag(
        "Properties",
        {
            name: 1 << i
            for i, name in enumerate(
                [
                    "Opacity",
                    "Sidedness",
                    "NormalMode",
                    "AlbedoColor",
                    "Transmission",
                    "IOR",
                    "Thickness",
                    "PerceptualRoughness",
                    "Metalness",
                ]
            )
        },
    )

    class Material:
        def set_properties(self, value):
            self.flags = value

        def has_properties(self, value):
            return bool(self.flags & value)

    class Scene:
        def __init__(self):
            self.items = []

        def instance_size(self):
            return len(self.items)

        def instance_resize(self, count):
            self.items.extend(SimpleNamespace() for _ in range(count - len(self.items)))

        def get_instance(self, i):
            return self.items[i]

        def set_instance(self, i, value):
            self.items[i] = value

    nps = SimpleNamespace(
        SceneAsset=Scene,
        MaterialAsset=Material,
        EMaterialProperty=flags,
        EInstanceType=SimpleNamespace(Mesh=1),
        EMaterialOpacity=SimpleNamespace(Transmissive=2) if transmissive else SimpleNamespace(Transparent=1),
        EMaterialSidedness=SimpleNamespace(Double=1),
        ENormalMode=SimpleNamespace(Flip=0),
        generate_uuid=lambda: 1,
        float3=lambda *v: v,
        float4=lambda *v: v,
        quaternion=lambda *v: v,
    )
    monkeypatch.setitem(sys.modules, "gs_nyx", SimpleNamespace(nyx_py_sdk=nps))
    from jiuwensymbiosis.simulators.backends.genesis.native_glass import append_glass_instances

    asset = nps.SceneAsset()
    append_glass_instances(
        asset, [{"path": tmp_path / "glass.usda", "color": (1, 0.8, 0.6), "roughness": 0.2, "ior": 1.45}]
    )
    material = asset.get_instance(0).matOverride
    assert material.has_properties(nps.EMaterialProperty.Sidedness)
    assert material.has_properties(nps.EMaterialProperty.Opacity)
    assert material.has_properties(nps.EMaterialProperty.NormalMode)
    assert material.sidedness == nps.EMaterialSidedness.Double
    assert material.normalMode == nps.ENormalMode.Flip
    if transmissive:
        assert material.opacity == nps.EMaterialOpacity.Transmissive
        assert material.transmission == 1
        assert material.ior == pytest.approx(1.45)
    else:
        assert material.opacity == nps.EMaterialOpacity.Transparent
        assert material.albedoColor[-1] == pytest.approx(0.15)
        assert not material.has_properties(nps.EMaterialProperty.Transmission)
    assert material.perceptualRoughness == pytest.approx(0.2)


def test_real_nyx_double_sided_material(tmp_path):
    import subprocess
    import sys

    pytest.importorskip("gs_nyx.nyx_py_sdk")
    # Isolate the SDK's process-global allocator from other renderer tests.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from gs_nyx import nyx_py_sdk as sdk
from jiuwensymbiosis.simulators.backends.genesis.native_glass import append_glass_instances

sdk.startup()
scene = sdk.SceneAsset()
append_glass_instances(scene, [dict(path='glass.usda', color=(1, 1, 1), roughness=0.1, ior=1.45)])
assert scene.get_instance(0).matOverride.sidedness == sdk.EMaterialSidedness.Double
del scene
sdk.shutdown()
""",
        ],
        check=True,
    )
