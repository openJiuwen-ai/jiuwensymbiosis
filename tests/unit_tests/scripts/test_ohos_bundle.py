# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""License coverage for the packaged Python overlays and compiled Rust dependency set."""

import base64
import hashlib
import json
from importlib.metadata import PathDistribution
from pathlib import Path

import pytest

from scripts import ohos_bundle


def _dist(root, name, version):
    meta = root / f"{name}-{version}.dist-info"
    meta.mkdir()
    (meta / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n")
    (meta / "WHEEL").write_text("Root-Is-Purelib: true\n")
    license_file = meta / "licenses" / "LICENSE"
    license_file.parent.mkdir()
    license_file.write_bytes(b"wheel license")
    digest = base64.urlsafe_b64encode(hashlib.sha256(license_file.read_bytes()).digest()).decode().rstrip("=")
    (meta / "RECORD").write_text(f"{license_file.relative_to(root)},sha256={digest},13\n")
    return PathDistribution(meta)


@pytest.mark.parametrize("case", ["complete", "absent", "altered"])
def test_wheel_license_must_be_in_record_and_match_it(tmp_path, monkeypatch, case):
    wheels = {
        "openjiuwen": _dist(tmp_path, "openjiuwen", "0.1.17"),
        "json-repair": _dist(tmp_path, "json_repair", "0.61.4"),
    }
    monkeypatch.setattr(ohos_bundle, "distribution", wheels.__getitem__)
    meta = tmp_path / "json_repair-0.61.4.dist-info"
    dest = tmp_path / "python"
    if case == "complete":
        ohos_bundle.copy_wheels(dest)
        entry = json.loads((dest / "WHEELS.json").read_text())["json-repair"]
        assert entry["version"] == "0.61.4"
        assert (dest / entry["licenses"][0]).read_bytes() == b"wheel license"
        return
    if case == "absent":
        (meta / "RECORD").write_text("")
    else:
        (meta / "licenses" / "LICENSE").write_bytes(b"changed")
    with pytest.raises(ValueError, match="license file" if case == "absent" else "checksum"):
        ohos_bundle.copy_wheels(dest)
    assert not (dest / "WHEELS.json").exists()


def test_target_artifacts_and_exact_crate_supplement(tmp_path):
    stage = tmp_path / "stage"
    rust = stage / "rust"
    rust.mkdir(parents=True)
    (stage / "sym").mkdir()
    (rust / "LICENSE").write_text("Apache License\nEND OF TERMS AND CONDITIONS")
    (rust / "Open_Source_Software_Notice.txt").write_text("Software: pyo3")
    notice = Path(__file__).resolve().parents[3] / "Open_Source_Software_Notice.txt"
    (stage / "sym" / notice.name).write_bytes(notice.read_bytes())
    crates, events = [], []
    for name in ["openjiuwen-py", "openjiuwen-core", "pyo3", "pbjson", "host-only"]:
        src = tmp_path / "src" / name
        src.mkdir(parents=True)
        if name in {"openjiuwen-core", "pyo3"}:
            (src / "LICENSE-APACHE").write_text("license")
            (src / "NOTICE").write_text("notice")
        crates.append(
            {
                "id": name,
                "name": name,
                "version": "0.9.0" if name == "pbjson" else "0.1.0",
                "source": None
                if name.startswith("openjiuwen")
                else "registry+https://github.com/rust-lang/crates.io-index",
                "license": "MIT" if name == "pbjson" else "Apache-2.0",
                "license_file": None,
                "manifest_path": str(src / "Cargo.toml"),
            }
        )
        target = "release" if name == "host-only" else "aarch64-unknown-linux-ohos/release"
        artifact = tmp_path / "src/target" / target / name
        events.append(json.dumps({"reason": "compiler-artifact", "package_id": name, "filenames": [str(artifact)]}))
    meta = tmp_path / "metadata.json"
    meta.write_text(json.dumps({"packages": crates}))
    (tmp_path / "build.jsonl").write_text("\n".join(events))
    ohos_bundle.collect_licenses(tmp_path, stage)
    packages = {item["name"]: item["files"] for item in json.loads((rust / "CARGO-LICENSES.json").read_text())}
    assert set(packages) == {"openjiuwen-py", "openjiuwen-core", "pyo3", "pbjson"}
    assert packages["openjiuwen-py"] == ["rust/LICENSE"]
    assert packages["pbjson"] == ["sym/Open_Source_Software_Notice.txt"]
    assert [(stage / ref).read_text() for ref in packages["pyo3"]] == ["license", "notice"]
    next(c for c in crates if c["name"] == "pbjson")["version"] = "0.9.1"
    meta.write_text(json.dumps({"packages": crates}))
    with pytest.raises(ValueError, match="Missing license for pbjson 0.9.1"):
        ohos_bundle.collect_licenses(tmp_path, stage)
