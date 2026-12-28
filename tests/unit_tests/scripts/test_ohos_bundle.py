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


@pytest.mark.parametrize("link", ["file", "directory", "destination", "inventory"])
def test_wheel_paths_reject_links_even_when_the_digest_matches(tmp_path, monkeypatch, link):
    wheels = {
        "openjiuwen": _dist(tmp_path, "openjiuwen", "0.1.17"),
        "json-repair": _dist(tmp_path, "json_repair", "0.61.4"),
    }
    monkeypatch.setattr(ohos_bundle, "distribution", wheels.__getitem__)
    meta = Path("openjiuwen-0.1.17.dist-info")
    dest = tmp_path / "python"
    dest.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    if link in {"file", "directory"}:
        source = tmp_path / meta / "licenses"
        if link == "file":
            source = source / "LICENSE"
        target = source.rename(tmp_path / "original")
        source.symlink_to(target)
    elif link == "destination":
        (dest / meta).symlink_to(outside)
    else:
        (dest / "WHEELS.json").symlink_to(outside / "inventory")
    with pytest.raises(ValueError, match="wheel path"):
        ohos_bundle.copy_wheels(dest)
    assert not (outside / "inventory").exists()
    assert not (outside / "licenses" / "LICENSE").exists()


@pytest.fixture
def cargo(tmp_path):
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
        src = tmp_path / "src" / ("crates/ffi/py" if name == "openjiuwen-py" else name)
        src.mkdir(parents=True)
        if name in {"openjiuwen-core", "pyo3"}:
            (src / "LICENSE-APACHE").write_text("license")
            (src / "NOTICE").write_text("notice")
        if name == "pyo3":
            # Preserve additional texts referenced by a crate's dual-license notice.
            (src / "UNLICENSE").write_text("public domain dedication")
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
        target = tmp_path / "src/target/aarch64-unknown-linux-ohos"
        artifact = target / "release" / name
        if name == "host-only":
            artifact = target / "../release" / name
        if name == "pbjson":
            artifact = artifact.relative_to(tmp_path / "src")
        if name == "pyo3":
            alias = tmp_path / "target-alias"
            alias.symlink_to(target, target_is_directory=True)
            artifact = alias / "release" / name
        events.append(json.dumps({"reason": "compiler-artifact", "package_id": name, "filenames": [str(artifact)]}))
    (tmp_path / "build.jsonl").write_text("\n".join(events))

    def collect():
        (tmp_path / "metadata.json").write_text(json.dumps({"packages": crates}))
        ohos_bundle.collect_licenses(tmp_path, stage)
        return json.loads((rust / "CARGO-LICENSES.json").read_text())

    return collect, next(c for c in crates if c["name"] == "pbjson"), stage / "sym" / notice.name


def test_target_artifacts_and_exact_crate_supplement(cargo):
    collect, crate, notice = cargo
    packages = {item["name"]: item["files"] for item in collect()}
    assert set(packages) == {"openjiuwen-py", "openjiuwen-core", "pyo3", "pbjson"}
    assert packages["openjiuwen-py"] == ["rust/LICENSE"]
    assert packages["pbjson"] == ["sym/Open_Source_Software_Notice.txt"]
    assert [(notice.parents[1] / ref).read_text() for ref in packages["pyo3"]] == [
        "license",
        "notice",
        "public domain dedication",
    ]
    crate["version"] = "0.9.1"
    with pytest.raises(ValueError, match="Missing license for pbjson 0.9.1"):
        collect()


@pytest.mark.parametrize("source", ["git+https://example.org/repo#1234", "registry+https://example.org/index", None])
def test_nonstandard_source_requires_its_own_notice(cargo, source):
    collect, crate, notice = cargo
    crate["source"] = source
    digest = hashlib.sha256((source or "path+pbjson").encode()).hexdigest()
    with pytest.raises(ValueError, match=digest) as exc:
        collect()
    assert "example.org" not in str(exc.value)
    heading = f"Software: pbjson 0.9.0 (MIT) [cargo-source-sha256={digest}]"
    with notice.open("a") as stream:
        stream.write(f"\n\n{heading}\n")
    with pytest.raises(ValueError, match="Missing license"):
        collect()
    with notice.open("a") as stream:
        stream.write("Source: pbjson upstream\nLicense: MIT License (see above)\n")
    package = next(p for p in collect() if p["name"] == "pbjson")
    assert package["files"] == ["sym/Open_Source_Software_Notice.txt"]
    assert package["source_sha256"] == digest
    assert "example.org" not in json.dumps(package)
    crate["source"] = "git+https://example.org/repo#5678"
    with pytest.raises(ValueError, match="Missing license"):
        collect()


def test_same_version_from_different_sources_keeps_both_license_files(cargo):
    collect, crate, notice = cargo
    license_file = Path(crate["manifest_path"]).with_name("LICENSE")
    copies = []
    for source in ("registry+https://example.org/index", "git+https://example.org/repo#1234"):
        crate["source"] = source
        license_file.write_text(source.split("+")[0])
        entry = next(p for p in collect() if p["name"] == "pbjson")
        copies.append(notice.parents[1] / entry["files"][0])
    assert [p.read_text() for p in copies] == ["registry", "git"]


@pytest.mark.parametrize("case", ["empty", "symlink", "outside"])
def test_invalid_crate_license_cannot_use_a_supplement(cargo, case):
    collect, crate, _ = cargo
    root = Path(crate["manifest_path"]).parent
    if case == "empty":
        (root / "LICENSE").write_text(" ")
    else:
        outside = root.parent / "LICENSE"
        outside.write_text("another license")
        if case == "symlink":
            (root / "LICENSE").symlink_to(outside)
        else:
            crate["license_file"] = "../LICENSE"
    with pytest.raises(ValueError, match="Empty license|outside pbjson"):
        collect()
