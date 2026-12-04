"""The viewer exports committed temporal evidence without mutating memory."""

import hashlib
import json
import re

import numpy as np
import pytest

from jiuwensymbiosis.spatial.evidence.survey_store import SurveyEvidenceStore
from jiuwensymbiosis.spatial.inspection.visualization import write_viewer
from jiuwensymbiosis.spatial.reconstruction.frame_ingest import ingest_frame
from tests.unit_tests.spatial_memory.test_memory import sample


def test_viewer_contains_separate_frame_evidence_and_escapes_labels(tmp_path):
    database = tmp_path / "memory.sqlite"
    with SurveyEvidenceStore(database) as memory:
        ingest_frame(memory, *sample(label="</script><script>alert(1)</script>"))
        ingest_frame(memory, *sample(1, shift=5))
    before = hashlib.sha256(database.read_bytes()).hexdigest()
    result = write_viewer(database, tmp_path / "view.html")
    html = (tmp_path / "view.html").read_text()
    payload = re.search(r'<script id="memory-data" type="application/json">(.*?)</script>', html, re.S)[1]
    data = json.loads(payload)
    assert len(data["frames"]) == 2 and len(data["objects"]) == 2
    assert all(p["status"] == "created" for p in data["frames"][0]["parts"])
    assert all(p["status"] == "matched" for p in data["frames"][1]["parts"])
    assert data["frames"][0]["image"].startswith("data:image/jpeg;base64,")
    assert "</script><script>alert(1)</script>" not in html
    assert result["source_sha256"] == before == hashlib.sha256(database.read_bytes()).hexdigest()


def test_viewer_snapshot_accepts_a_grid_without_free_cells(tmp_path):
    pytest.importorskip("matplotlib")
    database = tmp_path / "memory.sqlite"
    with SurveyEvidenceStore(database) as memory:
        ingest_frame(memory, *sample())
    grid = tmp_path / "navigation.npz"
    np.savez(grid, free=np.zeros((3, 3), dtype=bool), origin=[0, 0], resolution=0.1, radius=0.2)
    output = tmp_path / "view.html"
    write_viewer(database, output, navigation=grid, snapshot=True)
    assert output.with_suffix(".png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
