"""One ingestion path for captured sequences, model runs and frozen-output replay."""

from __future__ import annotations

import hashlib
import html
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from jiuwensymbiosis.spatial.evidence.frame_files import read_detections, read_observation, write_detections
from jiuwensymbiosis.spatial.evidence.observation import Discovery, canonical, discovery_fingerprint
from jiuwensymbiosis.spatial.evidence.policy import MemoryPolicy
from jiuwensymbiosis.spatial.evidence.survey_store import SurveyEvidenceStore
from jiuwensymbiosis.spatial.reconstruction.detectors.appearance import AppearanceEncoder
from jiuwensymbiosis.spatial.reconstruction.frame_ingest import ingest_frame


def replay(
    sequence: Path,
    output: Path,
    *,
    detector: Discovery | None = None,
    frozen_detections: Path | None = None,
    detection_frame_map: dict[str, str] | Sequence[str] | None = None,
    write_frozen_detections: bool = True,
    appearance: AppearanceEncoder | None = None,
    policy: MemoryPolicy | None = None,
    inline_payload: bool = False,
    debug_evidence: bool = False,
    db_path: Path | None = None,
    write_report: bool = True,
    allowed_external_root: Path | None = None,
) -> dict:
    """Write a fresh result directory. Failed inference propagates, never looks empty."""
    if (detector is None) == (frozen_detections is None):
        raise ValueError("Choose exactly one live detector or frozen detections directory")
    sequence_resolved = sequence.resolve()
    manifest = json.loads((sequence_resolved / "sequence.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or not manifest.get("frames"):
        raise ValueError("Expected a nonempty version-1 observation sequence")
    frame_names: list[str] = [str(name) for name in manifest["frames"]]
    frame_dirs: list[Path] = []
    root = (allowed_external_root or output.parent).resolve()
    # Inline imports can read self-contained sequences outside the output tree.
    observation_root = root
    if inline_payload and allowed_external_root is None and not sequence_resolved.is_relative_to(root):
        observation_root = None
    for name in frame_names:
        path = (sequence_resolved / name).resolve()
        if not path.is_relative_to(sequence_resolved):
            raise ValueError("Frame path escapes sequence")
        frame_dirs.append(path)
        if not inline_payload and not path.is_relative_to(root):
            raise ValueError("Sequence escapes allowed evidence root")
    if not inline_payload and not output.resolve().is_relative_to(root):
        raise ValueError("Output escapes allowed evidence root")
    if not write_frozen_detections and frozen_detections and not inline_payload:
        if not frozen_detections.resolve().is_relative_to(root):
            raise ValueError("Frozen detections escape allowed evidence root")
    output.mkdir(parents=True, exist_ok=False)
    output_resolved = output.resolve()
    target_db = db_path.resolve() if db_path is not None else (output_resolved / "memory.sqlite")
    frozen_resolved = frozen_detections.resolve() if frozen_detections is not None else None
    same_det_root = (
        frozen_resolved is not None
        and appearance is None
        and frozen_resolved == (output_resolved / "detections").resolve()
    )
    skip_det_write = (
        frozen_resolved is not None and appearance is None and (not write_frozen_detections or same_det_root)
    )
    receipts = []
    input_fingerprints = []
    used_det_dirs: list[Path] = []
    try:
        with SurveyEvidenceStore(
            target_db,
            policy=policy,
            debug_evidence=debug_evidence,
            allowed_external_root=root,
        ) as memory:
            for index, (frame_name, frame_dir) in enumerate(zip(frame_names, frame_dirs, strict=True)):
                observation = read_observation(frame_dir, allowed_root=observation_root)
                if detector is not None:
                    batch = detector.detect(observation.rgb)
                    src_det_dir = None
                else:
                    if frozen_resolved is None:
                        raise ValueError("Missing frozen detection directory")
                    if detection_frame_map is None:
                        det_name = f"{index:03d}"
                    elif isinstance(detection_frame_map, dict):
                        det_name = str(detection_frame_map[frame_name])
                    else:
                        det_name = str(detection_frame_map[index])
                    src_det_dir = (frozen_resolved / det_name).resolve()
                    if not src_det_dir.is_relative_to(frozen_resolved):
                        raise ValueError("Detection frame path escapes frozen_detections")
                    batch = read_detections(src_det_dir)
                if appearance is not None:
                    batch = appearance.enrich(observation.rgb, batch)
                if skip_det_write:
                    if src_det_dir is None:
                        raise ValueError("Missing detection frame reference")
                    det_dir = src_det_dir
                else:
                    det_dir = output_resolved / "detections" / f"{index:03d}"
                    write_detections(det_dir, batch, observation.depth_m.shape)
                used_det_dirs.append(det_dir)
                receipt = ingest_frame(
                    memory,
                    observation,
                    batch,
                    observation_dir=frame_dir,
                    detections_dir=det_dir,
                    inline_payload=True if inline_payload else None,
                )
                input_fingerprints.append(discovery_fingerprint(observation, batch))
                receipts.append(receipt)
            (output_resolved / "receipts.json").write_text(canonical(receipts) + "\n", encoding="utf-8")
            summary = {
                "sequence": str(sequence_resolved),
                "sequence_manifest_sha256": hashlib.sha256(
                    (sequence_resolved / "sequence.json").read_bytes()
                ).hexdigest(),
                "evidence_sha256": hashlib.sha256(
                    canonical([receipt["evidence_fingerprint"] for receipt in receipts]).encode()
                ).hexdigest(),
                "input_evidence_sha256": hashlib.sha256(canonical(input_fingerprints).encode()).hexdigest(),
                "status": memory.get_status(),
                "objects": memory.query_objects(limit=None),
                "receipts": receipts,
            }
        with SurveyEvidenceStore(target_db, readonly=True, allowed_external_root=root) as reopened:
            if reopened.query_objects(limit=None) != summary["objects"]:
                raise RuntimeError("Memory restart changed query results")
    except Exception as exc:
        (output_resolved / "failure.json").write_text(
            canonical({"error_type": type(exc).__name__, "error": str(exc), "committed_frames": len(receipts)}) + "\n",
            encoding="utf-8",
        )
        raise

    if write_report:
        try:
            _report(
                output_resolved,
                frame_dirs,
                receipts,
                summary,
                detection_dirs=used_det_dirs,
                evidence_root=observation_root,
            )
        except Exception as exc:
            summary["report_error"] = f"{type(exc).__name__}: {exc}"
    (output_resolved / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _report(
    output: Path,
    frames: list[Path],
    receipts: list,
    summary: dict,
    *,
    detection_dirs: Sequence[Path] | None = None,
    evidence_root: Path | None = None,
) -> None:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:
        raise ImportError("Replay reports require the spatial-memory extra") from exc

    names = {item["entity_id"]: f"O{index + 1:03d}" for index, item in enumerate(summary["objects"])}
    panels = []
    for index, (frame_dir, receipt) in enumerate(zip(frames, receipts, strict=True)):
        observation = read_observation(frame_dir, allowed_root=evidence_root)
        det_dir = detection_dirs[index] if detection_dirs is not None else (output / "detections" / f"{index:03d}")
        batch = read_detections(det_dir)
        image = Image.fromarray(observation.rgb).convert("RGBA")
        tint = np.zeros((*observation.depth_m.shape, 4), dtype=np.uint8)
        labels = []
        rows = []
        for detection, item in zip(batch.instances, receipt["assignments"], strict=True):
            identity = names.get(item["entity_id"], item["status"])
            color = tuple(hashlib.sha256(identity.encode()).digest()[:3])
            if item["status"] != "excluded":
                tint[detection.mask] = (*color, 50)
                ys, xs = np.nonzero(detection.mask)
                labels.append(
                    (
                        (int(np.median(xs)), int(np.median(ys))),
                        f"[{detection.local_id}] {identity if item['entity_id'] else '?'}",
                        color,
                    )
                )
            quality = item.get("geometry_quality") or {}
            depth_samples = quality.get("valid_depth_pixels", "—")
            coverage = quality.get("depth_coverage_fraction")
            coverage_text = f"{coverage:.1%}" if coverage is not None else "—"
            rows.append(
                f"<tr><td>{html.escape(detection.local_id)}</td><td>{html.escape(detection.label)}</td>"
                f"<td>{identity}</td><td>{html.escape(item.get('reason', item['status']))}</td>"
                f"<td>{depth_samples} / {coverage_text}</td><td>{item['point_count']}</td></tr>"
            )
        image = Image.alpha_composite(image, Image.fromarray(tint))
        draw = ImageDraw.Draw(image)
        used_y: list[int] = []
        font = ImageFont.load_default(size=12)
        for position, label, color in labels:
            x, y = position
            while any(abs(y - prior) < 13 for prior in used_y) and y - position[1] < 28:
                y += 14
            y = min(y, image.height - 16)
            used_y.append(y)
            if y != position[1]:
                draw.line((position, (min(x, image.width - 95), y)), fill="white", width=1)
            draw.text(
                (min(x, image.width - 95), y),
                label,
                fill="white",
                font=font,
                stroke_width=1,
                stroke_fill=(*color, 255),
            )
        image.convert("RGB").save(output / f"frame-{index:03d}.jpg", quality=95)
        Image.fromarray(observation.rgb).save(output / f"raw-{index:03d}.jpg", quality=95)
        panels.append(
            f"<section><h2>View {index + 1}</h2><p>{html.escape(observation.observation_id)}</p>"
            f'<div class="images"><img src="raw-{index:03d}.jpg"><img src="frame-{index:03d}.jpg"></div>'
            "<table><tr><th>Instance</th><th>Raw label</th><th>Identity</th><th>Decision</th>"
            f"<th>Depth samples / mask coverage</th><th>Surface voxels</th></tr>{''.join(rows)}</table></section>"
        )
    objects = []
    for item in summary["objects"]:
        labels_text = ", ".join(item["labels"])
        objects.append(
            f"<tr><td>{names[item['entity_id']]}<br><small>{item['entity_id']}</small></td>"
            f"<td>{html.escape(labels_text)}</td><td>{item['state']}</td><td>{item['observation_count']}</td>"
            f"<td>{[round(x, 3) for x in item['observed_center_m']]}</td></tr>"
        )
    content = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>空间记忆第一阶段实测</title>
<style>
body{{font:16px/1.6 system-ui;margin:32px auto;max-width:1400px;padding:0 24px;color:#203040;background:#f4f7fa}}
section{{background:white;padding:24px;margin:24px 0;border-radius:12px}}
table{{border-collapse:collapse;width:100%;font-size:14px}}
td,th{{padding:8px;text-align:left;border-bottom:1px solid #ddd}}
small{{font-size:11px}}
.images{{display:flex;gap:12px}}
img{{width:calc(50% - 6px);object-fit:contain}}
pre{{white-space:pre-wrap}}
@media(max-width:700px){{.images{{display:block}}img{{width:100%}}}}
</style>
<h1>空间记忆：多视角证据与实体 ID</h1>
<p>已处理 {len(frames)} 帧，记录 {len(objects)} 个候选实体。
确认仅表示不同视角支持；不表示类别正确、物体完整或房间扫描完成。</p>
<p>历史待补看记录：{summary["status"]["needs_view_history_count"]}；
最后一帧待补看：{summary["status"]["latest_observation_needs_view_count"]}。
它们是逐次检测记录，不是独立物体数或已调度任务数。
所有类别均为尚未核验的模型标签；深度覆盖率不表示透明表面测量正确。</p>
<p>定位来源：{html.escape(observation.pose_source)}；
关联：三维表面重叠 + {html.escape(summary["status"].get("appearance_kind", "rgb-histogram"))}。
图中 O 编号对应实体表，? 表示需要补看，方括号为该帧检测编号。
完整记录见 <a href="summary.json">summary.json</a>。</p>
<section><h2>持久实体</h2><table>
<tr><th>ID</th><th>Label evidence</th><th>State</th><th>Views</th><th>Observed centre (m)</th></tr>
{"".join(objects)}</table></section>{"".join(panels)}</html>"""
    (output / "review.html").write_text(content)
