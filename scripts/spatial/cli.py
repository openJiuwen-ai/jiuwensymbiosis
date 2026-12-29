"""Capture, replay and inspect calibrated spatial observations."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="jiuwensymbiosis-memory", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture", help="Record head-camera RGB-D from the resident Genesis preview")
    capture.add_argument("output", type=Path)
    capture.add_argument("--map-frame", required=True)
    capture.add_argument("--frames", type=int, default=10)
    capture.add_argument("--interval", type=float, default=0.5)
    capture.add_argument("--depth-stride", type=int, default=4)
    capture.add_argument("--allow-motion", action="store_true")
    capture.add_argument("--state-dir", type=Path)

    replay_cmd = commands.add_parser("replay", help="Replay frozen detection bundles")
    replay_cmd.add_argument("sequence", type=Path)
    replay_cmd.add_argument("output", type=Path)
    replay_cmd.add_argument("--detections", type=Path, required=True)
    replay_cmd.add_argument("--evidence-root", type=Path)
    replay_cmd.add_argument("--no-report", action="store_true")
    replay_cmd.add_argument("--device", default="0")
    replay_cmd.add_argument("--appearance", choices=["clip", "dinov3-cls", "dinov3-patch"])
    replay_cmd.add_argument("--appearance-model", type=Path)
    replay_cmd.add_argument("--appearance-sha256")
    replay_cmd.add_argument("--appearance-weight", type=float, default=0.15)
    replay_cmd.add_argument("--inline-payload", action="store_true")

    evaluate = commands.add_parser("evaluate", help="Evaluate a separately annotated detection subset")
    evaluate.add_argument("summary", type=Path)
    evaluate.add_argument("annotations", type=Path)

    visualize = commands.add_parser("visualize", help="Export a self-contained 3-D evidence viewer")
    visualize.add_argument("database", type=Path)
    visualize.add_argument("output", type=Path)
    visualize.add_argument("--sequence", type=Path)
    visualize.add_argument("--evidence-root", type=Path, help="Run directory containing the database and frame bundles")
    visualize.add_argument("--telemetry", type=Path)
    visualize.add_argument("--navigation", type=Path)
    visualize.add_argument("--snapshot", action="store_true")

    for name in ("query", "entity", "status"):
        command = commands.add_parser(name, help=f"Read-only {name} inspection of memory.sqlite")
        command.add_argument("database", type=Path)
        if name == "query":
            command.add_argument("--label")
            command.add_argument("--near", type=float, nargs=3)
            command.add_argument("--radius", type=float, default=1.0)
        if name == "entity":
            command.add_argument("entity_id")

    return parser


def _run_evidence_command(args: argparse.Namespace, parser: argparse.ArgumentParser) -> object:
    from jiuwensymbiosis.spatial.evidence.survey_store import SurveyEvidenceStore

    result: object
    if args.command == "replay":
        from jiuwensymbiosis.spatial.evidence.policy import MemoryPolicy
        from jiuwensymbiosis.spatial.reconstruction.replay import replay

        appearance = None
        if args.appearance:
            if not args.appearance_model:
                parser.error("--appearance requires --appearance-model")
            from jiuwensymbiosis.spatial.reconstruction.detectors.appearance import TransformersAppearance

            appearance = TransformersAppearance(
                args.appearance_model, kind=args.appearance, device=args.device, expected_sha256=args.appearance_sha256
            )
        summary = replay(
            args.sequence,
            args.output,
            allowed_external_root=args.evidence_root,
            write_report=not args.no_report,
            frozen_detections=args.detections,
            appearance=appearance,
            policy=MemoryPolicy(appearance_weight=args.appearance_weight),
            inline_payload=args.inline_payload,
        )
        result = {"output": str(args.output.resolve()), "status": summary["status"]}
        if "report_error" in summary:
            result["report_error"] = summary["report_error"]
    elif args.command == "evaluate":
        from jiuwensymbiosis.spatial.inspection.evaluation import evaluate_review

        result = evaluate_review(json.loads(args.summary.read_text()), json.loads(args.annotations.read_text()))
    elif args.command == "visualize":
        from jiuwensymbiosis.spatial.inspection.visualization import write_viewer

        result = write_viewer(
            args.database,
            args.output,
            sequence=args.sequence,
            telemetry=args.telemetry,
            navigation=args.navigation,
            snapshot=args.snapshot,
            evidence_root=args.evidence_root,
        )
    else:
        with SurveyEvidenceStore(args.database, readonly=True) as memory:
            if args.command == "query":
                result = memory.query_objects(label=args.label, near=args.near, radius_m=args.radius)
            elif args.command == "entity":
                result = memory.get_entity(args.entity_id)
            else:
                result = memory.get_status()
    return result


def _run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> object:

    if args.command == "capture":
        from jiuwensymbiosis.simulators.backends.genesis.exploration.spatial_capture import capture_sequence
        from jiuwensymbiosis.simulators.common.resident import ResidentPreview

        preview = ResidentPreview(state_dir=args.state_dir)
        try:
            preview.connect()
            capture_result = capture_sequence(
                preview,
                args.output,
                map_frame=args.map_frame,
                frames=args.frames,
                interval_s=args.interval,
                depth_stride=args.depth_stride,
                allow_motion=args.allow_motion,
            )
        except BaseException as exc:
            try:
                preview.close()
            except Exception as cleanup:
                exc.add_note(f"Spatial recorder detach failed: {cleanup}")
            raise
        preview.close()
        return capture_result

    return _run_evidence_command(args, parser)


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    with contextlib.redirect_stdout(sys.stderr):
        result = _run(args, parser)
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2, allow_nan=False)
