"""Inspect a deployment offline, or submit an explicit local action sequence."""

import argparse
import json
from pathlib import Path
from typing import Any, TextIO

from jiuwensymbiosis.cli import _machine_output


def write_result(value: Any, output: TextIO) -> None:
    """Write exactly one JSON line and propagate encoding, write and flush errors."""
    line = json.dumps(value, ensure_ascii=True, allow_nan=False) + "\n"
    if output.write(line) != len(line):
        raise OSError("incomplete instrument JSON output")
    output.flush()


def main() -> int:
    with _machine_output(True) as output:
        return _run(output)


def _run(output: TextIO) -> int:
    from jiuwensymbiosis.instruments.api import InstrumentExecutor, prepare_binding

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--execute", type=Path, metavar="STEPS_JSON")
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--request-id")
    args = parser.parse_args()
    if args.execute is None:
        binding = prepare_binding(args.config)
        write_result({"binding_id": binding.binding_id, "resources": binding.resources}, output)
        return 0
    if not args.workspace or not args.request_id:
        parser.error("--execute requires --workspace and --request-id")

    steps = json.loads(args.execute.read_text(encoding="utf-8"))
    with InstrumentExecutor(args.workspace) as executor:
        binding = executor.prepare_binding(args.config)
        job = executor.submit_actions(binding.binding_id, args.request_id, steps)
        final = executor.wait_for_job(job["job_id"])
        write_result(final, output)
        return 0 if final["phase"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
