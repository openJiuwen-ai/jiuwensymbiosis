# Record and replay spatial evidence

Install the offline inspection tools with `pip install -e ".[spatial-memory]"`. On Linux with NVIDIA, start the Genesis backend in the workbench, load a scene with MOZ1 and wait for the ready state. The recorder attaches to that backend and detaches when finished. [Simulation guide](simulaiton-guide.md)

```bash
run=outputs/spatial-memory/room
jiuwensymbiosis-memory capture "$run/capture" --map-frame room-world --frames 30
```

For a runnable example, the RGB threshold detector below labels bright pixels. Its only parameter is a one-byte threshold. Replay stores its parameter and vocabulary digests, settings and masks in numbered directories under `prepared/detections/`. For object recognition, supply your own Discovery detector and its model provenance.

```bash
python - "$run" <<'PYTHON'
import hashlib
import sys
from pathlib import Path

from jiuwensymbiosis.spatial.evidence.observation import Detection, Detections, canonical
from jiuwensymbiosis.spatial.reconstruction.replay import replay


class BrightRegions:
    def detect(self, rgb):
        threshold = 200
        label = "bright-region"
        mask = (rgb > threshold).all(axis=2)
        instances = (Detection("bright", label, 1.0, mask),) if mask.any() else ()
        return Detections(instances, canonical({
            "model_id": "rgb-threshold-v1",
            "weights_sha256": hashlib.sha256(bytes([threshold])).hexdigest(),
            "vocabulary_sha256": hashlib.sha256(label.encode()).hexdigest(),
            "inference": {"min_channel_exclusive": threshold},
        }))


run = Path(sys.argv[1])
replay(run / "capture", run / "prepared", detector=BrightRegions(), write_report=False)
PYTHON
```

```bash
jiuwensymbiosis-memory replay "$run/capture" "$run/result" --detections "$run/prepared/detections" --evidence-root "$run"
jiuwensymbiosis-memory status "$run/result/memory.sqlite"
jiuwensymbiosis-memory query "$run/result/memory.sqlite" --label chair
jiuwensymbiosis-memory visualize "$run/result/memory.sqlite" "$run/view.html" --sequence "$run/capture" --evidence-root "$run"
```

Capture writes RGB-D and camera pose for each committed frame. The default is 10 stationary frames, a 0.5-second wait between captures and depth stride 4 (range 4–32). Use `--allow-motion` for synchronized moving-base samples and `--state-dir` for a non-default resident socket. An interrupted recording keeps its committed frames in `sequence.json`.

Replay requires a previously saved detection bundle (`detections.json` and `masks.npz`) per numbered frame, produced with `frame_files.write_detections`. Python callers may supply a `Discovery` instance to infer detections. This release ships no inference weights. Check the terms of your chosen models and data before use.

By default, replay stores references to the source frames. The evidence root is the parent of the output directory, and it must contain every sequence frame and its referenced RGB-D payload. For example, with frames in `$run/capture` and output in `$run/results/trial`, the default root is `$run/results`. Use the common ancestor explicitly:

```bash
jiuwensymbiosis-memory replay "$run/capture" "$run/results/trial" --detections "$run/prepared/detections" --evidence-root "$run"
```

If each frame carries its own RGB-D data, you can instead pass `--inline-payload` to import a sequence outside the default root into SQLite.

Use a fresh output directory. The database references source frames and masks copied into the result. Pass the common run directory as `--evidence-root` for externally referenced bundles, including when visualizing them. Keep their relative layout when moving the run. `--inline-payload` embeds arrays in SQLite; detection copies and report files remain separate. On failed ingestion the database and failure receipt retain the committed prefix. Retry in a fresh output directory. Use `--no-report` to skip review images and HTML; a report-generation error is recorded in the summary after the database has been checked.

For optional local appearance descriptors, install `.[spatial-memory-appearance]` and pass `--appearance clip`, `dinov3-cls` or `dinov3-patch` with `--appearance-model DIR`. The directory must contain weights, `config.json` and `preprocessor_config.json`. Use `--appearance-sha256` to check the manifest, `--device cpu` for CPU and `--appearance-weight` to override the default 0.15.

The HTML viewer has Chinese controls. `--snapshot` adds a PNG using Matplotlib. Optional `--telemetry` takes a JSON trajectory with capture times and robot positions. `--navigation` takes an NPZ with a 2-D free-cell mask, XY origin and scalar resolution. `query --near X Y Z` uses metres and defaults to a one-metre radius. Read full records with `entity DATABASE ENTITY_ID`.

`evaluate SUMMARY ANNOTATIONS` expects a JSON object with `schema_version: 1`, a named `reviewer`, and the summary's `sequence_manifest_sha256` and `evidence_sha256`. Include at least one annotation. A pair specifies `first` and `second`, each with a zero-based `frame` and string `local_id`, and a `relation` of `same` or `different`. A label specifies `frame`, `local_id` and a nonempty list of `acceptable_labels`. Successful commands emit JSON to stdout; invalid arguments and runtime errors exit nonzero.
