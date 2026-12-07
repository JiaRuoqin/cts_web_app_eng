"""Run the local CTS plate interface with separate water/serum ExtraTrees models."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

from .dataset import FEATURES
from .detector import ModelResourceError, YoloV5WellDetector
from .inference import predict_selected_wells
from .well_geometry import number_fluorescent_wells


UPLOAD_ID = re.compile(r"[0-9a-f]{32}\Z")
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


def _orient_image(data: bytes, policy: str) -> tuple[Image.Image, str]:
    if policy not in {"auto", "exif", "raw"}:
        raise ValueError("Unknown image orientation policy")
    try:
        source = Image.open(io.BytesIO(data))
        source.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("Upload a readable JPEG or PNG photograph") from exc
    if source.format not in {"JPEG", "PNG"}:
        raise ValueError("Only JPEG and PNG photographs are supported")
    if source.width * source.height > 40_000_000:
        raise ValueError("Photograph is too large")
    corrected = ImageOps.exif_transpose(source)
    if policy == "raw":
        chosen, applied = source, "raw_pixels"
    elif policy == "exif":
        chosen, applied = corrected, "exif_transpose"
    elif corrected.height > corrected.width:
        chosen, applied = corrected, "exif_transpose"
    elif source.height > source.width:
        chosen, applied = source, "raw_pixels_portrait_exception"
    else:
        raise ValueError("Plate photograph must be portrait; check image orientation")
    if chosen.height <= chosen.width:
        raise ValueError("The 36-well plate photograph must be portrait")
    return chosen.convert("RGB"), applied


def _annotated_preview(image: Image.Image, detections: list[dict]) -> Image.Image:
    """Create a readable, saved review image without altering ROI extraction pixels."""
    scale = min(1.0, 1200 / image.width, 1600 / image.height)
    size = (round(image.width * scale), round(image.height * scale))
    preview = image.resize(size, Image.Resampling.LANCZOS) if scale < 1 else image.copy()
    sx, sy = preview.width / image.width, preview.height / image.height
    font_size = max(14, round(min(preview.size) * .016))
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(preview)
    for item in detections:
        x1, y1, x2, y2 = item["bbox"]
        box = (round(x1 * sx), round(y1 * sy), round(x2 * sx), round(y2 * sy))
        draw.rectangle(box, outline=(65, 235, 130), width=max(2, round(3 * scale)))
        draw.text((box[0] + 3, box[1] + 2), str(item["well_order"]),
                  fill=(255, 255, 255), font=font, stroke_width=2,
                  stroke_fill=(18, 38, 118))
    return preview


def create_app(bundle_dir: Path, storage_dir: Path, detector=None) -> Flask:
    """Create an app with no cross-upload global image, matrix, or selection state."""
    app = Flask(__name__, template_folder="templates")
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    bundle_dir = Path(bundle_dir).resolve()
    storage_dir = Path(storage_dir).resolve()
    if not (bundle_dir / "registry.json").is_file():
        raise FileNotFoundError(f"Model registry is missing: {bundle_dir}")
    if detector is None:
        raise ValueError("A local YOLO detector is required")
    storage_dir.mkdir(parents=True, exist_ok=True)
    exports_dir = storage_dir.parent / "web_exports"
    exports_dir.mkdir(parents=True, exist_ok=True)

    def csv_bytes(matrix: str, results: list[dict]) -> bytes:
        output = io.StringIO(newline="")
        columns = ["matrix", "well_order", "predicted_concentration_uM", *FEATURES]
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        for result in results:
            writer.writerow({"matrix": matrix, "well_order": result["well_order"],
                             "predicted_concentration_uM":
                                 f"{result['predicted_concentration_uM']:.2f}",
                             **result["features"]})
        return ("\ufeff" + output.getvalue()).encode("utf-8")

    def saved_export(export_id: str) -> tuple[Path, Path, dict]:
        if not UPLOAD_ID.fullmatch(export_id):
            raise ValueError("Invalid CSV ID")
        csv_path = exports_dir / f"{export_id}.csv"
        meta_path = exports_dir / f"{export_id}.json"
        if not csv_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError("Saved CSV was not found")
        return csv_path, meta_path, json.loads(meta_path.read_text(encoding="utf-8"))

    def upload_folder(upload_id: str) -> Path:
        if not UPLOAD_ID.fullmatch(upload_id):
            raise ValueError("Invalid upload ID")
        folder = storage_dir / upload_id
        if not folder.is_dir():
            raise FileNotFoundError("Upload was not found; upload the photograph again")
        return folder

    def stored_upload(upload_id: str):
        folder = upload_folder(upload_id)
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        image = np.asarray(Image.open(folder / "image.png").convert("RGB"))[:, :, ::-1].copy()
        return folder, meta, image

    @app.errorhandler(ValueError)
    def bad_request(exc):
        return jsonify({"error": str(exc)}), 400

    @app.errorhandler(FileNotFoundError)
    def missing_file(exc):
        return jsonify({"error": str(exc)}), 404

    @app.errorhandler(ModelResourceError)
    def model_resource_error(exc):
        return jsonify({"error": str(exc)}), 503

    @app.errorhandler(413)
    def oversized(_exc):
        return jsonify({"error": "Photograph exceeds the 25 MB upload limit"}), 413

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.post("/api/upload")
    def upload():
        matrix = request.form.get("matrix", "")
        if matrix not in {"water", "serum"}:
            raise ValueError("Select water or bovine serum")
        uploaded = request.files.get("file")
        if uploaded is None or not uploaded.filename:
            raise ValueError("Select a plate photograph")
        data = uploaded.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise ValueError("Photograph exceeds the 25 MB upload limit")
        image, orientation = _orient_image(data, request.form.get("orientation", "auto"))
        rgb = np.asarray(image)
        numbered = number_fluorescent_wells(detector.detect(rgb))
        upload_id = uuid4().hex
        folder = storage_dir / upload_id
        folder.mkdir()
        image.save(folder / "image.png")
        _annotated_preview(image, numbered).save(folder / "annotated.png")
        meta = {"matrix": matrix, "orientation": orientation,
                "source_sha256": hashlib.sha256(data).hexdigest(),
                "width": image.width, "height": image.height, "detections": numbered}
        (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        return jsonify({"upload_id": upload_id, "matrix": matrix,
                        "orientation": orientation, "width": image.width,
                        "height": image.height, "image_url": f"/api/image/{upload_id}",
                        "annotated_image_url": f"/api/annotated/{upload_id}",
                        "wells": [{"well_order": item["well_order"], "bbox": item["bbox"],
                                   "confidence": item.get("confidence")}
                                  for item in numbered]})

    @app.get("/api/image/<upload_id>")
    def image(upload_id: str):
        folder = upload_folder(upload_id)
        return send_file(folder / "image.png", mimetype="image/png")

    @app.get("/api/annotated/<upload_id>")
    def annotated_image(upload_id: str):
        folder = upload_folder(upload_id)
        return send_file(io.BytesIO((folder / "annotated.png").read_bytes()),
                         mimetype="image/png", as_attachment=True,
                         download_name=f"cts_detected_{upload_id[:8]}.png")

    def selected_prediction():
        payload = request.get_json(silent=True) or {}
        upload_id = payload.get("upload_id", "")
        _folder, meta, image = stored_upload(upload_id)
        if payload.get("matrix") != meta["matrix"]:
            raise ValueError("Matrix changed after upload; upload the photograph again")
        selected = payload.get("selected_wells", [])
        if not isinstance(selected, list):
            raise ValueError("selected_wells must be a list")
        results = predict_selected_wells(image, meta["detections"], selected,
                                         meta["matrix"], bundle_dir)
        return meta, results

    @app.post("/api/predict")
    def predict():
        meta, results = selected_prediction()
        export_id = uuid4().hex
        created_at = datetime.now(timezone.utc)
        name = f"cts_{meta['matrix']}_{created_at:%Y%m%d_%H%M%S}_{export_id[:8]}.csv"
        csv_data = csv_bytes(meta["matrix"], results)
        record = {"id": export_id, "name": name, "matrix": meta["matrix"],
                  "created_at": created_at.isoformat(timespec="seconds"),
                  "well_count": len(results), "size_bytes": len(csv_data),
                  "feature_schema": "audit-v1-16", "model": "ExtraTrees",
                  "source_sha256": meta["source_sha256"]}
        (exports_dir / f"{export_id}.csv").write_bytes(csv_data)
        (exports_dir / f"{export_id}.json").write_text(
            json.dumps(record, ensure_ascii=False), encoding="utf-8")
        return jsonify({"matrix": meta["matrix"], "orientation": meta["orientation"],
                        "model": "ExtraTrees", "feature_schema": "audit-v1-16",
                        "unit": "µM", "results": results, "saved_csv": record})

    @app.post("/api/export")
    def export():
        meta, results = selected_prediction()
        buffer = io.BytesIO(csv_bytes(meta["matrix"], results))
        return send_file(buffer, mimetype="text/csv", as_attachment=True,
                         download_name=f"cts_{meta['matrix']}_selected_wells.csv")

    @app.get("/api/exports")
    def list_exports():
        records = []
        for meta_path in exports_dir.glob("*.json"):
            try:
                _csv_path, _meta_path, record = saved_export(meta_path.stem)
            except (ValueError, FileNotFoundError, json.JSONDecodeError):
                continue
            records.append(record)
        records.sort(key=lambda item: (item["created_at"], item["id"]), reverse=True)
        return jsonify({"files": records})

    @app.get("/api/exports/<export_id>")
    def download_export(export_id: str):
        csv_path, _meta_path, record = saved_export(export_id)
        return send_file(io.BytesIO(csv_path.read_bytes()), mimetype="text/csv", as_attachment=True,
                         download_name=record["name"])

    @app.delete("/api/exports/<export_id>")
    def delete_export(export_id: str):
        csv_path, meta_path, _record = saved_export(export_id)
        csv_path.unlink()
        meta_path.unlink()
        return jsonify({"deleted": export_id})

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yolo-repo", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--storage", type=Path,
                        default=Path("reports/web_uploads"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    detector = YoloV5WellDetector(args.yolo_repo, args.weights)
    app = create_app(args.bundle, args.storage, detector)
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
