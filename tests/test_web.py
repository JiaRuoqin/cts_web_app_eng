"""Exercise matrix isolation and selected-well API behavior without YOLO weights."""

import hashlib
import io
import json
import csv
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from PIL import Image
from sklearn.dummy import DummyRegressor

from cts_plate_ml.dataset import FEATURES
from cts_plate_ml.detector import ModelResourceError
from cts_plate_ml.web import create_app


class FakeDetector:
    def __init__(self, missing=False):
        self.missing = missing

    def detect(self, _image):
        boxes = []
        for row in range(6):
            for col in range(6):
                x, y = 50 + col * 40, 50 + row * 50
                boxes.append({"bbox": [x - 12, y - 12, x + 12, y + 12],
                              "confidence": .95})
        return boxes[:-1] if self.missing else boxes[::-1]


class WebTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        bundle = root / "bundle"
        bundle.mkdir()
        registry = {"schema": "audit-v1-16", "features": list(FEATURES),
                    "sklearn": sklearn.__version__, "models": {}}
        x = pd.DataFrame(np.ones((2, 16)), columns=FEATURES)
        for matrix, value in (("water", 1.23), ("serum", 4.56)):
            model = DummyRegressor(strategy="constant", constant=value).fit(x, [value, value])
            filename = f"{matrix}.joblib"
            file = bundle / filename
            joblib.dump({"matrix": matrix, "schema": "audit-v1-16",
                         "features": list(FEATURES), "estimator": model}, file)
            registry["models"][matrix] = {"file": filename,
                                           "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
        (bundle / "registry.json").write_text(json.dumps(registry), encoding="utf-8")
        self.bundle = bundle
        self.storage = root / "uploads"
        self.client = create_app(bundle, self.storage, FakeDetector()).test_client()
        image = Image.new("RGB", (360, 480), (100, 120, 140))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG")
        self.photo = buffer.getvalue()

    def tearDown(self):
        self.temp.cleanup()

    def upload(self, matrix, client=None):
        client = client or self.client
        return client.post("/api/upload", data={
            "matrix": matrix, "orientation": "auto",
            "file": (io.BytesIO(self.photo), "plate.jpg")},
            content_type="multipart/form-data")

    def test_two_matrices_load_different_fits_and_export_only_selected_wells(self):
        for matrix, expected in (("water", 1.23), ("serum", 4.56)):
            upload = self.upload(matrix)
            self.assertEqual(upload.status_code, 200)
            info = upload.get_json()
            self.assertEqual(len(info["wells"]), 36)
            self.assertEqual([item["well_order"] for item in info["wells"]], list(range(1, 37)))
            annotated = self.client.get(info["annotated_image_url"])
            self.assertEqual(annotated.status_code, 200)
            self.assertIn("attachment", annotated.headers["Content-Disposition"])
            review_image = Image.open(io.BytesIO(annotated.data))
            self.assertEqual(review_image.size, (360, 480))
            x1, y1, _x2, _y2 = info["wells"][0]["bbox"]
            self.assertEqual(review_image.getpixel((x1, y1)), (65, 235, 130))
            payload = {"upload_id": info["upload_id"], "matrix": matrix,
                       "selected_wells": [1, 36]}
            prediction = self.client.post("/api/predict", json=payload)
            self.assertEqual(prediction.status_code, 200)
            values = [item["predicted_concentration_uM"]
                      for item in prediction.get_json()["results"]]
            self.assertEqual(values, [expected, expected])
            self.assertEqual(prediction.get_json()["saved_csv"]["matrix"], matrix)
            exported = self.client.post("/api/export", json=payload)
            self.assertEqual(exported.status_code, 200)
            lines = exported.data.decode("utf-8-sig").splitlines()
            self.assertEqual(len(lines), 3)  # header + the two selected wells
            self.assertTrue(lines[1].startswith(f"{matrix},1,{expected:.2f}"))
            payload["matrix"] = "serum" if matrix == "water" else "water"
            self.assertEqual(self.client.post("/api/predict", json=payload).status_code, 400)

    def test_saved_csv_history_download_and_delete(self):
        info = self.upload("water").get_json()
        payload = {"upload_id": info["upload_id"], "matrix": "water",
                   "selected_wells": [1, 36]}
        prediction = self.client.post("/api/predict", json=payload)
        self.assertEqual(prediction.status_code, 200)
        record = prediction.get_json()["saved_csv"]
        self.assertEqual(record["well_count"], 2)
        self.assertEqual(record["feature_schema"], "audit-v1-16")
        listing = self.client.get("/api/exports")
        self.assertEqual(listing.status_code, 200)
        self.assertEqual([item["id"] for item in listing.get_json()["files"]], [record["id"]])
        download = self.client.get(f"/api/exports/{record['id']}")
        self.assertEqual(download.status_code, 200)
        self.assertIn(record["name"], download.headers["Content-Disposition"])
        rows = list(csv.DictReader(io.StringIO(download.data.decode("utf-8-sig"))))
        self.assertEqual(len(rows), 2)
        self.assertEqual(list(rows[0]), ["matrix", "well_order",
                                         "predicted_concentration_uM", *FEATURES])
        self.assertEqual([row["well_order"] for row in rows], ["1", "36"])
        self.assertEqual(self.client.delete(f"/api/exports/{record['id']}").status_code, 200)
        self.assertEqual(self.client.get("/api/exports").get_json()["files"], [])
        self.assertEqual(self.client.get(f"/api/exports/{record['id']}").status_code, 404)
        self.assertEqual(self.client.delete(f"/api/exports/{record['id']}").status_code, 404)
        self.assertEqual(self.client.get("/api/exports/invalid-id").status_code, 400)

    def test_interface_serves_local_chart_assets(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"36-well concentration map", page.data)
        self.assertIn(b"Color feature by well", page.data)
        for asset in ("css/app.css", "js/app.js", "vendor/echarts.min.js"):
            response = self.client.get(f"/static/{asset}")
            self.assertEqual(response.status_code, 200, asset)
            self.assertGreater(len(response.data), 100, asset)
            response.close()

    def test_missing_detection_rejects_upload(self):
        client = create_app(self.bundle, self.storage, FakeDetector(missing=True)).test_client()
        response = self.upload("water", client)
        self.assertEqual(response.status_code, 400)
        self.assertIn("Expected 36", response.get_json()["error"])

    def test_model_resource_error_is_actionable(self):
        class ResourceLimitedDetector:
            def detect(self, _image):
                raise ModelResourceError("Stop the other site and try again.")

        client = create_app(self.bundle, self.storage, ResourceLimitedDetector()).test_client()
        response = self.upload("water", client)
        self.assertEqual(response.status_code, 503)
        self.assertIn("Stop the other site", response.get_json()["error"])

    def test_empty_selection_and_invalid_token_rejected(self):
        info = self.upload("water").get_json()
        self.assertEqual(self.client.post("/api/predict", json={
            "upload_id": info["upload_id"], "matrix": "water",
            "selected_wells": []}).status_code, 400)
        self.assertEqual(self.client.post("/api/predict", json={
            "upload_id": "../other", "matrix": "water",
            "selected_wells": [1]}).status_code, 400)


if __name__ == "__main__":
    unittest.main()
