import io

from fastapi.testclient import TestClient
from PIL import Image

from app.main import create_app


class FakeService:
    ready = True
    device = "cpu"
    metadata = {"category": "toy", "image_size": 32, "resize": 40}
    calibration = None
    history = []

    def info(self):
        return {
            "ready": True,
            "artifact_dir": None,
            "metadata": self.metadata,
            "model": {"bank_size": 1, "layers": ["layer2"]},
            "calibration": self.calibration,
            "history_size": len(self.history),
            "device": "cpu",
        }

    def metrics(self, results_dir=None):
        return {"history": {"n": 0}}

    def calibrate(self, images, alpha, mode, n_align, n_cal, allow_overlap=False):
        self.calibration = {
            "threshold": 0.4,
            "alpha": alpha,
            "n": n_cal,
            "k": 1,
            "guarantee": n_cal >= 19,
            "n_min": 19,
            "n_align": n_align,
            "mode": mode,
            "disjoint": True,
            "source_threshold": 0.3,
            "seconds": 0.1,
        }
        return self.calibration

    def predict(self, image, use_alignment=True, use_conformal=True, return_map=True):
        block = {"score": 0.5, "threshold": 0.4, "is_anomaly": True, "latency_ms": 1.0}
        return {
            "score": 0.5,
            "threshold": 0.4,
            "is_anomaly": True,
            "mode": "B2:adabn+B3",
            "latency_ms": 1.0,
            "calibrated": True,
            "vanilla": block,
            "proposed": block,
            "drift": {"layer2": 0.1},
            "anomaly_map_png": None,
            "image_png": None,
        }

    def predict_batch(self, images, use_alignment=True, use_conformal=True, return_map=False):
        return {
            "n": len(images),
            "n_anomalies": len(images),
            "scores": [0.5] * len(images),
            "is_anomaly": [True] * len(images),
            "results": [self.predict(images[i : i + 1]) for i in range(len(images))],
        }

    def samples(self):
        return []

    def sample_path(self, name):
        return None

    def reset(self):
        self.calibration = None
        return {"ok": True, "calibration": None, "history_size": 0}


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), color=(120, 80, 40)).save(buffer, format="PNG")
    return buffer.getvalue()


def _client():
    return TestClient(create_app(FakeService()))


def test_health():
    client = _client()
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["ready"] is True
    assert response.json()["category"] == "toy"


def test_predict():
    client = _client()
    response = client.post(
        "/predict",
        files={"file": ("x.png", _png_bytes(), "image/png")},
        data={"use_alignment": "true", "use_conformal": "true", "return_map": "false"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["is_anomaly"] is True
    assert body["vanilla"]["score"] == 0.5
    assert body["drift"]["layer2"] == 0.1


def test_calibrate():
    client = _client()
    files = [("files", (f"{i}.png", _png_bytes(), "image/png")) for i in range(3)]
    response = client.post(
        "/calibrate",
        files=files,
        data={"alpha": "0.1", "mode": "adabn", "n_align": "1", "n_cal": "2"},
    )
    assert response.status_code == 200
    assert response.json()["mode"] == "adabn"


def test_metrics_and_info():
    client = _client()
    assert client.get("/metrics").status_code == 200
    assert client.get("/model/info").status_code == 200
    assert client.get("/samples").status_code == 200
    assert client.post("/reset").status_code == 200


def test_predict_without_model_returns_503():
    class NotReady(FakeService):
        ready = False

        def info(self):
            data = super().info()
            data["ready"] = False
            return data

    client = TestClient(create_app(NotReady()))
    response = client.post(
        "/predict",
        files={"file": ("x.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 503
