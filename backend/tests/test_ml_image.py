from app.detectors.ml_image import predict_image


def test_missing_weights_are_reported_not_fabricated(monkeypatch, tmp_path):
    monkeypatch.setattr("app.detectors.ml_image.MODEL_PATH", str(tmp_path / "missing.pt"))
    try:
        predict_image(str(tmp_path / "not-used.jpg"))
    except FileNotFoundError as exc:
        assert "weights are not configured" in str(exc)
    else:
        raise AssertionError("Missing model weights must not produce a prediction")
