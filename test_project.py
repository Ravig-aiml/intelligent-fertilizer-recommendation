"""End-to-end verification suite for Intelligent Fertilizer Recommendation (SIP)."""

from app import app


def main() -> None:
    client = app.test_client()

    # 1. Overview & ML Analytics
    r = client.get("/api/overview")
    assert r.status_code == 200, f"/api/overview failed: {r.status_code}"
    overview = r.get_json()
    print("GET /api/overview OK -> Best Model:", overview["analytics"]["best_model"])
    for m in overview["analytics"]["model_metrics"]:
        print(f"  - {m['model']}: Test={m['accuracy']}%, CV={m['cv_accuracy']}%, F1={m['f1_score']}%")
    for sc in overview["analytics"]["scaling_comparison"]:
        print(f"  - Scaling {sc['model']}: Unscaled={sc['unscaled_accuracy']}% -> Scaled={sc['scaled_accuracy']}% (+{sc['gain']}%)")

    # 2. Built React SPA + Assets
    r_root = client.get("/")
    assert r_root.status_code == 200, f"/ failed: {r_root.status_code}"
    html = r_root.data.decode("utf-8")
    assert '<div id="root"></div>' in html and "assets/" in html
    print(f"GET / (React SPA) OK ({len(html)} bytes)")

    # 3. Predict Fertilizer across all 4 candidate models
    scenarios = [
        {"N": 24, "P": 48, "K": 44, "Temperature": 26.5, "Humidity": 84, "pH": 6.2, "Rainfall": 225, "Soil Type": "Sandy", "Crop Type": "Rice", "model": "SVM"},
        {"N": 28, "P": 14, "K": 36, "Temperature": 25.0, "Humidity": 58, "pH": 6.1, "Rainfall": 72, "Soil Type": "Red", "Crop Type": "Pulses", "model": "Random Forest"},
        {"N": 98, "P": 20, "K": 24, "Temperature": 19.5, "Humidity": 74, "pH": 5.8, "Rainfall": 105, "Soil Type": "Sandy", "Crop Type": "Potato", "model": "KNN"},
        {"N": 26, "P": 16, "K": 56, "Temperature": 20.0, "Humidity": 56, "pH": 7.1, "Rainfall": 76, "Soil Type": "Black", "Crop Type": "Wheat", "model": "Decision Tree"},
    ]
    for s in scenarios:
        rp = client.post("/api/predict-fertilizer", json=s)
        assert rp.status_code == 200, f"predict failed: {rp.data}"
        pred = rp.get_json()
        top_feat = pred["parameter_contributions"][0]
        print(
            f"POST /api/predict-fertilizer ({s['model']}, {s['Crop Type']}) -> "
            f"{pred['recommended_fertilizer']} ({pred['confidence']}%) | "
            f"Top Driver: {top_feat['feature']} ({top_feat['share_percent']}%)"
        )

    # 4. Crop Recommendation Dataset Endpoint
    rc = client.post(
        "/api/recommend-crop",
        json={"N": 88, "P": 44, "K": 42, "Temperature": 26.0, "Humidity": 84, "pH": 6.2, "Rainfall": 220, "model": "Random Forest"},
    )
    assert rc.status_code == 200, f"recommend-crop failed: {rc.data}"
    crop = rc.get_json()
    print(f"POST /api/recommend-crop OK -> {crop['recommended_crop']} ({crop['suitability']}%)")

    # 5. Dataset Sample Explorer
    rd = client.get("/api/dataset-sample")
    assert rd.status_code == 200, f"dataset-sample failed: {rd.status_code}"
    ds = rd.get_json()
    print(f"GET /api/dataset-sample OK -> fert={len(ds['fertilizer_sample'])}, crop={len(ds['crop_sample'])}")

    print("ALL END-TO-END CHECKS PASSED.")


if __name__ == "__main__":
    main()
