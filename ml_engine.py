"""
Machine Learning Engine for:
Intelligent Fertilizer Recommendation Based on Soil and Crop Condition
& Integrated Crop Selection Advisor.

Trains and evaluates 4 candidate ML models:
- Decision Tree (Tree-based, unscaled features)
- Random Forest (Tree ensemble, unscaled features)
- KNN (Distance-based, StandardScaler applied to N, P, K & continuous features)
- SVM (Kernel/margin-based, StandardScaler applied to N, P, K & continuous features)

Also measures:
- KNN & SVM accuracy BEFORE vs. AFTER scaling N, P, K & numeric features
- Tree vs. Distance feature importance (Gini MDI + Permutation Importance across all 9 features)
- Local per-prediction soil parameter contribution & agronomy explanation
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from agronomy_profiles import (
    CROP_PROFILES,
    CROP_TYPES,
    FEATURE_LABELS,
    FERTILIZER_CLASSES,
    FERTILIZER_METADATA,
    SOIL_RETENTION,
    SOIL_TYPES,
)
from generate_datasets import ensure_datasets

NUMERIC_FEATURES = ["N", "P", "K", "Temperature", "Humidity", "pH", "Rainfall"]
CATEGORICAL_FEATURES = ["Soil Type", "Crop Type"]
ALL_FERT_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

MODEL_KEYS = ["Decision Tree", "Random Forest", "KNN", "SVM"]
MODEL_FAMILY = {
    "Decision Tree": "Tree-Based",
    "Random Forest": "Tree-Based Ensemble",
    "KNN": "Distance-Based (Scaled)",
    "SVM": "Kernel Margin (Scaled)",
}


def _make_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    num_transformer = StandardScaler() if scale_numeric else "passthrough"
    cat_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, NUMERIC_FEATURES),
            ("cat", cat_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def _build_fertilizer_pipeline(model_name: str, scale_numeric: bool = True) -> Pipeline:
    if model_name == "Decision Tree":
        clf = DecisionTreeClassifier(max_depth=10, min_samples_leaf=4, random_state=42)
        prep = _make_preprocessor(scale_numeric=False)
    elif model_name == "Random Forest":
        clf = RandomForestClassifier(
            n_estimators=160,
            max_depth=14,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        prep = _make_preprocessor(scale_numeric=False)
    elif model_name == "KNN":
        clf = KNeighborsClassifier(n_neighbors=7, weights="distance", metric="minkowski")
        prep = _make_preprocessor(scale_numeric=scale_numeric)
    elif model_name == "SVM":
        clf = SVC(C=4.0, kernel="rbf", gamma="scale", probability=True, random_state=42)
        prep = _make_preprocessor(scale_numeric=scale_numeric)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return Pipeline(steps=[("preprocessor", prep), ("classifier", clf)])


def _build_crop_pipeline(model_name: str) -> Pipeline:
    if model_name == "Decision Tree":
        return Pipeline([("clf", DecisionTreeClassifier(max_depth=11, min_samples_leaf=3, random_state=42))])
    if model_name == "Random Forest":
        return Pipeline([("clf", RandomForestClassifier(n_estimators=120, max_depth=14, random_state=42, n_jobs=-1))])
    if model_name == "KNN":
        return Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=7, weights="distance"))])
    if model_name == "SVM":
        return Pipeline([("scaler", StandardScaler()), ("clf", SVC(C=3.5, kernel="rbf", probability=True, random_state=42))])
    raise ValueError(f"Unsupported crop model: {model_name}")


def _aggregate_tree_gini_importance(pipe: Pipeline) -> dict[str, float]:
    prep: ColumnTransformer = pipe.named_steps["preprocessor"]
    clf = pipe.named_steps["classifier"]
    importances = clf.feature_importances_
    names = prep.get_feature_names_out()

    agg = {feat: 0.0 for feat in ALL_FERT_FEATURES}
    for raw_name, val in zip(names, importances):
        if raw_name.startswith("num__"):
            feat = raw_name.replace("num__", "", 1)
            if feat in agg:
                agg[feat] += float(val)
        elif raw_name.startswith("cat__Soil Type_"):
            agg["Soil Type"] += float(val)
        elif raw_name.startswith("cat__Crop Type_"):
            agg["Crop Type"] += float(val)

    total = sum(agg.values()) or 1.0
    return {k: round((v / total) * 100.0, 2) for k, v in agg.items()}


class SmartFarmingMLEngine:
    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)
        self.data_dir = self.base_dir / "data"
        self.cache_path = self.base_dir / "models_cache.joblib"
        self.fert_path, self.crop_path = ensure_datasets(self.data_dir)

        self.fert_df = pd.read_csv(self.fert_path)
        self.crop_df = pd.read_csv(self.crop_path)

        self.fert_models: dict[str, Pipeline] = {}
        self.crop_models: dict[str, Pipeline] = {}
        self.analytics: dict[str, Any] = {}
        self.baseline_row: dict[str, Any] = {}

        self._load_or_train()

    def _load_or_train(self) -> None:
        if self.cache_path.exists():
            try:
                bundle = joblib.load(self.cache_path)
                if bundle.get("version") == "1.0":
                    self.fert_models = bundle["fert_models"]
                    self.crop_models = bundle["crop_models"]
                    self.analytics = bundle["analytics"]
                    self.baseline_row = bundle["baseline_row"]
                    return
            except Exception:
                pass
        self.train_all()

    def train_all(self) -> None:
        # 1. Fertilizer Recommendation Split
        X = self.fert_df[ALL_FERT_FEATURES]
        y = self.fert_df["Fertilizer Name"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )

        # Compute median/mode baseline for perturbation explainability
        self.baseline_row = {
            **{col: float(X_train[col].median()) for col in NUMERIC_FEATURES},
            "Soil Type": str(X_train["Soil Type"].mode()[0]),
            "Crop Type": str(X_train["Crop Type"].mode()[0]),
        }

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        model_metrics = []
        confusion_matrices = {}
        perm_importances = {}
        tree_gini_importances = {}

        for name in MODEL_KEYS:
            t0 = time.perf_counter()
            pipe = _build_fertilizer_pipeline(name, scale_numeric=True)
            pipe.fit(X_train, y_train)
            train_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            y_pred = pipe.predict(X_test)
            acc = round(float(accuracy_score(y_test, y_pred)) * 100.0, 2)
            prec = round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)) * 100.0, 2)
            rec = round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)) * 100.0, 2)
            f1 = round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)) * 100.0, 2)

            cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
            cv_mean = round(float(cv_scores.mean()) * 100.0, 2)
            cv_std = round(float(cv_scores.std()) * 100.0, 2)

            cm = confusion_matrix(y_test, y_pred, labels=FERTILIZER_CLASSES)
            confusion_matrices[name] = {
                "labels": FERTILIZER_CLASSES,
                "matrix": cm.tolist(),
            }

            # Permutation importance over original 9 input columns (apples-to-apples!)
            perm = permutation_importance(
                pipe, X_test, y_test, n_repeats=8, random_state=42, scoring="accuracy"
            )
            raw_perm = np.maximum(perm.importances_mean, 0.0)
            total_perm = float(raw_perm.sum()) or 1.0
            perm_importances[name] = {
                feat: round(float(val / total_perm) * 100.0, 2)
                for feat, val in zip(ALL_FERT_FEATURES, raw_perm)
            }

            if name in ("Decision Tree", "Random Forest"):
                tree_gini_importances[name] = _aggregate_tree_gini_importance(pipe)

            self.fert_models[name] = pipe
            model_metrics.append({
                "model": name,
                "family": MODEL_FAMILY[name],
                "scaled": name in ("KNN", "SVM"),
                "accuracy": acc,
                "cv_accuracy": cv_mean,
                "cv_std": cv_std,
                "precision": prec,
                "recall": rec,
                "f1_score": f1,
                "train_ms": train_ms,
            })

        # 2. Scaling Ablation for KNN & SVM (Before vs After scaling N, P, K & numeric features)
        scaling_comparison = []
        for name in ("KNN", "SVM"):
            unscaled_pipe = _build_fertilizer_pipeline(name, scale_numeric=False)
            unscaled_pipe.fit(X_train, y_train)
            unscaled_acc = round(float(accuracy_score(y_test, unscaled_pipe.predict(X_test))) * 100.0, 2)
            scaled_acc = next(m["accuracy"] for m in model_metrics if m["model"] == name)
            scaling_comparison.append({
                "model": name,
                "unscaled_accuracy": unscaled_acc,
                "scaled_accuracy": scaled_acc,
                "gain": round(scaled_acc - unscaled_acc, 2),
            })

        # 3. Tree vs Distance Feature Importance Comparison Summary
        tree_avg = {
            feat: round(0.5 * (perm_importances["Decision Tree"][feat] + perm_importances["Random Forest"][feat]), 2)
            for feat in ALL_FERT_FEATURES
        }
        dist_avg = {
            feat: round(0.5 * (perm_importances["KNN"][feat] + perm_importances["SVM"][feat]), 2)
            for feat in ALL_FERT_FEATURES
        }
        tree_vs_distance = [
            {
                "feature": feat,
                "label": FEATURE_LABELS[feat],
                "decision_tree": perm_importances["Decision Tree"][feat],
                "random_forest": perm_importances["Random Forest"][feat],
                "knn": perm_importances["KNN"][feat],
                "svm": perm_importances["SVM"][feat],
                "tree_avg": tree_avg[feat],
                "distance_avg": dist_avg[feat],
                "rf_gini": tree_gini_importances["Random Forest"][feat],
                "dt_gini": tree_gini_importances["Decision Tree"][feat],
            }
            for feat in ALL_FERT_FEATURES
        ]

        # 4. Crop Recommendation Models (7 features -> Crop Type)
        Xc = self.crop_df[NUMERIC_FEATURES]
        yc = self.crop_df["Crop Type"]
        Xc_train, Xc_test, yc_train, yc_test = train_test_split(
            Xc, yc, test_size=0.20, random_state=42, stratify=yc
        )
        crop_metrics = []
        for name in MODEL_KEYS:
            cp = _build_crop_pipeline(name)
            cp.fit(Xc_train, yc_train)
            c_acc = round(float(accuracy_score(yc_test, cp.predict(Xc_test))) * 100.0, 2)
            self.crop_models[name] = cp
            crop_metrics.append({"model": name, "accuracy": c_acc})

        # Dataset summary statistics
        fert_dist = self.fert_df["Fertilizer Name"].value_counts().to_dict()
        soil_dist = self.fert_df["Soil Type"].value_counts().to_dict()
        crop_dist = self.fert_df["Crop Type"].value_counts().to_dict()
        npk_by_fert = (
            self.fert_df.groupby("Fertilizer Name")[["N", "P", "K", "pH", "Rainfall"]]
            .mean()
            .round(1)
            .to_dict(orient="index")
        )

        best_model = max(model_metrics, key=lambda m: m["accuracy"])["model"]

        self.analytics = {
            "dataset": {
                "fertilizer_rows": int(len(self.fert_df)),
                "crop_rows": int(len(self.crop_df)),
                "train_rows": int(len(X_train)),
                "test_rows": int(len(X_test)),
                "num_features": len(ALL_FERT_FEATURES),
                "num_fertilizer_classes": len(FERTILIZER_CLASSES),
                "num_crop_classes": len(CROP_TYPES),
                "fertilizer_distribution": fert_dist,
                "soil_distribution": soil_dist,
                "crop_distribution": crop_dist,
                "npk_means_by_fertilizer": npk_by_fert,
            },
            "best_model": best_model,
            "model_metrics": model_metrics,
            "scaling_comparison": scaling_comparison,
            "confusion_matrices": confusion_matrices,
            "tree_vs_distance": tree_vs_distance,
            "crop_model_metrics": crop_metrics,
        }

        joblib.dump(
            {
                "version": "1.0",
                "fert_models": self.fert_models,
                "crop_models": self.crop_models,
                "analytics": self.analytics,
                "baseline_row": self.baseline_row,
            },
            self.cache_path,
        )

    def predict_fertilizer(self, payload: dict[str, Any]) -> dict[str, Any]:
        selected_model = payload.get("model", "Random Forest")
        if selected_model not in self.fert_models:
            selected_model = "Random Forest"

        sample = {
            "N": float(payload["N"]),
            "P": float(payload["P"]),
            "K": float(payload["K"]),
            "Temperature": float(payload["Temperature"]),
            "Humidity": float(payload["Humidity"]),
            "pH": float(payload["pH"]),
            "Rainfall": float(payload["Rainfall"]),
            "Soil Type": str(payload["Soil Type"]),
            "Crop Type": str(payload["Crop Type"]),
        }
        input_df = pd.DataFrame([sample])[ALL_FERT_FEATURES]

        all_predictions = {}
        votes: dict[str, int] = {}
        for name in MODEL_KEYS:
            pipe = self.fert_models[name]
            probs = pipe.predict_proba(input_df)[0]
            classes = list(pipe.classes_)
            ranked = sorted(
                [{"fertilizer": c, "probability": round(float(p) * 100.0, 2)} for c, p in zip(classes, probs)],
                key=lambda d: d["probability"],
                reverse=True,
            )
            top_class = ranked[0]["fertilizer"]
            votes[top_class] = votes.get(top_class, 0) + 1
            all_predictions[name] = {
                "predicted": top_class,
                "confidence": ranked[0]["probability"],
                "top_3": ranked[:3],
                "all_probabilities": ranked,
            }

        active_res = all_predictions[selected_model]
        recommended = active_res["predicted"]
        consensus_class = max(votes.items(), key=lambda kv: kv[1])[0]

        contributions = self._explain_soil_parameters(sample, recommended, selected_model)
        crop_gap = self._compute_crop_nutrient_gap(sample)

        return {
            "selected_model": selected_model,
            "recommended_fertilizer": recommended,
            "confidence": active_res["confidence"],
            "consensus_fertilizer": consensus_class,
            "consensus_agreement": f"{votes[consensus_class]}/{len(MODEL_KEYS)} models agree",
            "metadata": FERTILIZER_METADATA[recommended],
            "model_predictions": all_predictions,
            "parameter_contributions": contributions,
            "crop_nutrient_gap": crop_gap,
            "inputs": sample,
        }

    def _explain_soil_parameters(
        self, sample: dict[str, Any], target_class: str, model_name: str
    ) -> list[dict[str, Any]]:
        pipe = self.fert_models[model_name]
        classes = list(pipe.classes_)
        target_idx = classes.index(target_class)

        base_df = pd.DataFrame([sample])[ALL_FERT_FEATURES]
        base_prob = float(pipe.predict_proba(base_df)[0][target_idx])

        crop = sample["Crop Type"]
        soil = sample["Soil Type"]
        prof = CROP_PROFILES.get(crop, CROP_PROFILES["Rice"])
        ret = SOIL_RETENTION.get(soil, SOIL_RETENTION["Loamy"])

        contributions = []
        for feat in ALL_FERT_FEATURES:
            perturbed = dict(sample)
            if feat in NUMERIC_FEATURES:
                if feat in prof:
                    neutral_val = 0.5 * (prof[feat][0] + prof[feat][1])
                else:
                    neutral_val = self.baseline_row[feat]
                perturbed[feat] = neutral_val
            else:
                perturbed[feat] = self.baseline_row[feat]

            pert_df = pd.DataFrame([perturbed])[ALL_FERT_FEATURES]
            pert_prob = float(pipe.predict_proba(pert_df)[0][target_idx])
            delta = base_prob - pert_prob

            # Also incorporate agronomy deviation magnitude for clear interpretability
            reason = self._parameter_reason(feat, sample[feat], prof, ret, target_class)
            contributions.append({
                "feature": feat,
                "label": FEATURE_LABELS[feat],
                "value": sample[feat],
                "raw_impact": round(delta * 100.0, 2),
                "abs_impact": abs(delta),
                "direction": "Supports Recommendation" if delta >= 0 else "Offsets Recommendation",
                "reason": reason,
            })

        total_abs = sum(c["abs_impact"] for c in contributions) or 1.0
        for c in contributions:
            c["share_percent"] = round((c["abs_impact"] / total_abs) * 100.0, 1)
            del c["abs_impact"]

        contributions.sort(key=lambda x: x["share_percent"], reverse=True)
        return contributions

    def _parameter_reason(
        self,
        feat: str,
        val: Any,
        prof: dict[str, tuple[float, float]],
        ret: dict[str, Any],
        target_class: str,
    ) -> str:
        if feat in ("N", "P", "K"):
            lo, hi = prof[feat]
            opt = round(0.5 * (lo + hi), 1)
            if val < lo:
                return f"Deficient ({val} vs crop optimal {lo}–{hi}); strongly increases need for {target_class}."
            if val > hi:
                return f"Surplus ({val} vs optimal {lo}–{hi}); shifts blend away from excess {feat}."
            return f"Within target band ({lo}–{hi}, midpoint {opt})."
        if feat == "pH":
            lo, hi = prof["pH"]
            if val < lo:
                return f"Acidic pH ({val} < {lo}) reduces P availability and alters uptake."
            if val > hi:
                return f"Alkaline pH ({val} > {hi}) increases ammonia volatilization risk."
            return f"Optimal pH ({val}) for nutrient solubility ({lo}–{hi})."
        if feat == "Rainfall":
            lo, hi = prof["Rainfall"]
            if val > hi:
                return f"High rainfall ({val} mm) accelerates N & K leaching."
            if val < lo:
                return f"Low rainfall ({val} mm) favors moisture-efficient steady release."
            return f"Moderate rainfall ({val} mm) matches crop water window."
        if feat == "Temperature":
            lo, hi = prof["Temperature"]
            return f"{val}°C vs ideal {lo}–{hi}°C affects mineralization & root uptake."
        if feat == "Humidity":
            lo, hi = prof["Humidity"]
            return f"{val}% humidity vs {lo}–{hi}% modulates transpiration nutrient flow."
        if feat == "Soil Type":
            return f"{val} soil: {ret['note']}."
        if feat == "Crop Type":
            return f"{val} nutrient demand profile anchors N-P-K requirement ratios."
        return ""

    def _compute_crop_nutrient_gap(self, sample: dict[str, Any]) -> list[dict[str, Any]]:
        crop = sample["Crop Type"]
        soil = sample["Soil Type"]
        prof = CROP_PROFILES.get(crop, CROP_PROFILES["Rice"])
        ret = SOIL_RETENTION.get(soil, SOIL_RETENTION["Loamy"])

        items = []
        for nutrient, factor_key in [("N", "n_factor"), ("P", "p_factor"), ("K", "k_factor")]:
            lo, hi = prof[nutrient]
            opt = round(0.5 * (lo + hi), 1)
            effective = round(float(sample[nutrient]) * ret[factor_key], 1)
            status = "Deficient" if effective < lo else ("Optimal" if effective <= hi else "Surplus")
            items.append({
                "nutrient": nutrient,
                "measured": float(sample[nutrient]),
                "effective": effective,
                "optimal_low": lo,
                "optimal_high": hi,
                "optimal_mid": opt,
                "gap": round(opt - effective, 1),
                "status": status,
            })
        return items

    def recommend_crop(self, payload: dict[str, Any]) -> dict[str, Any]:
        selected_model = payload.get("model", "Random Forest")
        if selected_model not in self.crop_models:
            selected_model = "Random Forest"

        sample = {col: float(payload[col]) for col in NUMERIC_FEATURES}
        df_in = pd.DataFrame([sample])[NUMERIC_FEATURES]

        pipe = self.crop_models[selected_model]
        probs = pipe.predict_proba(df_in)[0]
        classes = list(pipe.classes_)
        ranked = sorted(
            [{"crop": c, "suitability": round(float(p) * 100.0, 2)} for c, p in zip(classes, probs)],
            key=lambda d: d["suitability"],
            reverse=True,
        )

        top_crops = []
        for item in ranked[:4]:
            prof = CROP_PROFILES[item["crop"]]
            top_crops.append({
                **item,
                "optimal_ranges": {k: list(v) for k, v in prof.items()},
            })

        return {
            "model": selected_model,
            "recommended_crop": top_crops[0]["crop"],
            "suitability": top_crops[0]["suitability"],
            "top_crops": top_crops,
            "inputs": sample,
        }
