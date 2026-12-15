# Intelligent Fertilizer Recommendation Based on Soil and Crop Condition

**Domain Category:** Agriculture and Smart Farming  
**Problem Statement:** Recommend Suitable Fertilizer Based on Soil Nutrient Levels and Crop Requirements  

---

## Project Overview

This project combines a **Python `scikit-learn` + Flask ML Engine** with an **Interactive Smart Farming React Dashboard** featuring a **Pull-Cord Lamp Theme Switcher** (8 dynamic glow themes including the 5 hues `[45, 182, 345, 150, 220]` plus 3 extra palettes—with no login or sign-up wall).

### Inputs & Target Output
- **Input Features (9):** `N` (Nitrogen), `P` (Phosphorus), `K` (Potassium), `Temperature` (°C), `Humidity` (%), `pH`, `Rainfall` (mm), `Soil Type` (`Sandy`, `Loamy`, `Black`, `Red`, `Clayey`), and `Crop Type` (15 crops).
- **Target Variable:** `Fertilizer Name / Nutrient Class` (`Urea`, `DAP`, `14-15-14`, `28-28`, `17-17-17`, `20-20`, `10-26-26`).

### Candidate Machine Learning Models & Research Findings
- **Decision Tree** (unscaled tree splits)
- **Random Forest** (unscaled 160-tree ensemble)
- **KNN** (`StandardScaler` applied to `N`, `P`, `K` & continuous features)
- **SVM** (RBF kernel with `StandardScaler` applied to `N`, `P`, `K` & continuous features)

Key research modules built into the dashboard:
1. **Recommendation Accuracy Comparison:** Test accuracy, 5-fold stratified CV accuracy, macro precision/recall/F1, and interactive 7×7 confusion matrices.
2. **Feature Scaling Proof:** Empirical accuracy comparison of `KNN` and `SVM` *before* vs. *after* scaling `N, P, K` and continuous features.
3. **Tree vs. Distance Feature Importance:** Side-by-side Permutation Importance & Tree Gini MDI comparison across all 9 soil/climate/crop parameters.
4. **Soil Parameter Contribution Explainability:** Per-prediction local perturbation explanation and soil-adjusted crop nutrient gap analysis.
5. **Integrated Crop Selection Advisor:** Trained on the `Crop Recommendation` dataset (`data/crop_recommendation.csv`) to recommend top crops from soil & climate readings and pass them directly into the Fertilizer Advisor.

---

## How to Open & Run in VS Code

1. Open the **`SIP`** folder in VS Code (`File → Open Folder... → SIP`).
2. Make sure Python dependencies are installed (already installed if running in the workspace environment):
   ```bash
   pip install -r requirements.txt
   ```
3. Run the unified Flask + ML Dashboard server (or press **F5** using `.vscode/launch.json`):
   ```bash
   python app.py
   ```
4. Open your browser to: **http://127.0.0.1:5000**

*(Optional Frontend Dev Mode:)* If you modify React files in `frontend/src/`, rebuild into `static/dist/` with:
```bash
cd frontend
npm run build
```
