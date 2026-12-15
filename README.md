# Intelligent Fertilizer Recommendation Based on Soil and Crop Condition

**Domain Category:** Agriculture and Smart Farming  
**Problem Statement:** Recommend Suitable Fertilizer Based on Soil Nutrient Levels and Crop Requirements  

An end-to-end Machine Learning and interactive web dashboard system that recommends the optimal fertilizer nutrient class from soil chemistry, weather conditions, soil type, and crop requirements—paired with an integrated Crop Selection advisor, feature-scaling ablation analysis, tree-vs-distance feature importance comparison, soil parameter explainability, and an interactive **8-color Pull-Cord Lamp theme switcher** (with no login or sign-up wall).

---

## Key Features & What Makes This Project Special

1. **Two-Stage Crop Selection + Fertilizer Pipeline**
   - Includes both a **Fertilizer Recommendation dataset** (`2,100` rows, `7` classes) and a **Crop Recommendation dataset** (`1,650` rows, `15` crops).
   - Users can either select a crop directly or run the **Crop Selection** module first and transfer the recommended crop and soil readings straight into the **Fertilizer Advisor**.
2. **Empirical Feature Scaling Proof (`N, P, K`)**
   - Explicitly applies `StandardScaler` to `N`, `P`, `K`, and continuous weather features before training distance/kernel models (`KNN` and `SVM`), while keeping tree models (`Decision Tree` and `Random Forest`) on raw physical units.
   - Measures and visualizes exact accuracy **before vs. after scaling** (`+8.09%` for KNN, `+20.24%` for SVM).
3. **Tree vs. Distance Feature Importance Comparison**
   - Compares normalized Permutation Importance across Tree models (`Decision Tree`, `Random Forest`) and Distance/Kernel models (`KNN`, `SVM`) alongside Tree Gini MDI importance across all 9 input variables.
4. **Per-Prediction Soil Parameter Explainability**
   - Computes local perturbation contribution shares (`%`) and soil-adjusted `N`, `P`, `K` nutrient gaps (`Deficient`, `Optimal`, `Surplus`) so users see *why* each fertilizer was recommended.
5. **Interactive Pull-Cord Lamp Dashboard (No Login Page)**
   - Built with React, Vite, and Tailwind CSS using CSS `--hue` variables driven by a clickable pull-cord desk lamp cycling through **8 glow themes** (`150° Emerald`, `45° Amber Gold`, `182° Cyan Hydro`, `345° Crimson Blossom`, `220° Sapphire Sky`, `275° Lavender Orchid`, `22° Terracotta Sunset`, and `88° Lime Chlorophyll`).

---

## Inputs, Outputs & Candidate Models

- **Input Features (9):**
  - `N` (Nitrogen, mg/kg)
  - `P` (Phosphorus, mg/kg)
  - `K` (Potassium, mg/kg)
  - `Temperature` (°C)
  - `Humidity` (%)
  - `pH` (Soil pH)
  - `Rainfall` (mm)
  - `Soil Type` (`Sandy`, `Loamy`, `Black`, `Red`, `Clayey`)
  - `Crop Type` (`Rice`, `Maize`, `Wheat`, `Cotton`, `Sugarcane`, `Millets`, `Pulses`, `Oil seeds`, `Barley`, `Ground Nuts`, `Paddy`, `Tobacco`, `Coffee`, `Tomato`, `Potato`)
- **Output Target (`Fertilizer Name / Nutrient Class`):**
  - `Urea` (`46-0-0`), `DAP` (`18-46-0`), `14-15-14`, `28-28` (`28-28-0`), `17-17-17`, `20-20` (`20-20-0`), `10-26-26`
- **Candidate Machine Learning Models:**
  - `Decision Tree` (`DecisionTreeClassifier`)
  - `Random Forest` (`RandomForestClassifier`, 160 trees)
  - `KNN` (`KNeighborsClassifier`, `k=7`, distance-weighted, scaled)
  - `SVM` (`SVC`, RBF kernel, `C=4.0`, scaled)

---

## Benchmark Results

### 1. Fertilizer Classification Performance (420 Stratified Test Rows, 60 per Class)

| Model | N, P, K Scaled | Test Accuracy | 5-Fold CV Mean | Precision | Recall | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree** | No | 81.19% | 79.58% (±3.18%) | 81.19% | 81.19% | 81.18% |
| **Random Forest** | No | 90.24% | 88.93% (±1.57%) | 90.24% | 90.24% | 90.20% |
| **KNN** | Yes (`StandardScaler`) | 83.57% | 84.11% (±1.73%) | 83.71% | 83.57% | 83.60% |
| **SVM (Best)** | Yes (`StandardScaler`) | **93.57%** | **93.75%** (±1.45%) | **93.61%** | **93.57%** | **93.58%** |

### 2. Impact of Scaling `N, P, K` & Climate Features

| Model | Unscaled Accuracy | Scaled Accuracy | Accuracy Gain |
| :--- | :---: | :---: | :---: |
| **KNN** | 75.48% | 83.57% | **+8.09%** |
| **SVM** | 73.33% | 93.57% | **+20.24%** |

### 3. Crop Selection Dataset Performance (330 Test Rows, 15 Crops)

- **SVM:** `88.48%` | **Random Forest:** `86.06%` | **KNN:** `86.06%` | **Decision Tree:** `76.97%`

---

## Tech Stack

- **Backend & ML:** Python `3.14`, Flask `3.1`, scikit-learn `1.10`, pandas `3.0`, numpy `2.5`, joblib `1.6`
- **Frontend Dashboard:** React `19`, Vite `6`, Tailwind CSS `v4`, `lucide-react`

---

## Project Structure

```text
SIP/
├── app.py                        # Flask API server & built React SPA host
├── ml_engine.py                  # ML pipelines, scaling ablation, XAI & evaluation
├── agronomy_profiles.py          # Crop nutrient bands, soil factors & fertilizer info
├── generate_datasets.py          # Reproducible fertilizer & crop dataset generator
├── test_project.py               # Automated API & SPA verification test suite
├── requirements.txt              # Python dependencies
├── data/
│   ├── fertilizer_recommendation.csv   # 2,100 rows (9 features -> 7 classes)
│   └── crop_recommendation.csv         # 1,650 rows (7 features -> 15 crops)
├── frontend/                     # React + Vite + Tailwind source code
│   └── src/
│       ├── App.jsx
│       ├── theme/lampThemes.js
│       └── components/
│           ├── InteractiveLamp.jsx
│           ├── FertilizerAdvisor.jsx
│           ├── CropSelectionAdvisor.jsx
│           ├── ModelComparisonView.jsx
│           └── FeatureImportanceDatasetView.jsx
└── static/dist/                  # Pre-built frontend served directly by Flask
```

---

## Installation & Running Locally

### 1. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Application
```bash
python app.py
```
Open your browser at **http://127.0.0.1:5000** (or press **F5** in VS Code using `.vscode/launch.json`).

### 3. Run Automated Verification Tests
```bash
python test_project.py
```

### 4. *(Optional)* Rebuild Frontend After Editing `frontend/src/`
```bash
cd frontend
npm install
npm run build
```
