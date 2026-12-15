"""
Agronomy reference profiles for crops, soils, and fertilizer classes.
Shared across dataset generation, ML explanation, and dashboard metadata.
"""

SOIL_TYPES = ["Sandy", "Loamy", "Black", "Red", "Clayey"]

SOIL_RETENTION = {
    "Sandy":  {"n_factor": 0.80, "p_factor": 0.90, "k_factor": 0.82, "ph_shift": -0.3, "note": "Fast drainage, higher nitrogen & potassium leaching"},
    "Loamy":  {"n_factor": 1.00, "p_factor": 1.00, "k_factor": 1.00, "ph_shift":  0.0, "note": "Balanced aeration, moisture, and nutrient holding"},
    "Black":  {"n_factor": 1.10, "p_factor": 1.05, "k_factor": 1.15, "ph_shift":  0.5, "note": "High clay-humus cation exchange, moisture retentive"},
    "Red":    {"n_factor": 0.88, "p_factor": 0.82, "k_factor": 0.92, "ph_shift": -0.4, "note": "Iron-rich, slightly acidic, prone to phosphorus fixation"},
    "Clayey": {"n_factor": 1.06, "p_factor": 0.95, "k_factor": 1.08, "ph_shift":  0.2, "note": "Slow percolation, strong nutrient retention"},
}

# Optimal target nutrient & climate ranges per crop
CROP_PROFILES = {
    "Rice":        {"N": (75, 105), "P": (35, 58),  "K": (35, 50),  "Temperature": (21, 32), "Humidity": (76, 92), "pH": (5.5, 7.0), "Rainfall": (170, 270)},
    "Maize":       {"N": (65, 100), "P": (38, 60),  "K": (18, 32),  "Temperature": (19, 30), "Humidity": (55, 76), "pH": (5.8, 7.2), "Rainfall": (65, 125)},
    "Wheat":       {"N": (70, 105), "P": (40, 62),  "K": (30, 48),  "Temperature": (14, 25), "Humidity": (45, 70), "pH": (6.0, 7.5), "Rainfall": (50, 105)},
    "Cotton":      {"N": (95, 135), "P": (40, 62),  "K": (18, 30),  "Temperature": (23, 35), "Humidity": (55, 78), "pH": (6.0, 7.8), "Rainfall": (60, 115)},
    "Sugarcane":   {"N": (90, 130), "P": (45, 70),  "K": (45, 75),  "Temperature": (24, 36), "Humidity": (68, 88), "pH": (6.0, 7.6), "Rainfall": (130, 220)},
    "Millets":     {"N": (35, 65),  "P": (25, 45),  "K": (20, 38),  "Temperature": (25, 38), "Humidity": (35, 60), "pH": (5.5, 7.5), "Rainfall": (35, 75)},
    "Pulses":      {"N": (18, 42),  "P": (45, 72),  "K": (25, 45),  "Temperature": (20, 31), "Humidity": (45, 70), "pH": (6.0, 7.5), "Rainfall": (45, 95)},
    "Oil seeds":   {"N": (40, 70),  "P": (40, 65),  "K": (35, 58),  "Temperature": (22, 33), "Humidity": (48, 72), "pH": (6.0, 7.4), "Rainfall": (55, 110)},
    "Barley":      {"N": (50, 82),  "P": (35, 55),  "K": (25, 42),  "Temperature": (12, 23), "Humidity": (40, 65), "pH": (6.2, 7.8), "Rainfall": (40, 85)},
    "Ground Nuts": {"N": (20, 45),  "P": (45, 75),  "K": (35, 60),  "Temperature": (24, 34), "Humidity": (50, 74), "pH": (5.8, 7.0), "Rainfall": (60, 120)},
    "Paddy":       {"N": (80, 115), "P": (35, 55),  "K": (35, 52),  "Temperature": (22, 33), "Humidity": (78, 94), "pH": (5.4, 6.8), "Rainfall": (180, 285)},
    "Tobacco":     {"N": (55, 85),  "P": (38, 60),  "K": (55, 85),  "Temperature": (20, 30), "Humidity": (55, 75), "pH": (5.6, 6.8), "Rainfall": (70, 130)},
    "Coffee":      {"N": (85, 120), "P": (22, 42),  "K": (28, 46),  "Temperature": (20, 28), "Humidity": (55, 78), "pH": (5.8, 6.9), "Rainfall": (130, 210)},
    "Tomato":      {"N": (65, 95),  "P": (50, 80),  "K": (50, 80),  "Temperature": (19, 29), "Humidity": (58, 78), "pH": (5.8, 7.0), "Rainfall": (60, 115)},
    "Potato":      {"N": (75, 110), "P": (55, 85),  "K": (65, 100), "Temperature": (15, 24), "Humidity": (65, 85), "pH": (5.2, 6.5), "Rainfall": (75, 140)},
}

CROP_TYPES = list(CROP_PROFILES.keys())

FERTILIZER_CLASSES = [
    "Urea",
    "DAP",
    "14-15-14",
    "28-28",
    "17-17-17",
    "20-20",
    "10-26-26",
]

FERTILIZER_METADATA = {
    "Urea": {
        "npk_ratio": "46-0-0",
        "primary_role": "Rapid Nitrogen Replenishment",
        "summary": "Concentrated nitrogen source ideal when soil N is severely depleted relative to crop demand.",
        "best_for": "Vegetative leaf & tillering growth in Rice, Wheat, Maize, Cotton, and Sugarcane.",
        "application_tip": "Split application in moist soil; avoid surface broadcast in hot dry winds to curb volatilization.",
    },
    "DAP": {
        "npk_ratio": "18-46-0",
        "primary_role": "Starter Phosphorus & Moderate Nitrogen",
        "summary": "Diammonium Phosphate targets strong phosphorus deficiency while supplying starter nitrogen.",
        "best_for": "Root establishment, Pulses, Ground Nuts, and early seeding stages in Red/low-P soils.",
        "application_tip": "Place near root zone at sowing; performs well in neutral to slightly acidic soils.",
    },
    "14-15-14": {
        "npk_ratio": "14-15-14",
        "primary_role": "Balanced Maintenance NPK (Mild P Focus)",
        "summary": "Uniform three-nutrient blend for soils with moderate multi-nutrient gaps and mild P deficit.",
        "best_for": "Sustained mid-season nutrition across Maize, Vegetables, Tobacco, and Oil seeds.",
        "application_tip": "Incorporate evenly before irrigation for steady N-P-K release.",
    },
    "28-28": {
        "npk_ratio": "28-28-0",
        "primary_role": "High Dual Nitrogen & Phosphorus Boost",
        "summary": "High-analysis NP complex when both Nitrogen and Phosphorus are low while Potassium is sufficient.",
        "best_for": "High-demand cereals (Wheat, Rice, Maize) grown on K-rich Black or Clayey soils.",
        "application_tip": "Apply as basal or early top-dress when K reserves are already adequate.",
    },
    "17-17-17": {
        "npk_ratio": "17-17-17",
        "primary_role": "Equal Triple-Balanced NPK",
        "summary": "Equal-part complete NPK complex correcting simultaneous mild-to-moderate N, P, and K shortfalls.",
        "best_for": "All-purpose crop replenishment in Loamy & Sandy soils needing balanced nutrition.",
        "application_tip": "Ideal basal fertilizer prior to planting or active canopy expansion.",
    },
    "20-20": {
        "npk_ratio": "20-20-0",
        "primary_role": "Moderate Dual Nitrogen & Phosphorus",
        "summary": "Balanced NP compound suited for moderate N and P deficits where K levels are healthy.",
        "best_for": "Millets, Barley, Cotton, and mid-cycle cereal nutrition.",
        "application_tip": "Pair with adequate soil moisture; monitor soil pH if below 5.8.",
    },
    "10-26-26": {
        "npk_ratio": "10-26-26",
        "primary_role": "High Phosphorus & Potassium Complex",
        "summary": "Rich in P and K with low N—targets flowering, tuber bulking, pod fill, and stress resilience.",
        "best_for": "Potato, Tomato, Sugarcane, Tobacco, Ground Nuts, and Pulses with low P & K.",
        "application_tip": "Apply during pre-flowering, tuber initiation, or root-bulking stages.",
    },
}

FEATURE_LABELS = {
    "N": "Nitrogen (N)",
    "P": "Phosphorus (P)",
    "K": "Potassium (K)",
    "Temperature": "Temperature (°C)",
    "Humidity": "Humidity (%)",
    "pH": "Soil pH",
    "Rainfall": "Rainfall (mm)",
    "Soil Type": "Soil Type",
    "Crop Type": "Crop Type",
}
