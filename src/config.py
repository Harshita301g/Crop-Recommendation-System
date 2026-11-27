from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
MODEL_PATH = MODEL_DIR / "crop_model.joblib"

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"

SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# (min, max, default) used by the web app sliders
RANGES = {
    "N": (0, 140, 50),
    "P": (5, 145, 50),
    "K": (5, 205, 50),
    "temperature": (8.0, 44.0, 25.0),
    "humidity": (14.0, 100.0, 70.0),
    "ph": (3.5, 9.9, 6.5),
    "rainfall": (20.0, 300.0, 100.0),
}
UNITS = {
    "N": "ratio of Nitrogen in soil", "P": "ratio of Phosphorus in soil",
    "K": "ratio of Potassium in soil", "temperature": "degrees Celsius",
    "humidity": "relative humidity %", "ph": "soil pH value", "rainfall": "mm",
}
