import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def find_csv():
    """Find the dataset CSV anywhere inside data/ (prefers a name containing 'crop')."""
    files = sorted(config.DATA_DIR.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV found in {config.DATA_DIR}. See data/README.md to download "
            "Crop_recommendation.csv.")
    for f in files:
        if "crop" in f.name.lower():
            return f
    return files[0]


def load_data():
    path = find_csv()
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in config.FEATURES + [config.TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}. Found: {list(df.columns)}")
    df = df[config.FEATURES + [config.TARGET]].dropna().drop_duplicates()
    df[config.TARGET] = df[config.TARGET].astype(str).str.strip().str.lower()
    return df


def get_split(df=None):
    """Stratified train/test split (same split everywhere thanks to the fixed seed)."""
    if df is None:
        df = load_data()
    X, y = df[config.FEATURES], df[config.TARGET]
    return train_test_split(X, y, test_size=config.TEST_SIZE,
                            stratify=y, random_state=config.SEED)
