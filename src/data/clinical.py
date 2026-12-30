"""Clinical data loaders. Put raw CSVs in data/raw/ (see docs/datasets.md)."""
from pathlib import Path
import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"


def load_heart(path=RAW / "heart.csv"):
    """UCI/Kaggle heart disease CSV. Target column: 'target' (1 = disease)."""
    df = pd.read_csv(path)
    df = df.drop_duplicates().dropna()
    return df


def load_diabetes(path=RAW / "diabetes.csv"):
    """Pima Indians diabetes CSV. Target column: 'Outcome'.
    In Pima, 0 in Glucose/BloodPressure/SkinThickness/Insulin/BMI = missing."""
    df = pd.read_csv(path)
    for c in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        df[c] = df[c].replace(0, pd.NA)
        df[c] = pd.to_numeric(df[c]).fillna(pd.to_numeric(df[c]).median())
    return df
