"""Shared feature schema, training preprocessing, and production inference."""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "delivery_model.joblib"
TARGET = "Time_taken(min)"
TRAFFIC = {"Low": 0, "Medium": 1, "High": 2, "Jam": 3}
CATEGORIES = {
    "Type_of_order": ["Buffet", "Drinks", "Meal", "Snack"],
    "Type_of_vehicle": ["bicycle", "electric_scooter", "motorcycle", "scooter"],
    "Festival": ["No", "Yes"],
    "City": ["Metropolitian", "Semi-Urban", "Urban"],
    "Weatherconditions": ["Cloudy", "Fog", "Sandstorms", "Stormy", "Sunny", "Windy"],
}
NUMERIC = ["Delivery_person_Age", "Delivery_person_Ratings", "distance_km",
           "order_hour", "Vehicle_condition", "multiple_deliveries"]
BOUNDS = {
    "Delivery_person_Age": (15, 50), "Delivery_person_Ratings": (1, 5),
    "distance_km": (0, 100), "order_hour": (0, 23),
    "Vehicle_condition": (0, 3), "multiple_deliveries": (0, 3)
}
INTEGER = ["Delivery_person_Age", "order_hour", "Vehicle_condition", "multiple_deliveries"]
BASE_FEATURES = ["Delivery_person_Age", "Delivery_person_Ratings", "distance_km",
                 "order_hour", "Road_traffic_density", "Vehicle_condition",
                 "multiple_deliveries"]
FEATURES = BASE_FEATURES + list(CATEGORIES)
EXAMPLE = {
    "Delivery_person_Age": 28, "Delivery_person_Ratings": 4.7, "distance_km": 5.0,
    "order_hour": 19, "Road_traffic_density": "Medium", "Vehicle_condition": 2,
    "multiple_deliveries": 1, "Type_of_order": "Meal", "Type_of_vehicle": "motorcycle",
    "Festival": "No", "City": "Metropolitian", "Weatherconditions": "Sunny"
}


def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in kilometers, matching the original notebook."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    return 6371 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def clean_dataset(path=ROOT / "Food delivery.csv"):
    """Perform the notebook's deterministic cleaning before train/test split."""
    df = pd.read_csv(path)
    for col in df.select_dtypes(include=["object", "string"]):
        df[col] = df[col].str.strip().replace("NaN", np.nan)
    df["Weatherconditions"] = df["Weatherconditions"].str.replace(r"^conditions\s+", "", regex=True).replace("NaN", np.nan)
    for col in ["Delivery_person_Age", "Delivery_person_Ratings", "multiple_deliveries"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Delivery_person_Ratings"] = df["Delivery_person_Ratings"].clip(upper=5)
    df[TARGET] = pd.to_numeric(df[TARGET].str.extract(r"(\d+(?:\.\d+)?)", expand=False), errors="coerce")
    df["distance_km"] = haversine(df.Restaurant_latitude, df.Restaurant_longitude,
                                  df.Delivery_location_latitude, df.Delivery_location_longitude)
    df["order_hour"] = pd.to_datetime(df.Time_Orderd, format="%H:%M:%S", errors="coerce").dt.hour
    return df.loc[df.distance_km.between(0, 100, inclusive="left") & df[TARGET].notna()].reset_index(drop=True)


def fit_fill_values(train):
    values = {col: float(train[col].median()) for col in NUMERIC}
    values.update({col: str(train[col].mode().iloc[0]) for col in ["Road_traffic_density", *CATEGORIES]})
    return values


def encode(frame, fill_values=None):
    """Deterministic 21-column encoding; categories and order follow notebook."""
    frame = frame[FEATURES].copy()
    if fill_values:
        frame = frame.fillna(fill_values)
    out = frame[BASE_FEATURES].copy()
    out["Road_traffic_density"] = out["Road_traffic_density"].map(TRAFFIC)
    for column, choices in CATEGORIES.items():
        for category in choices[1:]:
            out[f"{column}_{category}"] = (frame[column] == category).astype(int)
    return out.astype(float)


def validate(frame):
    """Validate API/CSV inputs; unknown categories must not silently become baseline."""
    missing = [c for c in FEATURES if c not in frame.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    if frame.empty:
        raise ValueError("Provide at least one order.")
    data = frame[FEATURES].copy()
    for col, (low, high) in BOUNDS.items():
        data[col] = pd.to_numeric(data[col], errors="coerce")
        valid = data[col].between(low, high)
        if col == "distance_km":
            valid &= data[col] < 100
        if col in INTEGER:
            valid &= data[col] % 1 == 0
        if not valid.all():
            row = int(np.flatnonzero(~valid.to_numpy())[0]) + 1
            interval = f"{low} to <100" if col == "distance_km" else f"{low} to {high}"
            raise ValueError(f"Row {row}: {col} must be {interval}" + (" (whole number)." if col in INTEGER else "."))
    for col, options in {"Road_traffic_density": list(TRAFFIC), **CATEGORIES}.items():
        data[col] = data[col].astype("string").str.strip()
        valid = data[col].isin(options)
        if not valid.all():
            row = int(np.flatnonzero(~valid.to_numpy())[0]) + 1
            raise ValueError(f"Row {row}: invalid {col}. Allowed: {', '.join(options)}.")
    return data


def load_model(path=MODEL_PATH):
    """Only load the trusted artifact created by train_model.py."""
    bundle = joblib.load(path)
    if bundle["schema_version"] != 1 or list(bundle["feature_names"]) != list(encode(pd.DataFrame([EXAMPLE])).columns):
        raise ValueError("Model schema mismatch. Run python train_model.py.")
    return bundle


def predict(frame, bundle):
    data = validate(frame)
    encoded = encode(data).loc[:, bundle["feature_names"]]
    scaled = pd.DataFrame(bundle["scaler"].transform(encoded), columns=encoded.columns, index=encoded.index)
    return np.maximum(0, bundle["model"].predict(scaled))
