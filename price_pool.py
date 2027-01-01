from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(r"C:\Users\sugha\OneDrive\Desktop\New folder\Used-car-comps\car data.csv")
OUTPUT_DIR = Path(r"C:\Users\sugha\OneDrive\Desktop\New folder\Used-car-comps\outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def find_target_column(df: pd.DataFrame) -> str:
    candidates = ["Selling_Price", "selling_price", "Price", "price", "target"]
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(f"Could not find target column. Available columns: {list(df.columns)}")


def engineer_features(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    data = df.copy()

    # Drop obvious record identifiers if present
    for id_col in ["Car_Name", "car_name", "name", "ID", "id"]:
        if id_col in data.columns and id_col != target_col:
            # Extract brand goodwill proxy before dropping raw car name
            if "brand" not in data.columns:
                data["brand"] = data[id_col].astype(str).str.strip().str.split().str[0].str.lower()
            data = data.drop(columns=[id_col])

    # Vehicle age & usage intensity features
    year_col = next((c for c in ["Year", "year"] if c in data.columns), None)
    kms_col = next((c for c in ["Kms_Driven", "kms_driven", "Mileage", "mileage"] if c in data.columns), None)

    if year_col:
        current_year = 2026
        data["car_age"] = np.clip(current_year - pd.to_numeric(data[year_col], errors="coerce"), 0, None)

    if kms_col:
        data[kms_col] = pd.to_numeric(data[kms_col], errors="coerce")
        if "car_age" in data.columns:
            data["kms_per_year"] = data[kms_col] / (data["car_age"] + 1)

    # Optional showroom/original price anchor (common in Cardekho-style car data.csv)
    present_col = next((c for c in ["Present_Price", "present_price"] if c in data.columns), None)
    if present_col:
        data[present_col] = pd.to_numeric(data[present_col], errors="coerce")
        data["price_ratio_to_new"] = data[target_col] / data[present_col].replace(0, np.nan)
        # Note: use only features available at prediction time; drop leakage column below
        data = data.drop(columns=["price_ratio_to_new"])

    return data


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def main() -> None:
    df = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    target_col = find_target_column(df)

    df = engineer_features(df, target_col)
    df = df.dropna(subset=[target_col])

    X = df.drop(columns=[target_col])
    y = pd.to_numeric(df[target_col], errors="coerce")
    valid_mask = y.notna()
    X, y = X.loc[valid_mask], y.loc[valid_mask]

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                categorical_cols,
            ),
        ]
    )

    models = {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
    }

    best_name = None
    best_model = None
    best_preds = None
    best_rmse = float("inf")
    results = {}

    print(f"Dataset shape after dedup: {df.shape} | Target: {target_col}\n")
    for name, estimator in models.items():
        pipe = Pipeline([
            ("prep", preprocessor),
            ("model", TransformedTargetRegressor(regressor=estimator, func=np.log1p, inverse_func=np.expm1)),
        ])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        metrics = evaluate_predictions(y_test.to_numpy(), preds)
        results[name] = metrics
        print(
            f"{name:16s} -> MAE: {metrics['MAE']:.3f} | "
            f"RMSE: {metrics['RMSE']:.3f} | R²: {metrics['R2']:.4f}"
        )
        if metrics["RMSE"] < best_rmse:
            best_rmse = metrics["RMSE"]
            best_name = name
            best_model = pipe
            best_preds = preds

    # Model comparison: errors (lower is better)
    pd.DataFrame(results).T[["MAE", "RMSE"]].T.plot(kind="bar", figsize=(7, 5), rot=0)
    plt.ylabel(f"Error ({target_col} units)")
    plt.title("Prediction Error by Model (lower is better)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "model_comparison.png", dpi=150)
    plt.close()

    # Plot 1: Actual vs. Predicted
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, best_preds, alpha=0.75)
    min_val = min(y_test.min(), best_preds.min())
    max_val = max(y_test.max(), best_preds.max())
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--")
    plt.xlabel(f"Actual {target_col}")
    plt.ylabel(f"Predicted {target_col}")
    plt.title(f"Actual vs. Predicted ({best_name})")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close()

    # Plot 2: Feature Importances (for Random Forest)
    rf_pipe = Pipeline([("prep", preprocessor), ("model", models["Random Forest"])])
    rf_pipe.fit(X_train, y_train)
    feature_names = rf_pipe.named_steps["prep"].get_feature_names_out()
    importances = rf_pipe.named_steps["model"].feature_importances_
    top_idx = np.argsort(importances)[-15:]

    plt.figure(figsize=(8, 5))
    plt.barh(np.array(feature_names)[top_idx], importances[top_idx])
    plt.xlabel("Importance")
    plt.title("Top 15 Features Driving Used Car Price")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importances.png", dpi=150)
    plt.close()

    print(f"\nBest model: {best_name}. Plots saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()