"""Customer churn prediction, cross-validation, leakage check, and fairness report."""

import json
from pathlib import Path
import sys

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from prep import clean_customers, load_raw

NUMERIC = [
    "tenure_months", "monthly_fee", "avg_speed_mbps",
    "outages_last_3m", "support_calls_last_3m",
    "late_payments_last_6m",
]

CATEGORICAL = ["plan", "payment_mode"]

FEATURES = NUMERIC + CATEGORICAL

TARGET = "churned"


def split_data(df, features=FEATURES):
    """Split features and target into stratified 75/25 train and test sets."""
    X = df[features]
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)


# AI-assisted (Antigravity), checked by me
def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    """Build a leak-free preprocessing and classification Pipeline."""
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")
    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, numeric),
        ("cat", categorical_transformer, categorical),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


# AI-assisted (Antigravity), checked by me
def evaluate(pipe, X_test, y_test):
    """Evaluate a fitted pipeline on test data and return rounded metrics."""
    y_pred = pipe.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 3),
        "precision": round(float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)), 3),
        "recall": round(float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)), 3),
        "f1": round(float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)), 3),
        "confusion": cm,
    }


# AI-assisted (Antigravity), checked by me
def group_report(y_true, y_pred, groups):
    """Return per-group counts, actual/predicted churn percentages, and recall."""
    frame = pd.DataFrame({
        "y_true": pd.Series(y_true).to_numpy(),
        "y_pred": pd.Series(y_pred).to_numpy(),
        "group": pd.Series(groups).to_numpy(),
    })
    rows = {}
    for group_name in sorted(frame["group"].unique()):
        subset = frame[frame["group"] == group_name]
        actual_positives = int((subset["y_true"] == 1).sum())
        if actual_positives > 0:
            rec = recall_score(subset["y_true"], subset["y_pred"], pos_label=1, zero_division=0)
        else:
            rec = 0.0
        rows[group_name] = {
            "customers": int(len(subset)),
            "actual_churn_pct": round(float((subset["y_true"] == 1).mean() * 100), 1),
            "predicted_churn_pct": round(float((subset["y_pred"] == 1).mean() * 100), 1),
            "recall": round(float(rec), 3),
        }
    report = pd.DataFrame.from_dict(rows, orient="index")
    report.index.name = "group"
    return report


def _load_clean_customers():
    """Load cleaned customers CSV if present, otherwise clean from raw data."""
    clean_path = Path("out/customers_clean.csv")
    if clean_path.exists():
        return pd.read_csv(clean_path)
    return clean_customers(load_raw("data/customers.csv"))


# AI-assisted (Antigravity), checked by me
def main():
    """Train churn models, run 5-fold CV and fairness check, and save metrics."""
    df = _load_clean_customers()
    X_train, X_test, y_train, y_test = split_data(df, features=FEATURES)

    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }

    results = {}
    fitted_pipes = {}
    for name, estimator in models.items():
        pipe = build_pipeline(estimator)
        pipe.fit(X_train, y_train)
        fitted_pipes[name] = pipe
        results[name] = evaluate(pipe, X_test, y_test)

    # 5-fold stratified cross-validation on training data only.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_pipe = build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"))
    cv_scores = cross_val_score(cv_pipe, X_train, y_train, cv=cv, scoring="f1")
    cv_mean = round(float(cv_scores.mean()), 3)
    cv_std = round(float(cv_scores.std()), 3)

    # Leakage experiment (NOT valid for deployment): includes final_bill_raised.
    leak_categorical = CATEGORICAL + ["final_bill_raised"]
    leak_features = NUMERIC + leak_categorical
    X_train_leak, X_test_leak, y_train_leak, y_test_leak = split_data(df, features=leak_features)
    leak_pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        numeric=NUMERIC,
        categorical=leak_categorical,
    )
    leak_pipe.fit(X_train_leak, y_train_leak)
    leak_metrics = evaluate(leak_pipe, X_test_leak, y_test_leak)
    leak_metrics["note"] = "LEAKAGE EXPERIMENT ONLY - NOT A VALID DEPLOYABLE MODEL"
    results["leakage"] = leak_metrics

    # Fairness check by area_type on test rows using logistic_balanced.
    balanced_preds = fitted_pipes["logistic_balanced"].predict(X_test)
    test_groups = df.loc[X_test.index, "area_type"]
    fairness_df = group_report(y_test, balanced_preds, test_groups)

    print("Model comparison (test set):")
    for name in ["baseline", "logistic", "logistic_balanced", "tree"]:
        m = results[name]
        print(
            f"  {name:18s} | acc={m['accuracy']:.3f} | prec={m['precision']:.3f} "
            f"| rec={m['recall']:.3f} | f1={m['f1']:.3f} | cm={m['confusion']}"
        )

    lm = results["leakage"]
    print(
        f"  {'leakage (INVALID)':18s} | acc={lm['accuracy']:.3f} | prec={lm['precision']:.3f} "
        f"| rec={lm['recall']:.3f} | f1={lm['f1']:.3f} | cm={lm['confusion']}"
    )
    print("\nNote: 'leakage' uses final_bill_raised and is NOT valid for deployment.")

    print(f"\n5-fold CV F1 (logistic_balanced, train only): {cv_mean:.3f} +/- {cv_std:.3f}")

    print("\nGroup fairness report (logistic_balanced, test area_type):")
    print(fairness_df.to_string())

    payload = dict(results)
    payload["cv_f1_logistic_balanced"] = {"mean": cv_mean, "std": cv_std}
    payload["fairness_logistic_balanced"] = fairness_df.to_dict(orient="index")

    out_dir = Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return 0


if __name__ == "__main__":
    sys.exit(main())
