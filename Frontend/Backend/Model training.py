from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
)

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier


# ==========================================================
# 1. FIND PROJECT FOLDER
# ==========================================================

def project_root():
    for folder in Path(__file__).resolve().parents:
        if (folder / "Backend" / "Datasets").is_dir():
            return folder

    raise FileNotFoundError(
        "Save this script inside your project, "
        "for example in the Frontend folder."
    )


# ==========================================================
# 2. LOAD DATASET
# ==========================================================

def main():

    root = project_root()

    dataset_path = (
        root / "Backend" / "Datasets" / "Finance_IT.csv"
    )

    output_folder = (
        root / "Backend" / "Models" / "model_comparison"
    )

    output_folder.mkdir(parents=True, exist_ok=True)

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    print("Loading dataset...", flush=True)

    data = pd.read_csv(dataset_path)

    data.columns = (
        data.columns.str.strip().str.lower()
    )

    if "sla_breached" not in data.columns:
        raise ValueError(
            "Dataset must contain the sla_breached column."
        )

    if "ticket_id" in data.columns:
        data = data.drop_duplicates(subset="ticket_id")
    else:
        data = data.drop_duplicates()

    # Convert target labels into 0 and 1

    labels = data["sla_breached"].astype(str).str.strip().str.lower().map({
        "0": 0,
        "0.0": 0,
        "no": 0,
        "false": 0,
        "not breached": 0,
        "1": 1,
        "1.0": 1,
        "yes": 1,
        "true": 1,
        "breached": 1,
    })

    data = data.loc[labels.notna()].copy()

    y = labels.loc[labels.notna()].astype(int)

    if y.nunique() != 2 or y.value_counts().min() < 10:
        raise ValueError(
            "Need at least 10 labeled tickets in each SLA class."
        )

    print(f"Total tickets: {len(data)}")
    print("SLA class counts:")
    print(y.value_counts())


    # ======================================================
    # 3. PREPARE FEATURES
    # ======================================================

    excluded_columns = {
        "sla_breached",
        "sla_breach",
        "actual_sla_breach",
        "ticket_id",
        "incident_id",
        "id",
        "created_date",
        "resolution_date",
        "closed_date",
        "resolved_at",
        "actual_resolution_hrs",
        "actual_resolution_time",
        "resolution_time_hrs",
        "resolution_time_hours",
        "sla_breach_margin_hrs",
        "root_cause_category",
        "customer_satisfaction_score",
    }

    X = data.drop(
        columns=list(excluded_columns),
        errors="ignore"
    )

    X = X.replace([np.inf, -np.inf], np.nan)


    # ======================================================
    # 4. SPLIT DATA
    # ======================================================

    # 60% Training
    # 20% Validation
    # 20% Testing

    X_train, X_remaining, y_train, y_remaining = train_test_split(
        X,
        y,
        test_size=0.40,
        stratify=y,
        random_state=42
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_remaining,
        y_remaining,
        test_size=0.50,
        stratify=y_remaining,
        random_state=42
    )

    print("\nTraining rows:", len(X_train))
    print("Validation rows:", len(X_val))
    print("Testing rows:", len(X_test))


    # ======================================================
    # 5. DATA PREPROCESSING
    # ======================================================

    categorical = X_train.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    # Remove columns with too many unique text values

    dropped = [
        column for column in categorical
        if X_train[column].nunique() > 50
    ]

    dropped += [
        column for column in X_train.columns
        if X_train[column].isna().all()
    ]

    X_train = X_train.drop(columns=dropped)
    X_val = X_val.drop(columns=dropped)
    X_test = X_test.drop(columns=dropped)

    numeric = X_train.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical = [
        column for column in X_train.columns
        if column not in numeric
    ]

    transforms = []

    if numeric:
        transforms.append((
            "numeric",
            Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]),
            numeric
        ))

    if categorical:
        transforms.append((
            "categorical",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )),
            ]),
            categorical
        ))

    if not transforms:
        raise ValueError("No usable features remain.")


    # ======================================================
    # 6. DEFINE ALL FIVE ALGORITHMS
    # ======================================================

    algorithms = {

        # Algorithm 1 - Logistic Regression

        "Logistic_Regression": LogisticRegression(
            max_iter=1000,
            random_state=42
        ),

        # Algorithm 2 - Random Forest

        "Random_Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=14,
            min_samples_leaf=10,
            random_state=42,
            n_jobs=4
        ),

        # Algorithm 3 - LightGBM

        "LightGBM": LGBMClassifier(
            n_estimators=150,
            learning_rate=0.05,
            random_state=42,
            verbosity=-1,
            n_jobs=4
        ),

        # Algorithm 4 - XGBoost

        "XGBoost": XGBClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.05,
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            n_jobs=4
        ),

        # Algorithm 5 - CatBoost

        "CatBoost": CatBoostClassifier(
            iterations=150,
            depth=6,
            learning_rate=0.05,
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
            thread_count=4
        ),
    }


    # ======================================================
    # 7. TRAIN ALL MODELS
    # ======================================================

    weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train
    )

    results = []

    for name, algorithm in algorithms.items():

        print(f"\nTraining {name}...", flush=True)

        pipeline = Pipeline([
            ("prepare", ColumnTransformer(transforms)),
            ("model", algorithm)
        ])

        pipeline.fit(
            X_train,
            y_train,
            model__sample_weight=weights
        )

        # Validation predictions

        predictions = pipeline.predict(X_val)

        probabilities = pipeline.predict_proba(
            X_val
        )[:, 1]

        # Calculate evaluation metrics

        results.append({

            "Model": name,

            "Accuracy": accuracy_score(
                y_val, predictions
            ),

            "Precision": precision_score(
                y_val, predictions,
                zero_division=0
            ),

            "Recall": recall_score(
                y_val, predictions,
                zero_division=0
            ),

            "F1_Score": f1_score(
                y_val, predictions,
                zero_division=0
            ),

            "ROC_AUC": roc_auc_score(
                y_val, probabilities
            ),

            "PR_AUC_AP": average_precision_score(
                y_val, probabilities
            ),
        })

        # Save trained model and preprocessing

        model_path = output_folder / f"{name}.pkl"

        joblib.dump(pipeline, model_path)

        print(f"Saved {name}.pkl", flush=True)


    # ======================================================
    # 8. COMPARE ALL FIVE MODELS
    # ======================================================

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        by="ROC_AUC",
        ascending=False
    ).reset_index(drop=True)

    comparison.to_csv(
        output_folder / "validation_comparison.csv",
        index=False
    )

    print("\n========== MODEL COMPARISON ==========\n")

    print(
        comparison.round(4).to_string(index=False)
    )

    print("\nChoose your preferred model.")

    print(
        "Press Enter to select the model "
        "with the highest validation ROC-AUC."
    )

    chosen = input("Model name: ").strip()

    if not chosen:
        chosen = comparison.iloc[0]["Model"]

    if chosen not in algorithms:
        raise ValueError(
            "Enter a model name exactly as shown in the table. "
            "All trained models have been saved."
        )


    # ======================================================
    # 9. LOAD SELECTED MODEL
    # ======================================================

    selected_model = joblib.load(
        output_folder / f"{chosen}.pkl"
    )

    print(f"\nSelected model: {chosen}")


    # ======================================================
    # 10. FINAL TEST EVALUATION
    # ======================================================

    test_predictions = selected_model.predict(X_test)

    test_probabilities = selected_model.predict_proba(
        X_test
    )[:, 1]

    print("\n========== FINAL TEST RESULTS ==========\n")

    print(
        classification_report(
            y_test,
            test_predictions,
            labels=[0, 1],
            target_names=[
                "Met SLA",
                "SLA Breached"
            ],
            zero_division=0
        )
    )

    print("Confusion Matrix")

    print(
        confusion_matrix(
            y_test,
            test_predictions,
            labels=[0, 1]
        )
    )

    test_auc = roc_auc_score(
        y_test,
        test_probabilities
    )

    print(f"\nTest ROC-AUC: {test_auc:.4f}")


    # ======================================================
    # 11. SAVE SELECTED MODEL
    # ======================================================

    joblib.dump(
        selected_model,
        output_folder / "selected_sla_model.pkl"
    )

    metadata = {
        "model": chosen,
        "input_columns": X_train.columns.tolist(),
        "test_roc_auc": float(test_auc),
    }

    with open(
        output_folder / "selected_model.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\n========== TRAINING COMPLETE ==========")

    print(f"Selected model: {chosen}")

    print(
        f"Saved model: "
        f"{output_folder / 'selected_sla_model.pkl'}"
    )

    print(f"Results folder: {output_folder}")


# ==========================================================
# 12. RUN PROGRAM
# ==========================================================

if __name__ == "__main__":
    main()
