from pathlib import Path
import argparse
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from xgboost import XGBClassifier


warnings.filterwarnings("ignore")


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

DATASET_PATH = (
    DATA_DIR /
    "backup_jobs_fyp_schema.csv"
)

MODEL_READY_PATH = (
    DATA_DIR /
    "backup_jobs_model_ready.csv"
)

MODEL_PATH = (
    ARTIFACTS_DIR /
    "best_model.joblib"
)

METRICS_PATH = (
    ARTIFACTS_DIR /
    "metrics.json"
)

METADATA_PATH = (
    ARTIFACTS_DIR /
    "model_metadata.json"
)

IMPORTANCE_PATH = (
    ARTIFACTS_DIR /
    "feature_importance.csv"
)

MODEL_METRICS_CSV = (
    ARTIFACTS_DIR /
    "model_metrics.csv"
)


ARTIFACTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

DATA_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# SETTINGS
# ============================================================

RANDOM_STATE = 42

TEST_SIZE = 0.20

MISSING_THRESHOLD = 0.95


# ============================================================
# EXPECTED CANDIDATE FEATURES
# ============================================================

CATEGORICAL_CANDIDATES = [
    "Backup_Type",
    "Workload_Type",
    "Day_Of_Week",
]


NUMERIC_CANDIDATES = [
    "Backup_Size_GB",
    "Throughput_MBps",
    "CPU_Usage_Pct",
    "Memory_Usage_Pct",
    "Storage_Utilization_Pct",
    "Compression_Ratio",
    "Deduplication_Ratio",
    "Concurrent_Jobs",
    "Retry_Count",
    "Backup_Hour",
    "Weekend",
]


# ============================================================
# DATA PREPARATION
# ============================================================

def load_and_clean_data():

    print("\n" + "=" * 70)
    print("LOADING DATASET")
    print("=" * 70)

    if not DATASET_PATH.exists():

        raise FileNotFoundError(
            f"Dataset not found:\n{DATASET_PATH}"
        )


    df = pd.read_csv(
        DATASET_PATH
    )


    print(
        f"Original records : {len(df):,}"
    )

    print(
        f"Original columns : {len(df.columns)}"
    )


    # --------------------------------------------------------
    # Remove duplicates
    # --------------------------------------------------------

    before_duplicates = len(df)

    df = (
        df
        .drop_duplicates()
        .copy()
    )

    duplicates_removed = (
        before_duplicates
        -
        len(df)
    )

    print(
        f"Duplicates removed: "
        f"{duplicates_removed:,}"
    )


    # --------------------------------------------------------
    # Parse Timestamp
    # --------------------------------------------------------

    if "Timestamp" in df.columns:

        df["Timestamp"] = pd.to_datetime(
            df["Timestamp"],
            errors="coerce",
        )

        df["Backup_Hour"] = (
            df["Timestamp"]
            .dt
            .hour
        )

        df["Day_Of_Week"] = (
            df["Timestamp"]
            .dt
            .day_name()
        )

        df["Weekend"] = (
            df["Timestamp"]
            .dt
            .dayofweek
            .isin(
                [5, 6]
            )
            .astype(int)
        )


    # --------------------------------------------------------
    # Target cleanup
    # --------------------------------------------------------

    if "Status" not in df.columns:

        raise ValueError(
            "Dataset does not contain a Status column."
        )


    df["Status"] = (
        df["Status"]
        .astype(str)
        .str
        .strip()
    )


    print("\nStatus distribution before filtering:")

    print(
        df["Status"]
        .value_counts(
            dropna=False
        )
    )


    # --------------------------------------------------------
    # Binary classification only
    # --------------------------------------------------------

    df = df[
        df["Status"]
        .isin(
            [
                "Success",
                "Failed",
            ]
        )
    ].copy()


    print(
        "\nUsing only Success and Failed outcomes."
    )

    print(
        f"Usable records: {len(df):,}"
    )


    print("\nBinary target distribution:")

    print(
        df["Status"]
        .value_counts()
    )


    # --------------------------------------------------------
    # Target encoding
    #
    # Success = 0
    # Failed  = 1
    # --------------------------------------------------------

    df["Target"] = (
        df["Status"]
        .map(
            {
                "Success": 0,
                "Failed": 1,
            }
        )
        .astype(int)
    )


    # --------------------------------------------------------
    # Candidate columns
    # --------------------------------------------------------

    candidate_features = (
        CATEGORICAL_CANDIDATES
        +
        NUMERIC_CANDIDATES
    )


    available_features = [
        col
        for col in candidate_features
        if col in df.columns
    ]


    # --------------------------------------------------------
    # Drop columns with >=95% missing values
    # --------------------------------------------------------

    missing_rates = (
        df[
            available_features
        ]
        .isna()
        .mean()
    )


    high_missing_columns = (
        missing_rates[
            missing_rates
            >= MISSING_THRESHOLD
        ]
        .index
        .tolist()
    )


    final_features = [
        col
        for col in available_features
        if col not in high_missing_columns
    ]


    # --------------------------------------------------------
    # Detect categorical and numeric
    # --------------------------------------------------------

    categorical_features = [
        col
        for col in CATEGORICAL_CANDIDATES
        if col in final_features
    ]


    numeric_features = [
        col
        for col in NUMERIC_CANDIDATES
        if col in final_features
    ]


    print("\nDropped because >=95% missing:")

    if high_missing_columns:

        for col in high_missing_columns:

            missing_pct = (
                missing_rates[col]
                *
                100
            )

            print(
                f"  - {col}: "
                f"{missing_pct:.1f}% missing"
            )

    else:

        print(
            "  None"
        )


    print("\nFinal categorical features:")

    for col in categorical_features:

        print(
            f"  - {col}"
        )


    print("\nFinal numeric features:")

    for col in numeric_features:

        print(
            f"  - {col}"
        )


    if not final_features:

        raise ValueError(
            "No usable ML features remain "
            "after preprocessing."
        )


    # --------------------------------------------------------
    # Save model-ready dataset
    # --------------------------------------------------------

    model_ready_columns = (
        final_features
        +
        [
            "Status",
            "Target",
        ]
    )


    model_ready_df = (
        df[
            model_ready_columns
        ]
        .copy()
    )


    model_ready_df.to_csv(
        MODEL_READY_PATH,
        index=False,
    )


    print(
        "\nModel-ready dataset saved:"
    )

    print(
        MODEL_READY_PATH
    )


    return (
        df,
        final_features,
        categorical_features,
        numeric_features,
        high_missing_columns,
        missing_rates,
    )


# ============================================================
# PREPROCESSOR
# ============================================================

def build_preprocessor(
    categorical_features,
    numeric_features,
):


    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                ),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )


    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )


    transformers = []


    if numeric_features:

        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                numeric_features,
            )
        )


    if categorical_features:

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_features,
            )
        )


    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


# ============================================================
# MODEL DEFINITIONS
# ============================================================

def build_models(
    categorical_features,
    numeric_features,
    failure_ratio,
):

    def make_pipeline(
        classifier
    ):

        return Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor(
                        categorical_features,
                        numeric_features,
                    ),
                ),
                (
                    "model",
                    classifier,
                ),
            ]
        )


    decision_tree = (
        DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=
                RANDOM_STATE,
        )
    )


    random_forest = (
        RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=
                RANDOM_STATE,
            n_jobs=-1,
        )
    )


    gradient_boosting = (
        GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=
                RANDOM_STATE,
        )
    )


    xgboost = (
        XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,

            subsample=0.85,

            colsample_bytree=0.85,

            objective=
                "binary:logistic",

            eval_metric=
                "logloss",

            scale_pos_weight=
                failure_ratio,

            random_state=
                RANDOM_STATE,

            n_jobs=-1,
        )
    )


    voting = (
        VotingClassifier(
            estimators=[
                (
                    "dt",
                    decision_tree
                ),
                (
                    "rf",
                    random_forest
                ),
                (
                    "gb",
                    gradient_boosting
                ),
                (
                    "xgb",
                    xgboost
                ),
            ],
            voting="soft",
        )
    )


    return {
        "Decision Tree":
            make_pipeline(
                decision_tree
            ),

        "Random Forest":
            make_pipeline(
                random_forest
            ),

        "Gradient Boosting":
            make_pipeline(
                gradient_boosting
            ),

        "XGBoost":
            make_pipeline(
                xgboost
            ),

        "Voting Classifier":
            make_pipeline(
                voting
            ),
    }


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(
    name,
    model,
    X_train,
    X_test,
    y_train,
    y_test,
    sample_weights,
    with_cv=False,
):


    print("\n" + "-" * 70)

    print(
        f"Training: {name}"
    )

    print("-" * 70)


    start_time = time.perf_counter()


    # --------------------------------------------------------
    # Gradient Boosting benefits from balanced sample weights
    # Voting receives them too because its estimators support them.
    # --------------------------------------------------------

    try:

        model.fit(
            X_train,
            y_train,
            model__sample_weight=
                sample_weights,
        )

    except Exception:

        model.fit(
            X_train,
            y_train,
        )


    training_time = (
        time.perf_counter()
        -
        start_time
    )


    predictions = (
        model.predict(
            X_test
        )
    )


    if hasattr(
        model,
        "predict_proba"
    ):

        probabilities = (
            model.predict_proba(
                X_test
            )[:, 1]
        )

    else:

        probabilities = (
            predictions
            .astype(float)
        )


    accuracy = accuracy_score(
        y_test,
        predictions,
    )


    precision = precision_score(
        y_test,
        predictions,
        zero_division=0,
    )


    recall = recall_score(
        y_test,
        predictions,
        zero_division=0,
    )


    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0,
    )


    try:

        roc_auc = roc_auc_score(
            y_test,
            probabilities,
        )

    except Exception:

        roc_auc = float("nan")


    cm = confusion_matrix(
        y_test,
        predictions,
    )


    cv_f1_mean = None

    cv_f1_std = None


    # --------------------------------------------------------
    # Optional cross validation
    # --------------------------------------------------------

    if with_cv:

        print(
            "Running 5-fold cross-validation..."
        )


        cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=
                RANDOM_STATE,
        )


        try:

            cv_scores = (
                cross_val_score(
                    model,
                    X_train,
                    y_train,
                    cv=cv,
                    scoring="f1",
                    n_jobs=-1,
                )
            )


            cv_f1_mean = float(
                cv_scores.mean()
            )


            cv_f1_std = float(
                cv_scores.std()
            )

        except Exception as exc:

            print(
                "Cross-validation warning:"
            )

            print(
                exc
            )


    print(
        f"Accuracy  : {accuracy:.4f}"
    )

    print(
        f"Precision : {precision:.4f}"
    )

    print(
        f"Recall    : {recall:.4f}"
    )

    print(
        f"F1 Score  : {f1:.4f}"
    )

    print(
        f"ROC-AUC   : {roc_auc:.4f}"
    )

    print(
        f"Train Time: {training_time:.2f}s"
    )


    if cv_f1_mean is not None:

        print(
            f"CV F1     : "
            f"{cv_f1_mean:.4f} "
            f"(+/- {cv_f1_std:.4f})"
        )


    print(
        "Confusion Matrix:"
    )

    print(
        cm
    )


    return {
        "model":
            model,

        "metrics": {
            "accuracy":
                float(accuracy),

            "precision":
                float(precision),

            "recall":
                float(recall),

            "f1":
                float(f1),

            "roc_auc":
                float(roc_auc),

            "training_time_sec":
                float(training_time),

            "confusion_matrix":
                cm.tolist(),

            "cv_f1_mean":
                cv_f1_mean,

            "cv_f1_std":
                cv_f1_std,
        },
    }


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def calculate_feature_importance(
    model,
    X_test,
    y_test,
):


    print(
        "\nCalculating permutation feature importance..."
    )


    try:

        result = permutation_importance(
            model,
            X_test,
            y_test,
            scoring="f1",
            n_repeats=10,
            random_state=
                RANDOM_STATE,
            n_jobs=-1,
        )


        importance_df = (
            pd.DataFrame(
                {
                    "Feature":
                        X_test.columns,

                    "Importance":
                        result
                        .importances_mean,

                    "Importance_STD":
                        result
                        .importances_std,
                }
            )
            .sort_values(
                "Importance",
                ascending=False,
            )
            .reset_index(
                drop=True
            )
        )


        importance_df.to_csv(
            IMPORTANCE_PATH,
            index=False,
        )


        return importance_df


    except Exception as exc:

        print(
            "Unable to calculate "
            "feature importance:"
        )

        print(
            exc
        )

        return pd.DataFrame()


# ============================================================
# MAIN
# ============================================================

def main(
    with_cv=False
):


    (
        df,
        final_features,
        categorical_features,
        numeric_features,
        high_missing_columns,
        missing_rates,
    ) = load_and_clean_data()


    # --------------------------------------------------------
    # X and y
    # --------------------------------------------------------

    X = (
        df[
            final_features
        ]
        .copy()
    )


    y = (
        df[
            "Target"
        ]
        .copy()
    )


    # --------------------------------------------------------
    # Train / test split
    # --------------------------------------------------------

    (
        X_train,
        X_test,
        y_train,
        y_test,
    ) = train_test_split(
        X,
        y,

        test_size=
            TEST_SIZE,

        stratify=
            y,

        random_state=
            RANDOM_STATE,
    )


    print("\n" + "=" * 70)

    print(
        "TRAIN / TEST SPLIT"
    )

    print("=" * 70)


    print(
        f"Training records: "
        f"{len(X_train):,}"
    )

    print(
        f"Testing records : "
        f"{len(X_test):,}"
    )


    print(
        "\nTraining target distribution:"
    )

    print(
        y_train
        .value_counts()
    )


    print(
        "\nTesting target distribution:"
    )

    print(
        y_test
        .value_counts()
    )


    # --------------------------------------------------------
    # Class imbalance
    # --------------------------------------------------------

    success_count = int(
        (
            y_train
            == 0
        )
        .sum()
    )


    failed_count = int(
        (
            y_train
            == 1
        )
        .sum()
    )


    failure_ratio = (
        success_count
        /
        failed_count
        if failed_count
        else 1.0
    )


    print(
        f"\nXGBoost scale_pos_weight: "
        f"{failure_ratio:.2f}"
    )


    sample_weights = (
        compute_sample_weight(
            class_weight=
                "balanced",

            y=
                y_train,
        )
    )


    # --------------------------------------------------------
    # Models
    # --------------------------------------------------------

    models = build_models(
        categorical_features,
        numeric_features,
        failure_ratio,
    )


    results = {}


    for name, model in models.items():

        result = evaluate_model(
            name,
            model,
            X_train,
            X_test,
            y_train,
            y_test,
            sample_weights,
            with_cv=
                with_cv,
        )


        results[name] = (
            result
        )


    # --------------------------------------------------------
    # Select best model
    #
    # Primary metric: F1
    # Secondary: Recall
    # Third: ROC-AUC
    #
    # Failure detection is more important than raw accuracy.
    # --------------------------------------------------------

    best_model_name = max(
        results.keys(),

        key=lambda name: (
            results[name]
            ["metrics"]
            ["f1"],

            results[name]
            ["metrics"]
            ["recall"],

            results[name]
            ["metrics"]
            ["roc_auc"],
        ),
    )


    best_model = (
        results[
            best_model_name
        ]
        ["model"]
    )


    print("\n" + "=" * 70)

    print(
        "BEST MODEL"
    )

    print("=" * 70)


    print(
        best_model_name
    )


    print(
        "\nSelection is based primarily "
        "on F1 score, then Recall and ROC-AUC."
    )


    # --------------------------------------------------------
    # Save best model
    # --------------------------------------------------------

    joblib.dump(
        best_model,
        MODEL_PATH,
    )


    print(
        "\nSaved best model:"
    )

    print(
        MODEL_PATH
    )


    # --------------------------------------------------------
    # Metrics JSON
    # --------------------------------------------------------

    metrics_json = {
        name:
            result[
                "metrics"
            ]

        for name, result
        in results.items()
    }


    METRICS_PATH.write_text(
        json.dumps(
            metrics_json,
            indent=4,
        ),
        encoding="utf-8",
    )


    # --------------------------------------------------------
    # Metrics CSV
    # --------------------------------------------------------

    rows = []


    for name, result in results.items():

        metrics = (
            result[
                "metrics"
            ]
        )


        rows.append(
            {
                "Model":
                    name,

                "Accuracy":
                    metrics[
                        "accuracy"
                    ],

                "Precision":
                    metrics[
                        "precision"
                    ],

                "Recall":
                    metrics[
                        "recall"
                    ],

                "F1":
                    metrics[
                        "f1"
                    ],

                "ROC_AUC":
                    metrics[
                        "roc_auc"
                    ],

                "CV_F1_Mean":
                    metrics[
                        "cv_f1_mean"
                    ],

                "CV_F1_STD":
                    metrics[
                        "cv_f1_std"
                    ],

                "Training_Time_Sec":
                    metrics[
                        "training_time_sec"
                    ],
            }
        )


    metrics_df = (
        pd.DataFrame(
            rows
        )
    )


    metrics_df.to_csv(
        MODEL_METRICS_CSV,
        index=False,
    )


    # --------------------------------------------------------
    # Feature importance
    # --------------------------------------------------------

    importance_df = (
        calculate_feature_importance(
            best_model,
            X_test,
            y_test,
        )
    )


    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    metadata = {
        "project":
            "Prediction of Enterprise Backup Job Outcomes from Operational Data Using Ensemble Learning Techniques",

        "dataset":
            DATASET_PATH.name,

        "original_rows":
            int(
                len(
                    pd.read_csv(
                        DATASET_PATH
                    )
                )
            ),

        "training_rows":
            int(
                len(df)
            ),

        "success_records":
            int(
                (
                    df[
                        "Status"
                    ]
                    == "Success"
                )
                .sum()
            ),

        "failed_records":
            int(
                (
                    df[
                        "Status"
                    ]
                    == "Failed"
                )
                .sum()
            ),

        "excluded_statuses": [
            "Completed With Exceptions"
        ],

        "target_mapping": {
            "Success": 0,
            "Failed": 1,
        },

        "best_model":
            best_model_name,

        "selection_metric":
            "F1 Score",

        "selection_priority": [
            "F1 Score",
            "Recall",
            "ROC-AUC",
        ],

        "features":
            final_features,

        "categorical_features":
            categorical_features,

        "numeric_features":
            numeric_features,

        "high_missing_columns_removed":
            high_missing_columns,

        "intentionally_excluded_columns": [
            "Backup_Job_ID",
            "Timestamp",
            "Backup_Duration_Min",
            "Status",
            "Failure_Reason",
        ],

        "test_size":
            TEST_SIZE,

        "random_state":
            RANDOM_STATE,

        "cross_validation":
            bool(
                with_cv
            ),
    }


    METADATA_PATH.write_text(
        json.dumps(
            metadata,
            indent=4,
        ),
        encoding="utf-8",
    )


    # --------------------------------------------------------
    # Final result
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print(
        "TRAINING COMPLETE"
    )

    print("=" * 70)


    print(
        f"\nBest model: "
        f"{best_model_name}"
    )


    print(
        "\nGenerated artifacts:"
    )


    for path in [
        MODEL_PATH,
        METRICS_PATH,
        METADATA_PATH,
        MODEL_METRICS_CSV,
        IMPORTANCE_PATH,
        MODEL_READY_PATH,
    ]:

        print(
            f"  - {path}"
        )


    print(
        "\nModel features:"
    )


    for feature in final_features:

        print(
            f"  - {feature}"
        )


    if not importance_df.empty:

        print(
            "\nTop predictive features:"
        )

        print(
            importance_df
            .head(10)
            .to_string(
                index=False
            )
        )


# ============================================================
# COMMAND LINE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=
            "Train enterprise backup job outcome models."
    )


    parser.add_argument(
        "--with-cv",

        action=
            "store_true",

        help=
            "Run 5-fold cross-validation.",
    )


    args = parser.parse_args()


    main(
        with_cv=
            args.with_cv
    )