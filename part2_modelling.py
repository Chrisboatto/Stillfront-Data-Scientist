
"""
Part 2: Predictive Modelling (Python)
====================================

Build a machine learning model to predict user lifetime value (LTV)
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple

# Import standard sklearn elements for preprocessing, modeling, and evaluation
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# ==============================================================================
# Question 2.1: Load Data
# ==============================================================================

def load_user_data() -> pd.DataFrame:
    """
    Load user_acquisition_data.csv and return a cleaned DataFrame.

    Requirements:
    - Load the CSV file
    - Convert install_date to datetime
    - Return the DataFrame

    Returns:
        pd.DataFrame: User acquisition data
    """
    df = pd.read_csv("user_acquisition_data.csv")
    df["install_date"] = pd.to_datetime(df["install_date"])
    return df


# ==============================================================================
# Question 2.2: Feature Engineering
# ==============================================================================

def prepare_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare features for LTV prediction using ONLY install-time data.

    Required features (encode categoricals as you see fit):
    - channel
    - country
    - platform
    - cpi

    DO NOT use post-install features (d7_revenue, sessions_d7, etc.)

    Args:
        df: User acquisition DataFrame

    Returns:
        Tuple of (X, y) where:
        - X: Feature DataFrame
        - y: Target Series (d90_revenue)
    """
    # Define required install-time features and target feature
    feature_cols = ["channel", "country", "platform", "cpi"]
    target_col = "d90_revenue"

    # Isolate X and y explicitly copying from source to maintain pristine data states
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    # Convert categorical strings to categorical type for clean processing downstream
    categorical_cols = ["channel", "country", "platform"]
    for col in categorical_cols:
        X[col] = X[col].astype(str)

    return X, y


# ==============================================================================
# Question 2.3: Train Model
# ==============================================================================

def train_model(X_train: pd.DataFrame, y_train: pd.Series):
    """
    Train an LTV prediction model.

    Requirements:
    - Return a fitted model with a .predict() method
    - Model should be sklearn-compatible

    Args:
        X_train: Training features
        y_train: Training target

    Returns:
        Fitted model object
    """
    categorical_cols = ["channel", "country", "platform"]
    numeric_cols = ["cpi"]

    # 1. Pipeline Component: Setup clean preprocessors for both text columns and numeric columns
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
            ("num", StandardScaler(), numeric_cols)
        ]
    )

    # 2. Pipeline Component: Use Ridge regression to avoid overfitting on sparse high-cardinality flags
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", Ridge(alpha=1.0))
        ]
    )

    # Fit the complete engineering pipeline and regression model simultaneously
    model_pipeline.fit(X_train, y_train)
    return model_pipeline


# ==============================================================================
# Question 2.4: Evaluate Model
# ==============================================================================

def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
    """
    Evaluate model performance.

    Args:
        model: Fitted model with .predict() method
        X_test: Test features
        y_test: Test target

    Returns:
        Dict with keys:
        - 'rmse': Root Mean Squared Error
        - 'mae': Mean Absolute Error
        - 'r2': R-squared score
    """
    # Execute generation of predictions
    y_pred = model.predict(X_test)

    # Calculate regression metrics
    rmse_val = np.sqrt(mean_squared_error(y_test, y_pred))
    mae_val = mean_absolute_error(y_test, y_pred)
    r2_val = r2_score(y_test, y_pred)

    return {
        "rmse": float(rmse_val),
        "mae": float(mae_val),
        "r2": float(r2_val)
    }


# ==============================================================================
# Run this file directly to test your implementations
# ==============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("PART 2: PREDICTIVE MODELLING")
    print("=" * 60)

    print("\n2.1 Load User Data")
    print("-" * 40)
    try:
        df = load_user_data()
        print(f"Loaded {len(df):,} rows, {len(df.columns)} columns")
        print(f"Columns: {', '.join(df.columns[:5])}...")
    except Exception as e:
        print(f"Error: {e}")
        df = None

    if df is not None:
        print("\n2.2 Prepare Features")
        print("-" * 40)
        try:
            X, y = prepare_features(df)
            print(f"X shape: {X.shape}")
            print(f"y shape: {y.shape}")
            print(f"Features: {', '.join(X.columns[:5])}...")
        except Exception as e:
            print(f"Error: {e}")
            X, y = None, None

        if X is not None:
            print("\n2.3 Train Model")
            print("-" * 40)
            try:
                # Train/test split
                split = int(len(X) * 0.8)
                X_train, X_test = X[:split], X[split:]
                y_train, y_test = y[:split], y[split:]

                model = train_model(X_train, y_train)
                print(f"Model type: {type(model).__name__}")
                print(f"Has predict: {hasattr(model, 'predict')}")
            except Exception as e:
                print(f"Error: {e}")
                model = None

            if model is not None:
                print("\n2.4 Evaluate Model")
                print("-" * 40)
                try:
                    metrics = evaluate_model(model, X_test, y_test)
                    for name, value in metrics.items():
                        print(f"  {name}: {value}")
                except Exception as e:
                    print(f"Error: {e}")

    print("\n" + "=" * 60)
    print("RUNNING TESTS")
    print("=" * 60 + "\n")

    import sys
    import os
    import pytest

    class ResultCollector:
        def __init__(self):
            self.results = []

        def pytest_runtest_logreport(self, report):
            if report.when == 'call':
                self.results.append((report.nodeid, report.outcome))

    collector = ResultCollector()
    with open(os.devnull, 'w') as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        pytest.main(['test.py::TestPart2Modelling', '--tb=no', '-q'], plugins=[collector])
        sys.stdout = old_stdout

    for nodeid, outcome in collector.results:
        test_name = nodeid.split('::')[-1]
        print(f"  {test_name}: {outcome.upper()}")
