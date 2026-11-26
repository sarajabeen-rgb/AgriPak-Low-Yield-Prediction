
# ==========================================================
# AGRIPAK FARMS - LOW-YIELD RISK PREDICTION
# WEEK 1: DATA LOADING, CLEANING AND BASELINE MODEL
# ==========================================================

from pathlib import Path

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


# ----------------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# ----------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "crop_data.csv"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "low_yield_risk"

RANDOM_STATE = 42


# ----------------------------------------------------------
# 2. LOAD DATASET
# ----------------------------------------------------------

print("\n========== LOADING DATASET ==========")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

print("\nFirst five rows:")
print(df.head())

print("\nColumn information:")
print(df.info())


# ----------------------------------------------------------
# 3. DATA INSPECTION AND CLEANING
# ----------------------------------------------------------

print("\n========== DATA CLEANING ==========")

# Remove unnecessary spaces from column names
df.columns = df.columns.str.strip()

# Remove unnecessary spaces from categorical values
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].str.strip()

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

missing_before = int(df.isnull().sum().sum())

# Check duplicate records
duplicate_count = int(df.duplicated().sum())

print("\nDuplicate records:", duplicate_count)

# Remove exact duplicate records, if any
df = df.drop_duplicates()

# Check data types
print("\nData types:")
print(df.dtypes)

# Validate target column
if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found!")

# Check target values
print("\nTarget distribution:")
print(df[TARGET].value_counts())

if df[TARGET].isnull().any():
    raise ValueError("Target column contains missing values.")

if set(df[TARGET].unique()) != {0, 1}:
    raise ValueError("Expected binary target values 0 and 1.")

# Save cleaned dataset
df.to_csv(
    OUTPUT_DIR / "cleaned_data.csv",
    index=False
)

# Cleaning summary
cleaning_summary = pd.DataFrame({
    "Check": [
        "Missing values before cleaning",
        "Duplicate rows found",
        "Duplicate rows removed",
        "Rows after cleaning",
        "Columns after cleaning"
    ],
    "Result": [
        missing_before,
        duplicate_count,
        duplicate_count,
        len(df),
        len(df.columns)
    ]
})

cleaning_summary.to_csv(
    OUTPUT_DIR / "cleaning_summary.csv",
    index=False
)

print("\nCleaning completed!")


# ----------------------------------------------------------
# 4. SEPARATE FEATURES AND TARGET
# ----------------------------------------------------------

print("\n========== FEATURES AND TARGET ==========")

X = df.drop(columns=[TARGET])
y = df[TARGET]

print("Features shape:", X.shape)
print("Target shape:", y.shape)


# ----------------------------------------------------------
# 5. STRATIFIED TRAIN-TEST SPLIT
# ----------------------------------------------------------

print("\n========== TRAIN TEST SPLIT ==========")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining target proportions:")
print(y_train.value_counts(normalize=True))

print("\nTesting target proportions:")
print(y_test.value_counts(normalize=True))


# Save training and testing datasets

train_data = X_train.copy()
train_data[TARGET] = y_train

test_data = X_test.copy()
test_data[TARGET] = y_test

train_data.to_csv(
    OUTPUT_DIR / "train.csv",
    index=False
)

test_data.to_csv(
    OUTPUT_DIR / "test.csv",
    index=False
)

print("\nTrain and test files saved!")


# ----------------------------------------------------------
# 6. DATA PREPROCESSING
# ----------------------------------------------------------

print("\n========== DATA PREPROCESSING ==========")

# Identify numerical columns
numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

# Identify categorical columns
categorical_features = X_train.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("Numerical features:", numeric_features)
print("Categorical features:", categorical_features)

# Numerical preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer(transformers=[
    ("numerical", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features)
])


# ----------------------------------------------------------
# 7. LOGISTIC REGRESSION BASELINE MODEL
# ----------------------------------------------------------

print("\n========== MODEL TRAINING ==========")

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train using training data only
model.fit(X_train, y_train)

print("Logistic Regression training completed!")


# ----------------------------------------------------------
# 8. MODEL EVALUATION
# ----------------------------------------------------------

print("\n========== MODEL EVALUATION ==========")

# Predict on unseen test data
y_pred = model.predict(X_test)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Save metrics
metrics_df = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
    "Score": [accuracy, precision, recall, f1]
})

metrics_df.to_csv(
    OUTPUT_DIR / "baseline_metrics.csv",
    index=False
)


# ----------------------------------------------------------
# 9. DATA LEAKAGE SANITY CHECK
# ----------------------------------------------------------

print("\n========== LEAKAGE SANITY CHECK ==========")

# Convert categorical features to numerical dummy variables
encoded_features = pd.get_dummies(
    X,
    dummy_na=False,
    dtype=int
)

# Calculate correlation with target
correlations = encoded_features.corrwith(y)

# Create correlation report
correlation_report = correlations.reset_index()

correlation_report.columns = [
    "Feature",
    "Correlation"
]

correlation_report["Absolute_Correlation"] = (
    correlation_report["Correlation"].abs()
)

# Sort by absolute correlation
correlation_report = correlation_report.sort_values(
    by="Absolute_Correlation",
    ascending=False
)

# Flag correlations above 0.9
flagged_features = correlation_report[
    correlation_report["Absolute_Correlation"] > 0.9
]

print("\nAll feature correlations:")
print(correlation_report.to_string(index=False))

print("\nFlagged features (absolute correlation > 0.9):")

if flagged_features.empty:
    print("No features crossed the 0.9 correlation threshold.")
else:
    print(flagged_features.to_string(index=False))

# Save leakage report
correlation_report.to_csv(
    OUTPUT_DIR / "leakage_report.csv",
    index=False
)


# ----------------------------------------------------------
# 10. SAVE TRAINED MODEL
# ----------------------------------------------------------

joblib.dump(
    model,
    OUTPUT_DIR / "logistic_regression_model.pkl"
)

print("\nModel saved successfully!")


# ----------------------------------------------------------


