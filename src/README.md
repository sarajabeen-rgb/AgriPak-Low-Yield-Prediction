# AgriPak Farms – Low-Yield Risk Prediction

## 1. Project Overview

This project aims to develop a Machine Learning model that identifies agricultural fields at risk of low yield before harvesting.

The project uses agricultural data containing information about soil type, crop, rainfall, temperature, fertilizer usage, irrigation and weather conditions.

## 2. Week 1 Objectives

- Create and organize the project repository.
- Load and inspect the agricultural dataset.
- Clean the dataset and document cleaning decisions.
- Perform a reproducible stratified train-test split.
- Train a Logistic Regression baseline model.
- Evaluate model performance.
- Perform a correlation-based data leakage sanity check.

## 3. Dataset Information

- Total records: 50,000
- Total columns: 10
- Target column: `low_yield_risk`
- Target classes: 0 (Not at risk), 1 (At risk)

### Features

- region
- soil_type
- crop
- rainfall_mm
- temperature_c
- fertilizer_used
- irrigation_used
- weather_condition
- days_to_harvest

## 4. Data Cleaning Decisions

Initial dataset inspection showed:

- Missing values: 0
- Duplicate records: 0
- Data types: Appropriate for the respective columns.

Cleaning actions:

- Removed unnecessary whitespace from column names.
- Removed surrounding whitespace from categorical values.
- Included duplicate removal as a precaution, although no duplicates were found.
- No missing-value imputation was required for the original dataset.

For model preprocessing, median imputation and most-frequent-value imputation were included in the pipeline to handle potential missing values in future data.

## 5. Train-Test Split

- Training data: 80%
- Testing data: 20%
- Random state: 42
- Stratification: Enabled

## 6. Machine Learning Model

Baseline algorithm: Logistic Regression.

Preprocessing techniques:
- StandardScaler for numerical features.
- OneHotEncoder for categorical features.
- SimpleImputer for missing-value handling.

## 7. Model Evaluation

| Metric | Score |
|---|---|
| Accuracy | 0.9187 |
| Precision | 0.8884 |
| Recall | 0.8780 |
| F1 Score | 0.8832 |

## 8. Data Leakage Sanity Check

The correlation of each feature with the target was calculated.

Flagging threshold: Absolute correlation greater than 0.9.

Initial findings:
- No feature crossed the specified 0.9 threshold.
- Rainfall showed the strongest negative correlation with the target.
- Feature availability at prediction time still needs to be considered when assessing possible leakage.

## 9. Project Structure

```text
AgriPak-Low-Yield-Prediction/
├── data/
│   ├── crop_data.csv
│   └── processed/
├── src/
│   └── pipeline.py
├── notebooks/
├── README.md
├── LICENSE
├── .gitignore
└── requirements.txt
```

## 10. How to Run

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

4. Place `crop_data.csv` inside the `data/` folder.
5. Run the pipeline:

```bash
python src/pipeline.py
```

## 11. Week 1 Outcome

A reproducible data ingestion, preprocessing and baseline modelling pipeline with evaluation metrics and a documented leakage sanity check.