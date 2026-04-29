# Predicting Diabetes Onset — Pima Indians Diabetes Database

Binary classification project predicting whether a patient will be diagnosed with diabetes within five years, using eight clinical measurements from the Pima Indians Diabetes Database.

**Team 65 · Introduction to Machine Learning**

---

## Problem Statement

768 female patients of Pima Indian heritage (age ≥ 21) are each described by eight numerical medical measurements. The goal is to classify each patient as diabetic (1) or non-diabetic (0). The dataset is moderately imbalanced: 500 non-diabetic (65.1%) vs 268 diabetic (34.9%), which makes accuracy alone a misleading metric — a model that always predicts "no diabetes" already scores 65.1% without learning anything.

---

## Dataset

**Source:** [Pima Indians Diabetes Database — UCI / Kaggle](https://archive.ics.uci.edu/dataset/34/diabetes)

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration (2-hour oral glucose tolerance test), mg/dL |
| BloodPressure | Diastolic blood pressure, mmHg |
| SkinThickness | Triceps skinfold thickness, mm |
| Insulin | 2-hour serum insulin, μU/ml |
| BMI | Body mass index, kg/m² |
| DiabetesPedigreeFunction | Genetic risk score encoding family history |
| Age | Age in years |
| **Outcome** | Target: 1 = diabetes diagnosed within 5 years, 0 = no diagnosis |

---

## Key Findings

- **Glucose** is the strongest predictor of diabetes (Pearson r = 0.47)
- **BMI** (r = 0.29) and **Age** (r = 0.24) are the next most informative features
- **BloodPressure** has the weakest linear relationship with the outcome (r = 0.07)
- **48.7% of Insulin values** were recorded as zero — medically impossible, treated as missing
- Class imbalance pushes all models toward predicting the majority class under default thresholds

---

## Preprocessing

1. **Missing value detection:** Zeros in Glucose, BloodPressure, SkinThickness, Insulin, BMI are physiologically impossible → treated as missing
2. **Median imputation:** Each column filled with its median (robust to skew and outliers)
3. **Feature engineering:**
   - `Insulin_was_missing`: binary flag (1 = insulin was not measured originally)
   - `Glucose_category_Normal`: 1 if Glucose < 140 mg/dL (ADA clinical threshold)
4. **Train/test split:** 80% train (614 rows) / 20% test (154 rows), stratified by class
5. **Scaling:** `StandardScaler` fitted on training set only (prevents data leakage)

Final feature count: **10 features** (8 original + 2 engineered)

---

## Models

| Model | Why chosen |
|---|---|
| Logistic Regression | Linear baseline; Glucose's linear relationship with outcome |
| Decision Tree (depth=5) | Captures non-linear interactions (e.g. high Glucose AND high BMI); no scaling required |
| KNN (k=17) | Instance-based; finds most similar patients; k tuned via cross-validation |

**Evaluation:** 5-fold stratified cross-validation on training set only

---

## Results

| Model | Test Accuracy | Test Recall | Test F1 | CV Accuracy | CV F1 |
|---|---|---|---|---|---|
| **Decision Tree** ✓ | 0.766 | **0.722** | **0.684** | 0.731 ± 0.023 | 0.582 ± 0.068 |
| KNN (k=17) | 0.747 | 0.593 | 0.621 | 0.772 ± 0.027 | 0.641 ± 0.040 |
| **Logistic Regression** ✓ | 0.708 | 0.519 | 0.555 | **0.795 ± 0.025** | **0.669 ± 0.033** |

*Precision, Recall, F1 computed on the diabetic class (class 1)*
*Baseline (always predict no diabetes): accuracy = 65.1%, recall = 0%*

**Two answers depending on context:**
- **Best for medicine (recall):** Decision Tree — catches 72.2% of true diabetics vs 51.9% for Logistic Regression. That is 11 additional patients correctly flagged out of 54 real diabetics.
- **Best by CV stability:** Logistic Regression — highest cross-validation accuracy (79.5%) and F1 (66.9%), lower variance across folds.

---

## Error Analysis

Decision Tree confusion matrix on 154-patient test set:

|  | Predicted No Diabetes | Predicted Diabetes |
|---|---|---|
| **Actual No Diabetes** | 79 (TN) | 21 (FP) |
| **Actual Diabetes** | 15 (FN) | 39 (TP) |

- **15 false negatives** = diabetic patients missed (false negative rate: 28%)
- Patients most likely to be missed: moderate glucose (100–125 mg/dL) and BMI below 32 — they fall in the overlapping zone between the two classes
- All three models share the same directional failure: high false negative rates on the diabetic class, driven by the 65/35 class imbalance

---

## Limitations

- **Insulin imputation:** 374 of 768 patients (48.7%) have their Insulin value replaced by a single constant (125 μU/ml). This erases almost all discriminative power from that feature for nearly half the dataset.
- **Class imbalance:** 65/35 split pushes every model's decision boundary toward predicting no diabetes under default thresholds.
- **Single snapshot:** The dataset contains one glucose measurement per patient. HbA1c (3-month average blood glucose) would provide a stronger longitudinal signal.

---

## Future Work

- **SMOTE** — oversample the minority class to address 65/35 imbalance
- **KNN imputation** — replace missing Insulin values using similar patients rather than a single population median
- **Random Forest / Gradient Boosting** — reduce the variance instability seen in the single Decision Tree while preserving strong recall
- **Lower classification threshold** — reducing LR threshold from 0.50 to 0.40 improved recall to ~65% (tested but not applied)

---

## Project Structure

```
├── 65_Week2_EDA_Preprocessing_final.ipynb   # EDA, missing value handling, feature engineering, scaling
├── 65_Week3_Modelling.ipynb                 # Model training, cross-validation, comparison, error analysis
├── 65_Week4_FinalReport.pdf                 # Final written report
├── diabetes.csv                             # Original dataset (raw)
├── diabetes_clean.csv                       # Cleaned dataset after preprocessing (output of Week 2)
└── README.md
```

---

## How to Run

**Requirements:**
```
pandas
numpy
matplotlib
seaborn
scikit-learn
```

Install:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

**Run order:**
1. Open and run `65_Week2_EDA_Preprocessing_final.ipynb` — generates `diabetes_clean.csv`
2. Open and run `65_Week3_Modelling.ipynb` — loads `diabetes_clean.csv`, trains and evaluates all models

All random states are fixed at `random_state=42` for reproducibility.

---

## References

Smith, J. W., Everhart, J. E., Dickson, W. C., Knowler, W. C., & Johannes, R. S. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. *Proceedings of the Annual Symposium on Computer Application in Medical Care*, 261–265.

Scikit-learn Developers. (2024). *scikit-learn: Machine Learning in Python*. https://scikit-learn.org

UCI Machine Learning Repository. Pima Indians Diabetes Database. https://archive.ics.uci.edu/dataset/34/diabetes
