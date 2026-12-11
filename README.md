# Task 1: Data Cleaning & Preprocessing (Titanic Dataset)

**Internship:** Elevate Labs – AI & ML Internship  
**Objective:** Learn how to clean and prepare raw data for machine learning using Python, Pandas, NumPy, Matplotlib, Seaborn, and scikit-learn.

---

## Project Structure

```text
Task_1_Data_Cleaning_Preprocessing/
├── data/
│   ├── Titanic-Dataset.csv       # Raw dataset (891 rows x 12 columns)
│   └── titanic_cleaned.csv       # Cleaned, encoded, outlier-filtered, standardized dataset (751 rows x 10 columns)
├── outputs/
│   ├── 01_missing_values.png
│   ├── 02_boxplots_before_outlier_removal.png
│   ├── 03_boxplots_after_outlier_removal.png
│   └── 04_scaling_comparison.png
├── requirements.txt
├── task1_preprocessing.py
└── README.md
```

---

## Steps Performed

1. **Dataset Exploration (`load_and_explore`):**
   - Loaded `Titanic-Dataset.csv` (`891` rows × `12` columns, `0` duplicate rows).
   - Inspected data types (`int64`, `float64`, `str`) and missing values:
     - `Cabin`: `687` missing (`77.10%`)
     - `Age`: `177` missing (`19.87%`)
     - `Embarked`: `2` missing (`0.22%`)
2. **Missing Value Imputation (`handle_missing_values`):**
   - Imputed `Age` using subgroup median grouped by `Sex` and `Pclass` (`0` nulls remaining).
   - Imputed `Embarked` using its mode `'S'` (`0` nulls remaining).
   - Extracted a binary `Has_Cabin` indicator (`1` if `Cabin` present, `0` otherwise) to preserve cabin availability signal without fabricating sparse cabin numbers, then dropped `Cabin`, `PassengerId`, `Name`, and `Ticket`.
3. **Categorical Encoding (`encode_categorical_features`):**
   - Mapped `Sex` to binary (`male -> 0`, `female -> 1`).
   - One-hot encoded `Embarked` with `drop_first=True` (`Embarked_Q`, `Embarked_S`) to avoid multicollinearity.
4. **Outlier Detection & Removal (`remove_outliers_iqr`):**
   - Visualized boxplots before and after outlier removal for continuous features (`Age`, `Fare`).
   - Applied the $1.5 \times \text{IQR}$ rule:
     - `Age` bounds: `[-0.25, 57.75]` (`33` outliers)
     - `Fare` bounds: `[-26.72, 65.63]` (`116` outliers)
   - Combined filter removed `140` rows (`891 -> 751` rows).
5. **Feature Scaling (`scale_numerical_features`):**
   - Standardized numerical features (`Age`, `Fare`, `SibSp`, `Parch`) using `StandardScaler` ($\mu \approx 0$, $\sigma \approx 1$).
   - Compared `StandardScaler` against `MinMaxScaler` ($[0, 1]$ range) visually in `outputs/04_scaling_comparison.png`.
   - Exported the final dataset to `data/titanic_cleaned.csv`.

---

## How to Run

```bash
pip install -r requirements.txt
python task1_preprocessing.py
```

---

## Interview Questions & Answers

1. **What are the different types of missing data?**
   - **MCAR (Missing Completely at Random):** Missingness is unrelated to both observed and unobserved values (e.g., randomly dropped sensor packet).
   - **MAR (Missing at Random):** Missingness depends on observed variables, not the missing value itself (e.g., `Age` missingness varying by `Pclass`).
   - **MNAR (Missing Not at Random):** Missingness depends on the unobserved value itself (e.g., high-income respondents omitting income).

2. **How do you handle categorical variables?**
   - **Binary mapping / Label Encoding:** Converts categories to integers (best for binary features like `Sex` or truly ordinal features).
   - **One-Hot Encoding:** Creates binary indicator columns for nominal categories (like `Embarked`), optionally dropping one column (`drop_first=True`) for linear models to avoid the dummy variable trap.
   - **Target / Frequency Encoding:** Useful for high-cardinality categories (computed strictly inside CV folds to avoid leakage).

3. **What is the difference between normalization and standardization?**
   - **Normalization (Min-Max Scaling):** Rescales features to a fixed range, typically $[0, 1]$, via $(x - x_{\min}) / (x_{\max} - x_{\min})$. Sensitive to outliers; useful when bounded inputs are needed (e.g., neural nets, image pixels).
   - **Standardization (Z-score Scaling):** Centers data at mean $0$ and unit variance via $(x - \mu) / \sigma$. Less sensitive to extreme bounds and standard for distance/gradient-based models (SVM, Logistic Regression, PCA, KNN).

4. **How do you detect outliers?**
   - **Visual methods:** Boxplots, scatter plots, and histograms.
   - **Statistical rules:** IQR method ($< Q_1 - 1.5 \cdot \text{IQR}$ or $> Q_3 + 1.5 \cdot \text{IQR}$), Z-score ($|z| > 3$), or modified Z-score using MAD for skewed data.
   - **Model-based:** Isolation Forest, Local Outlier Factor (LOF), or DBSCAN.

5. **Why is preprocessing important in ML?**
   - Most algorithms cannot handle `NaN` values or raw text strings directly, assume comparable feature scales (for gradient descent and distance metrics), and degrade when noisy duplicates or extreme outliers distort parameter estimates.

6. **What is one-hot encoding vs label encoding?**
   - **Label encoding** assigns integers ($0, 1, 2, \dots$) to categories, which introduces an artificial numeric ordering that misleads linear/distance models on nominal data.
   - **One-hot encoding** creates separate binary columns per category without imposing false ordinality, at the cost of higher dimensionality.

7. **How do you handle data imbalance?**
   - **Resampling:** Oversampling the minority class (e.g., SMOTE), undersampling the majority class, or stratified splitting.
   - **Algorithm-level:** Using `class_weight='balanced'` or focal loss.
   - **Evaluation:** Using Precision, Recall, F1-score, PR-AUC, or ROC-AUC instead of raw accuracy.

8. **Can preprocessing affect model accuracy?**
   - Yes, substantially. Proper imputation, encoding, scaling, and outlier handling prevent distortion in gradient/distance models and preserve signal, whereas poor choices (e.g., data leakage from fitting scalers before train-test split, or label-encoding nominal features) can hurt generalization.
