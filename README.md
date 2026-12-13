# Telco Customer Churn Prediction

CM2604 Machine Learning – Coursework Part 01 (Robert Gordon University / IIT)

This project predicts whether a telecom customer will **churn** (cancel their service) using three classification models:
**K-Nearest Neighbours (KNN)**, **Logistic Regression** and **Random Forest**.
Each model is trained in two settings: a **baseline** (default settings) and a **tuned** model (GridSearchCV).

## Dataset

- **Telco Customer Churn** (Kaggle): https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- 7,043 customers, 21 columns; target column `Churn` (Yes/No)

## Project structure

```
TelcoCustomerChurn/
├── data/
│   ├── raw/
│   │   └── WA_Fn-UseC_-Telco-Customer-Churn.csv   # original dataset
│   └── processed/
│       ├── train.csv                              # 80% training set (created by notebook 02)
│       └── test.csv                               # 20% test set (created by notebook 02)
├── notebooks/
│   ├── 01_eda.ipynb                  # Exploratory data analysis
│   ├── 02_preprocessing.ipynb        # Cleaning, encoding, train/test split, leakage checks
│   ├── 03_knn.ipynb                  # KNN: baseline vs tuned
│   ├── 04_logistic_regression.ipynb  # Logistic Regression: baseline vs tuned
│   ├── 05_random_forest.ipynb        # Random Forest: baseline vs tuned
│   └── 06_model_comparison.ipynb     # Compare all models
├── results/
│   ├── knn_results.csv
│   ├── lr_results.csv
│   └── rf_results.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## How to run

1. Clone the repository:
   ```bash
   git clone https://github.com/MithuniKarunathilake/TelcoCustomerChurn.git
   cd TelcoCustomerChurn
   ```
2. Install the libraries:
   ```bash
   pip install -r requirements.txt
   ```
3. Open Jupyter and run the notebooks **in order (01 to 06)**:
   ```bash
   jupyter notebook
   ```
   - Notebook 02 creates `train.csv` and `test.csv`, which notebooks 03–05 use.
   - Notebooks 03–05 save their results to `results/`, which notebook 06 uses.

## Method

| Step | What was done |
|---|---|
| EDA | Checked data quality, class imbalance, churn drivers, a Contract × InternetService pivot table and correlations |
| Cleaning | Converted `TotalCharges` to numbers (11 blanks set to 0), dropped `customerID` |
| Encoding | Yes/No columns mapped to 0/1; one-hot encoding for `InternetService`, `Contract` and `PaymentMethod` |
| Split | 80/20 stratified train/test split (`random_state=42`) |
| Scaling | `StandardScaler` for KNN and Logistic Regression, fitted on the training set only |
| Tuning | `GridSearchCV`, 5-fold cross-validation, `scoring="f1"` |
| Evaluation | Accuracy, precision, recall, F1, ROC-AUC, confusion matrix, ROC curve, training vs validation curves |

## Results (test set)

| Model | Setting | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| KNN | Baseline | 0.747 | 0.525 | 0.500 | 0.512 | 0.772 |
| KNN | Tuned | 0.779 | 0.584 | 0.575 | 0.580 | 0.825 |
| Logistic Regression | Baseline | 0.807 | 0.659 | 0.564 | 0.608 | 0.842 |
| Logistic Regression | Tuned | 0.739 | 0.505 | 0.781 | 0.613 | 0.841 |
| Random Forest | Baseline | 0.789 | 0.628 | 0.497 | 0.555 | 0.829 |
| **Random Forest** | **Tuned** | 0.757 | 0.529 | **0.789** | **0.633** | **0.845** |

**Best model: tuned Random Forest.** It has the highest F1, recall and ROC-AUC, catching about 79% of churners.
F1 and recall are the main metrics because the data is imbalanced and missing a churner is costly.

## Libraries

Python 3, pandas, NumPy, matplotlib, seaborn, scikit-learn (see `requirements.txt`).
