# Lending Club Loan Default Prediction

## Overview

This project predicts whether a loan issued by Lending Club is likely to be **Fully Paid** or **Charged Off** using supervised machine learning techniques.

The objective is to build a robust classification model that can help financial institutions identify high-risk loan applicants before approving loans, thereby reducing default risk and improving lending decisions.

---

## Problem Statement

Loan defaults cause significant financial losses to lending institutions. Accurately identifying applicants who are likely to default enables lenders to:

- Reduce credit risk
- Improve loan approval decisions
- Minimize financial losses
- Increase portfolio quality

This project builds and compares multiple machine learning models to predict loan repayment behavior.

---

## Dataset

**Source:** Lending Club Loan Data

The dataset contains historical information about loans issued by Lending Club, including:

- Borrower information
- Employment details
- Loan amount
- Interest rate
- Annual income
- Credit history
- Home ownership
- Debt-to-income ratio
- Revolving credit utilization
- Loan status

### Target Variable

- **Fully Paid**
- **Charged Off**

This project performs binary classification on these two classes.

---

## Project Workflow

```
Raw Dataset
      │
      ▼
Data Cleaning
      │
      ▼
Feature Engineering
      │
      ▼
Preprocessing Pipeline
      │
      ▼
Train/Test Split
      │
      ▼
Model Training
      │
      ▼
Model Evaluation
      │
      ▼
Model Serialization
```

---

## Features Used

Some important features include:

- Loan Amount
- Interest Rate
- Installment
- Employment Length
- Home Ownership
- Annual Income
- Verification Status
- Purpose
- Debt-to-Income Ratio
- Revolving Utilization
- Open Accounts
- Public Records
- Credit History Length
- Total Accounts
- Application Type

---

## Data Cleaning

The dataset required extensive preprocessing before model training.

Major preprocessing steps include:

- Removed columns having more than **30% missing values**
- Selected only:
  - Fully Paid
  - Charged Off
- Removed unnecessary identifier columns
- Converted percentage columns into numerical values
- Converted employment length into numeric format
- Converted earliest credit line into account age
- Handled missing values using **Median** and **Most Frequent** imputation
- Prepared categorical and numerical features separately

---

## Feature Engineering

Custom preprocessing was performed using a reusable preprocessing function.

Examples include:

- Employment Length transformation
- Revolving Utilization percentage conversion
- Credit history age calculation
- Handling missing values
- Data type conversion

---

## Machine Learning Pipeline

The project uses Scikit-learn Pipelines for reproducible preprocessing and model training.

Pipeline Components:

- Custom Feature Transformer
- Column Transformer
- Numerical Imputer
- Categorical Imputer
- One Hot Encoding
- Machine Learning Model

---

## Models Implemented

### 1. XGBoost Classifier

XGBoost was used as the primary model due to its excellent performance on structured tabular datasets.

### 2. Random Forest Classifier

A tuned Random Forest model was implemented for comparison.

Hyperparameters include:

- n_estimators = 400
- max_depth = 20
- min_samples_leaf = 30
- min_samples_split = 50
- max_features = sqrt
- class_weight = balanced

---

## Model Performance

### XGBoost

| Metric | Score |
|---------|-------|
| Train Accuracy | **92.27%** |
| Test Accuracy | **91.89%** |

---

### Random Forest

| Metric | Score |
|---------|-------|
| Train Accuracy | **79.13%** |
| Test Accuracy | **79.10%** |

---

## Evaluation Metrics

The models were evaluated using:

- Accuracy
- Confusion Matrix
- ROC-AUC Score
- Classification Report

These metrics provide a comprehensive evaluation of classification performance.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Joblib

---

## Project Structure

```
LendingClub_Loan_Default_Prediction/

│
├── data/
     ├── accepted_2007_to_2018Q4
     └── rejected_2007_to_2018Q4
├── images/
     ├── confusion_matrix/
     └── workflow.png
├── models/
│   ├── random_forest_pipeline.pkl
│   └── xgboost_pipeline.pkl
├── notebooks/
│   └── LendingClub_Loan_Default_Prediction.ipynb
├── README.md
└── requirements.txt

```

---

## Installation

Clone the repository

```bash
git clone https://github.com/shubhamsadafule72/LendingClub_Loan_Default_Prediction.git
```

Move into the project directory

```bash
cd LendingClub-Loan-Default-Prediction
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Project

Open the notebook

```bash
jupyter notebook
```

Run all cells to:

- Load the dataset
- Clean the data
- Train the models
- Evaluate performance
- Save the trained pipeline

---

## Model Serialization

The trained pipeline is saved using Joblib.

```python
joblib.dump(xgboost_pipeline, "xgboost_pipeline.pkl")
```

Load the trained model

```python
import joblib

model = joblib.load("xgboost_pipeline.pkl")
prediction = model.predict(new_data)
```

---

## Key Learning Outcomes

- End-to-end machine learning workflow
- Data cleaning for real-world financial datasets
- Feature engineering
- Building reusable preprocessing pipelines
- Training multiple classification models
- Model comparison and evaluation
- Pipeline serialization for deployment

---

## Future Improvements

- Hyperparameter optimization using RandomizedSearchCV/GridSearchCV
- Address class imbalance using SMOTE or other resampling techniques
- Deploy the trained model with FastAPI or Flask
- Build a web interface using Streamlit
- Integrate experiment tracking with MLflow
- Add explainability using SHAP values

---

## Author

**Shubham Sadafule**

Aspiring Data Scientist | Machine Learning Enthusiast

GitHub: https://github.com/shubhamsadafule72

---

## License

This project is intended for educational and portfolio purposes.