# Customer Churn Prediction Using Machine Learning

## Live Demo: https://customer-churn-predictiongit-nnecrvsbsljwhdjtxg3appr.streamlit.app/

## Project Overview

Customer Churn Prediction is a Machine Learning project designed to identify customers who are likely to discontinue a company's services. The project uses historical telecom customer data to analyze customer behavior, identify churn patterns, and predict the probability of customer churn.

The objective is to help businesses understand customer retention risks and take proactive measures to improve customer satisfaction and reduce customer loss.

## Objectives

- Analyze customer information and identify factors influencing churn.
- Perform Exploratory Data Analysis (EDA) to understand customer behavior.
- Clean and preprocess the dataset.
- Handle class imbalance using SMOTE.
- Perform feature engineering and categorical encoding.
- Train and compare multiple Machine Learning algorithms.
- Optimize the best-performing model.
- Explain predictions using SHAP.
- Develop an interactive Streamlit application for churn prediction.

## Dataset

**Source:** Hugging Face – Scikit-learn Churn Prediction Dataset

- Total records: 7,043
- Original features: 21
- Target variable: `Churn`

The dataset contains customer demographics, subscription details, service usage, contract information, monthly charges, and total charges.

## Project Workflow

### 1. Data Preprocessing
- Checked missing values and duplicate records.
- Corrected data types.
- Handled missing values.
- Converted categorical variables into numerical representations.
- Applied binary encoding and One-Hot Encoding.
- Separated input features and target variable.

### 2. Exploratory Data Analysis (EDA)

Analyzed customer churn patterns using visualizations and statistical exploration.

Investigated relationships between churn and:
- Customer tenure
- Contract type
- Monthly charges
- Payment methods
- Internet services
- Customer demographics

### 3. Feature Engineering

Created additional features to improve predictive performance:

- `TenureGroup`
- `AvgMonthlySpending`
- `IsNewCustomer`
- `IsLongTermCustomer`
- `IsMonthToMonth`
- `HasInternetService`
- `TotalServices`
- `HasMultipleServices`

### 4. Handling Class Imbalance

Applied SMOTE (Synthetic Minority Over-sampling Technique) to the training data to address class imbalance and improve the model's ability to identify customers who churn.

### 5. Model Building and Comparison

Trained and evaluated multiple Machine Learning algorithms:

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- XGBoost

Evaluated model performance using:
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix
- Classification Report

### 6. Hyperparameter Tuning

Selected Random Forest as the final model and optimized its hyperparameters.

Final model configuration:
- Number of estimators: 300
- Maximum depth: 10
- Minimum samples split: 10
- Minimum samples leaf: 4

The final pipeline includes StandardScaler, SMOTE, and Random Forest.

### 7. Model Explainability Using SHAP

Integrated SHAP (SHapley Additive exPlanations) to understand model predictions.

Used SHAP visualizations to:
- Identify important churn-related features.
- Understand how individual features influence predictions.
- Explain individual customer predictions.
- Improve model interpretability.

### 8. Model Deployment

Developed an interactive Streamlit application that allows users to enter customer information and receive:

- Predicted churn probability.
- Customer risk classification.
- Low Risk, Medium Risk, or High Risk indication.
- Important contributing factors using SHAP.

Project risk thresholds:
- Below 30%: Low Risk
- 30% to below 60%: Medium Risk
- 60% and above: High Risk

These thresholds are project-defined categories.

## Technologies Used

- **Programming:** Python
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn, XGBoost
- **Imbalanced Data:** Imbalanced-learn (SMOTE)
- **Explainable AI:** SHAP
- **Model Persistence:** Joblib
- **Application Development:** Streamlit
- **Version Control:** Git and GitHub

## Project Files

- `app.py` – Streamlit application.
- `churn_deployment.pkl` – Saved trained model and feature columns.
- `README.md` – Project documentation.

## Key Learning Outcomes

Through this project, I gained practical experience in data preprocessing, exploratory data analysis, feature engineering, handling imbalanced datasets, model comparison, hyperparameter tuning, explainable AI, model serialization, and developing an interactive Machine Learning application.

## Future Improvements

- Improve model performance through further experimentation.
- Add customer retention recommendations.
- Integrate a database for customer records.
- Deploy the application publicly.
- Monitor model performance using new customer data.

## Presented By: SHAIK NIHA SUHANI
**Customer Churn Prediction – Machine Learning Project**
