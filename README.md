# Loan Approval Prediction

## Overview

This project predicts whether a loan application should be approved or rejected using supervised machine learning classification algorithms. It analyzes applicant information such as income, credit history, education, loan amount, and property area to assist in loan approval decisions.

## Project Objective

To build a machine learning model that predicts loan approval status based on applicant details, helping financial institutions make faster and more consistent lending decisions.

## Machine Learning Type

**Supervised Learning – Classification**

## Algorithms Used

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- XGBoost Classifier

## Dataset Features

- Gender
- Married
- Education
- Applicant Income
- Loan Amount
- Credit History
- Property Area
- Loan Status (Target Variable)

## Project Workflow

1. Generate or load the loan dataset.
2. Handle missing values.
3. Encode categorical features.
4. Split the dataset into training and testing sets.
5. Train multiple classification models.
6. Predict loan approval status.
7. Compare model performance.
8. Save the best-performing model.

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

## Data Visualizations

- Loan Approval Distribution
- Applicant Income Distribution
- Loan Amount Distribution
- Feature Importance
- Confusion Matrix
- Model Accuracy Comparison

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- XGBoost
- Joblib

## Project Structure

```
Project_2_Loan_Approval_Prediction
│
├── data/
│   └── loan_data.csv
├── charts/
│   ├── loan_status_distribution.png
│   ├── income_distribution.png
│   ├── loan_amount_distribution.png
│   ├── feature_importance.png
│   ├── confusion_matrix.png
│   └── model_comparison.png
├── reports/
│   └── loan_approval_report.txt
├── models/
│   └── best_model.pkl
├── generate_dataset.py
├── main.py
├── README.md
└── requirements.txt
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/ArchismitaBiswas/Loan-Approval-Prediction.git
```

2. Install the required libraries:

```bash
pip install -r requirements.txt
```

3. Generate the dataset:

```bash
python generate_dataset.py
```

4. Run the project:

```bash
python main.py
```

## Output

- Loan approval predictions
- Performance comparison of multiple machine learning models
- Feature importance analysis
- Confusion matrix
- Saved trained machine learning model (`best_model.pkl`)
- Automated performance report

## Skills Learned

- Classification Modeling
- Data Preprocessing
- Feature Encoding
- Handling Categorical Data
- Model Evaluation
- Machine Learning Workflow
- Banking Data Analysis
- Data Visualization

## Future Improvements

- Train the model on real-world banking datasets.
- Deploy the model as a web application using Flask or Streamlit.
- Add hyperparameter tuning for improved performance.
- Build an interactive dashboard for loan prediction.

## Conclusion

This project demonstrates a complete machine learning classification pipeline, from data preprocessing and feature engineering to model training, evaluation, visualization, and model saving. It provides a practical example of how machine learning can support loan approval decisions in the banking sector.
