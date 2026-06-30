import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

df = pd.read_csv("data/loan_data.csv")

print("\n========== LOAN APPROVAL PREDICTION ==========\n")

print(df.head())

print("\nDataset Shape:", df.shape)

print("\nMissing Values:\n")

print(df.isnull().sum())



encoder = LabelEncoder()

categorical_columns = [
    "Gender",
    "Married",
    "Education",
    "Property Area",
    "Loan Status"
]

for column in categorical_columns:
    df[column] = encoder.fit_transform(df[column])

print("\nDataset Summary\n")

print(df.describe())

plt.figure(figsize=(6,5))

df["Loan Status"].value_counts().plot(kind="bar")

plt.title("Loan Approval Distribution")

plt.xlabel("Loan Status")

plt.ylabel("Count")

plt.savefig("charts/loan_status_distribution.png")

plt.show()

plt.figure(figsize=(7,5))

plt.hist(
    df["Applicant Income"],
    bins=30
)

plt.title("Applicant Income Distribution")

plt.xlabel("Income")

plt.ylabel("Count")

plt.savefig("charts/income_distribution.png")

plt.show()

plt.figure(figsize=(7,5))

plt.hist(
    df["Loan Amount"],
    bins=30
)

plt.title("Loan Amount Distribution")

plt.xlabel("Loan Amount")

plt.ylabel("Count")

plt.savefig("charts/loan_amount_distribution.png")

plt.show()

X = df.drop("Loan Status", axis=1)

y = df["Loan Status"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

lr = LogisticRegression(max_iter=1000)

lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

dt = DecisionTreeClassifier(
    random_state=42
)

dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

xgb = XGBClassifier(
    random_state=42,
    eval_metric="logloss"
)

xgb.fit(X_train, y_train)

xgb_pred = xgb.predict(X_test)

def evaluate(name, y_true, pred):

    accuracy = accuracy_score(y_true, pred)

    precision = precision_score(y_true, pred)

    recall = recall_score(y_true, pred)

    f1 = f1_score(y_true, pred)

    print(f"\n{name}")

    print("Accuracy :", round(accuracy,3))

    print("Precision:", round(precision,3))

    print("Recall   :", round(recall,3))

    print("F1 Score :", round(f1,3))

    return accuracy

lr_acc = evaluate(
    "Logistic Regression",
    y_test,
    lr_pred
)

dt_acc = evaluate(
    "Decision Tree",
    y_test,
    dt_pred
)

rf_acc = evaluate(
    "Random Forest",
    y_test,
    rf_pred
)

xgb_acc = evaluate(
    "XGBoost",
    y_test,
    xgb_pred
)

comparison = pd.DataFrame({

    "Model":[
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost"
    ],

    "Accuracy":[
        lr_acc,
        dt_acc,
        rf_acc,
        xgb_acc
    ]

})

print("\nMODEL COMPARISON\n")

print(comparison.to_string(index=False))


scores = {

    "Logistic Regression": lr_acc,

    "Decision Tree": dt_acc,

    "Random Forest": rf_acc,

    "XGBoost": xgb_acc

}

best_model = max(
    scores,
    key=scores.get
)

print("\nBest Model:", best_model)


best_models = {

    "Logistic Regression": lr,

    "Decision Tree": dt,

    "Random Forest": rf,

    "XGBoost": xgb

}

joblib.dump(

    best_models[best_model],

    "models/best_model.pkl"

)

best_predictions = best_models[best_model].predict(X_test)

cm = confusion_matrix(
    y_test,
    best_predictions
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot()

plt.title("Confusion Matrix")

plt.savefig(
    "charts/confusion_matrix.png"
)

plt.show()

importance = pd.Series(

    rf.feature_importances_,

    index=X.columns

)

importance.sort_values().plot(

    kind="barh",

    figsize=(8,5)

)

plt.title("Feature Importance")

plt.savefig(
    "charts/feature_importance.png"
)

plt.show()


plt.figure(figsize=(8,5))

plt.bar(

    comparison["Model"],

    comparison["Accuracy"]

)

plt.ylabel("Accuracy")

plt.title("Model Accuracy Comparison")

plt.xticks(rotation=15)

plt.savefig(
    "charts/model_comparison.png"
)

plt.show()

with open(
    "reports/loan_approval_report.txt",
    "w",
    encoding="utf-8"
) as report:

    report.write("LOAN APPROVAL PREDICTION REPORT\n\n")

    report.write(f"Dataset Size: {len(df)}\n\n")

    report.write("MODEL ACCURACY\n\n")

    report.write(f"Logistic Regression : {lr_acc:.3f}\n")
    report.write(f"Decision Tree : {dt_acc:.3f}\n")
    report.write(f"Random Forest : {rf_acc:.3f}\n")
    report.write(f"XGBoost : {xgb_acc:.3f}\n\n")

    report.write(f"Best Model : {best_model}\n")


    