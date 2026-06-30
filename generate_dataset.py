import pandas as pd
import random

genders = ["Male", "Female"]
married = ["Yes", "No"]
education = ["Graduate", "Not Graduate"]
property_area = ["Urban", "Semiurban", "Rural"]

rows = []

for _ in range(5000):

    gender = random.choice(genders)
    married_status = random.choice(married)
    edu = random.choice(education)

    income = random.randint(15000, 200000)

    loan_amount = random.randint(50000, 2000000)

    credit_history = random.choice([0, 1])

    area = random.choice(property_area)

    score = 0

    if income > 60000:
        score += 2

    if credit_history == 1:
        score += 4

    if loan_amount < income * 15:
        score += 2

    if edu == "Graduate":
        score += 1

    if area == "Urban":
        score += 1

    loan_status = "Approved" if score >= 6 else "Rejected"

    rows.append([
        gender,
        married_status,
        edu,
        income,
        loan_amount,
        credit_history,
        area,
        loan_status
    ])

df = pd.DataFrame(
    rows,
    columns=[
        "Gender",
        "Married",
        "Education",
        "Applicant Income",
        "Loan Amount",
        "Credit History",
        "Property Area",
        "Loan Status"
    ]
)

df.to_csv("data/loan_data.csv", index=False)

print("Loan dataset generated successfully!")