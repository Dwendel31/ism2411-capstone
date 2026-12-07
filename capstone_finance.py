
"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Dylan Wendel
Date: December 2026

Business Questions:
1. Do borrowers with lower credit scores default on loans more often?

2. Which industries make the bank the most money, and which make the least?

3. Do borrowers with higher interest rates actually bring in more profit for the bank?

AI Disclosure:
  AI was used for Python syntax assistance and debugging.
"""


import pandas as pd
import matplotlib.pyplot as plt
import os

# Create folders if they do not already exist
os.makedirs("data", exist_ok=True)
os.makedirs("charts", exist_ok=True)


# ==========================================
# PART 1: LOAD THE DATA
# ==========================================

df = pd.read_csv("data/capstone_finance.csv")

print("Original dataset shape:", df.shape)

# Standardize column names
df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

print("\nOriginal data preview:")
print(df.head())


# ==========================================
# PART 2: CLEAN THE DATA
# ==========================================

# Remove duplicate rows
df = df.drop_duplicates()

# Clean application dates
df["application_date"] = pd.to_datetime(
    df["application_date"],
    errors="coerce"
)

# Clean loan amounts
df["loan_amount"] = (
    df["loan_amount"]
    .astype(str)
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
)

df["loan_amount"] = pd.to_numeric(
    df["loan_amount"],
    errors="coerce"
)

# Clean profit values
df["profit"] = (
    df["profit"]
    .astype(str)
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
)

df["profit"] = pd.to_numeric(
    df["profit"],
    errors="coerce"
)

# Make sure numeric columns are numeric
df["credit_score"] = pd.to_numeric(
    df["credit_score"],
    errors="coerce"
)

df["interest_rate"] = pd.to_numeric(
    df["interest_rate"],
    errors="coerce"
)

df["employees"] = pd.to_numeric(
    df["employees"],
    errors="coerce"
)

# Standardize industry names
df["industry"] = (
    df["industry"]
    .astype(str)
    .str.strip()
    .str.title()
)

df["industry"] = df["industry"].replace({
    "Resturants": "Restaurants",
    "Constrction": "Construction"
})

# Remove impossible employee count
df = df[df["employees"] != 9999]

# Remove rows missing essential financial information
df = df.dropna(subset=[
    "loan_amount",
    "profit",
    "interest_rate",
    "loan_status",
    "industry"
])

# Standardize loan status
df["loan_status"] = df["loan_status"].astype(str).str.strip()

# Create a column identifying defaults
df["is_default"] = (
    df["loan_status"].str.lower() == "default"
)

# Save cleaned data
df.to_csv("data/clean_data.csv", index=False)

print("\nCleaned dataset shape:", df.shape)
print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nLoan status counts:")
print(df["loan_status"].value_counts())

print("\nCleaning complete!")


# ==========================================
# PART 3: BUSINESS QUESTION 1
# Do borrowers with lower credit scores
# default on loans more often?
# ==========================================

df["credit_group"] = pd.cut(
    df["credit_score"],
    bins=[0, 599, 649, 699, 749, 900],
    labels=[
        "Below 600",
        "600-649",
        "650-699",
        "700-749",
        "750+"
    ]
)

credit_analysis = df.dropna(
    subset=["credit_group"]
).copy()

credit_defaults = (
    credit_analysis.groupby(
        "credit_group",
        observed=False
    )["is_default"].mean() * 100
)

print("\nQUESTION 1: Default Rate by Credit Score")
print(credit_defaults.round(2))

plt.figure(figsize=(9, 5))
credit_defaults.plot(kind="bar")

plt.title("Loan Default Rate by Credit Score")
plt.xlabel("Credit Score Range")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("charts/question1_credit_defaults.png")
plt.show()
plt.close()


# ==========================================
# PART 4: BUSINESS QUESTION 2
# Which industries make the bank the most
# money, and which make the least?
# ==========================================

industry_profit = (
    df.groupby("industry")["profit"]
    .mean()
    .sort_values(ascending=False)
)

print("\nQUESTION 2: Average Profit by Industry")
print(industry_profit.round(2))

plt.figure(figsize=(10, 6))
industry_profit.plot(kind="bar")

plt.title("Average Loan Profit by Industry")
plt.xlabel("Industry")
plt.ylabel("Average Profit ($)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig("charts/question2_industry_profit.png")
plt.show()
plt.close()


# ==========================================
# PART 5: BUSINESS QUESTION 3
# Do borrowers with higher interest rates
# actually bring in more profit?
# ==========================================

df["rate_group"] = pd.cut(
    df["interest_rate"],
    bins=[0, 8, 10, 12, 14, 20],
    labels=[
        "Below 8%",
        "8-10%",
        "10-12%",
        "12-14%",
        "14%+"
    ]
)

rate_analysis = df.dropna(
    subset=["rate_group"]
).copy()

rate_profit = (
    rate_analysis.groupby(
        "rate_group",
        observed=False
    )["profit"].mean()
)

print("\nQUESTION 3: Average Profit by Interest Rate")
print(rate_profit.round(2))

plt.figure(figsize=(9, 5))
rate_profit.plot(kind="bar")

plt.title("Average Loan Profit by Interest Rate")
plt.xlabel("Interest Rate Range")
plt.ylabel("Average Profit ($)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("charts/question3_interest_profit.png")
plt.show()
plt.close()


# ==========================================
# PART 6: FINISH
# ==========================================

print("\nAll three business questions are complete!")
print("Clean data saved in the data folder.")
print("All three charts saved in the charts folder.")
