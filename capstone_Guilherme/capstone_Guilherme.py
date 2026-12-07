
"""
ISM2411 Capstone — Accounting Data Analysis
Author: Guilherme
Date:   December 6, 2026

Business Questions:
  1. Which vendors and terms get paid late most often?
  2. Which departments spend the most, and on what?
  3. Does spending jump at the start or end of the year?

AI Disclosure: AI was used to help develop and organize the Python
code, clean the dataset, perform the analyses, and create charts.
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

# Create the data folder if it does not already exist
os.makedirs("data", exist_ok=True)

# ── 1. LOAD ───────────────────────────────────────────────────

DATA_FILE = "Data/capstone_accounting.csv"

df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)
print(df.head())
df.info()

print("\nMissing values:")
print(df.isnull().sum())


# ── 2. CLEAN ──────────────────────────────────────────────────
# Each cleaning decision includes a reason.

# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Convert invoice_date to datetime
# Reason: dates must be recognized as dates to analyze spending over time.
df["invoice_date"] = pd.to_datetime(
    df["invoice_date"], errors="coerce"
)

# Count invalid or missing dates
print("\nInvalid or missing invoice dates:",
      df["invoice_date"].isna().sum())

# Remove rows without a valid invoice date.
# Reason: these records cannot be placed accurately in the yearly analysis.
df = df.dropna(subset=["invoice_date"])

# Convert amount from text to numeric.
# Removing dollar signs and commas allows mathematical calculations.
df["amount"] = (
    df["amount"]
    .astype(str)
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
)

df["amount"] = pd.to_numeric(df["amount"], errors="coerce")

# Remove rows with missing amounts.
# Reason: spending cannot be calculated without an amount.
df = df.dropna(subset=["amount"])

# Convert days_to_pay to numeric
df["days_to_pay"] = pd.to_numeric(
    df["days_to_pay"], errors="coerce"
)

# Replace the 9999 placeholder with a missing value.
# Reason: 9999 is not a realistic payment duration and would distort
# the late-payment analysis. The invoice itself is still useful for
# the spending analysis, so the entire row is not removed.
df.loc[df["days_to_pay"] == 9999, "days_to_pay"] = pd.NA

# Standardize vendor names by removing extra spaces
df["vendor"] = df["vendor"].str.strip()

# Standardize department names
df["department"] = df["department"].str.strip().str.title()

# Label missing departments as Unassigned.
# Reason: the spending amount is still valid, and keeping these rows
# allows us to account for all spending.
df["department"] = df["department"].fillna("Unassigned")

# Standardize expense categories
df["expense_category"] = (
    df["expense_category"].str.strip().str.title()
)

# Correct spelling inconsistencies discovered during inspection
df["expense_category"] = df["expense_category"].replace({
    "Office Suplies": "Office Supplies",
    "Sofware": "Software"
})

# Extract the allowed number of days from payment terms.
# For example, "Net 30" becomes 30.
df["terms_days"] = (
    df["payment_terms"].str.extract(r"(\d+)")[0].astype(int)
)

# Remove duplicate rows.
# Reason: duplicate invoices would cause spending and payment counts
# to be counted more than once.
duplicates = df.duplicated().sum()
print("\nDuplicate rows found:", duplicates)

df = df.drop_duplicates()

print("\nClean shape:", df.shape)
print("\nRemaining missing values:")
print(df.isnull().sum())


# ── 3. DERIVED COLUMNS ────────────────────────────────────────

# Spending is represented by the invoice amount.
# Negative amounts are retained because they may represent refunds
# or accounting credits.
df["spending"] = df["amount"]

# Extract month and quarter from invoice date
df["month"] = df["invoice_date"].dt.month
df["quarter"] = df["invoice_date"].dt.quarter

# Determine whether an invoice was paid late.
# Missing payment durations cannot be classified as late or on time.
df["late_payment"] = (
    df["days_to_pay"] > df["terms_days"]
)


# ── 4. DESCRIPTIVE SUMMARY ────────────────────────────────────

print("\nDescriptive statistics:")
print(df.describe())

print("\nTotal spending by department:")
print(
    df.groupby("department")["spending"]
    .sum()
    .sort_values(ascending=False)
)

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Which vendors and terms get paid late most often?
# Late means days_to_pay is greater than the allowed payment terms.

# Exclude invoices with missing payment durations because
# their payment status cannot be determined.
payment_df = df.dropna(subset=["days_to_pay"]).copy()

# Calculate late payments and late-payment percentages by vendor
vendor_late = (
    payment_df.groupby("vendor")
    .agg(
        total_invoices=("late_payment", "count"),
        late_invoices=("late_payment", "sum")
    )
)

vendor_late["late_rate"] = (
    vendor_late["late_invoices"] /
    vendor_late["total_invoices"] * 100
)

vendor_late = vendor_late.sort_values(
    "late_rate", ascending=False
)

print("\nLate payments by vendor:")
print(vendor_late)

# Calculate late payments and percentages by payment terms
terms_late = (
    payment_df.groupby("payment_terms")
    .agg(
        total_invoices=("late_payment", "count"),
        late_invoices=("late_payment", "sum")
    )
)

terms_late["late_rate"] = (
    terms_late["late_invoices"] /
    terms_late["total_invoices"] * 100
)

print("\nLate payments by payment terms:")
print(terms_late.sort_values("late_rate", ascending=False))

# Chart 1A: Vendors with the highest late-payment rates
top_vendors = vendor_late.head(10).reset_index()

plt.figure(figsize=(12, 6))
sns.barplot(
    data=top_vendors,
    x="late_rate",
    y="vendor"
)

plt.title("Top 10 Vendors by Late Payment Rate")
plt.xlabel("Late Payment Rate (%)")
plt.ylabel("Vendor")
plt.tight_layout()
plt.savefig("data/vendor_late_payments.png")
plt.show()
plt.savefig("charts/department_categories.png", dpi=300)

# Chart 1B: Late-payment rate by payment terms
terms_chart = terms_late.reset_index()

plt.figure(figsize=(8, 5))
sns.barplot(
    data=terms_chart,
    x="payment_terms",
    y="late_rate"
)

plt.title("Late Payment Rate by Payment Terms")
plt.xlabel("Payment Terms")
plt.ylabel("Late Payment Rate (%)")
plt.tight_layout()
plt.savefig("data/terms_late_payments.png")
plt.show()
plt.savefig("charts/department_categories.png", dpi=300)

#The Suncoast Travel group has the highest late payment rate, with an approximate 67% rate of having a late payment.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Which departments spend the most, and on what?

# Calculate spending by department and expense category
department_category = (
    df.pivot_table(
        index="department",
        columns="expense_category",
        values="spending",
        aggfunc="sum",
        fill_value=0
    )
)

print("\nDepartment spending by expense category:")
print(department_category)

# CHART 2: Department spending by expense category
department_category.plot(
    kind="bar",
    stacked=True,
    figsize=(13, 7)
)

plt.title("Department Spending by Expense Category")
plt.xlabel("Department")
plt.ylabel("Total Spending ($)")
plt.xticks(rotation=30, ha="right")
plt.legend(
    title="Expense Category",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.tight_layout()
plt.savefig("data/department_categories.png")
plt.show()
plt.close()
plt.savefig("charts/department_categories.png", dpi=300)

#The information technology department spends the most at approximately $4.7 million, and most of their spending comes from spending on software, with spending close to $3.0 million in software.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Does spending jump at the start or end of the year?

# Calculate monthly spending
monthly_spending = (
    df.groupby("month")["spending"]
    .sum()
    .reindex(range(1, 13), fill_value=0)
)

print("\nMonthly spending:")
print(monthly_spending)

# Compare spending by quarter
quarter_spending = df.groupby("quarter")["spending"].sum()

print("\nSpending by quarter:")
print(quarter_spending)

# CHART 3: Monthly spending throughout the year
plt.figure(figsize=(11, 6))

plt.bar(monthly_spending.index, monthly_spending.values)

plt.title("Monthly Spending Throughout 2025")
plt.xlabel("Month")
plt.ylabel("Total Spending ($)")

plt.xticks(
    range(1, 13),
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
)

plt.tight_layout()
plt.savefig("data/monthly_spending.png")
plt.show()
plt.close()
plt.savefig("charts/monthly_spending.png", dpi=300)

#The spending starts to rise during december with it reaching close to $2.3 million and carries it out into the month of january, when it reaches close to $2.7 million in spending.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────

df.to_csv("data/Clean_data.csv", index=False)

print("\nCapstone complete.")
print("Clean data saved to Data/Clean_data.csv")
print("Charts saved in the data folder.")
