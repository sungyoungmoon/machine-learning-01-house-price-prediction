"""
STEP 1: Look at the data before doing anything.

Goal: understand what we have. Good ML always starts here.

Run:  python step1_look_at_data.py
"""
from sklearn.datasets import fetch_california_housing

# 1. Load the data.
#    The first time, it downloads a small file (about 400 KB). After that it's saved on your Mac.
data = fetch_california_housing(as_frame=True)
df = data.frame  # "df" = a table, like an Excel sheet

# 2. How big is the table?
print("=" * 60)
print(f"Rows: {len(df):,}   (each row = one neighborhood in California, 1990)")
print(f"Columns: {len(df.columns)}")
print("=" * 60)

# 3. What do the columns mean?
meanings = {
    "MedInc":      "typical income in the area (in $10,000s)",
    "HouseAge":    "typical age of the houses (years)",
    "AveRooms":    "average rooms per home",
    "AveBedrms":   "average bedrooms per home",
    "Population":  "how many people live in the area",
    "AveOccup":    "average people per home",
    "Latitude":    "location: north / south",
    "Longitude":   "location: east / west",
    "MedHouseVal": "typical HOUSE PRICE (in $100,000s)  <-- what we want to predict",
}
print("\nWhat each column means:")
for col, meaning in meanings.items():
    print(f"  {col:<12} {meaning}")

# 4. Show the first 5 rows.
print("\nFirst 5 rows:")
print(df.head().round(2).to_string())

# 5. Basic numbers: smallest, average, biggest for each column.
print("\nSmallest / average / biggest:")
print(df.describe().loc[["min", "mean", "max"]].round(2).to_string())

# 6. Which column moves together with the price the most?
#    "Correlation" = how much two columns go up and down together.
#    +1 = always together, 0 = no link, -1 = opposite directions.
print("\nWhich columns are linked to the price? (correlation)")
corr = df.corr()["MedHouseVal"].drop("MedHouseVal").sort_values(ascending=False)
for col, value in corr.items():
    bar = "#" * int(abs(value) * 40)
    print(f"  {col:<12} {value:+.2f}  {bar}")

print("\nWhat to notice:")
print("  - Income (MedInc) is linked to price the most. Makes sense!")
print("  - Prices stop at 5.0 ($500,000). The data was capped. Real data is often messy like this.")
