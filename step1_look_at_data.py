"""
STEP 1: Look at the data before doing anything.

Goal: understand what we have. Good ML always starts here.
  If you don't know your data, you can't know if your model makes sense.

Run:  python step1_look_at_data.py
"""

# "import" = borrow a ready-made tool, so we don't have to write it ourselves.
# This tool gives us a free, famous dataset about California houses.
from sklearn.datasets import fetch_california_housing

# ---------------------------------------------------------------
# 1. Load the data.
#    The first time, it downloads a small file (about 400 KB).
#    After that it's saved on your Mac, so it loads fast.
# ---------------------------------------------------------------
# as_frame=True means "give it to me as a table" (easier to read).
data = fetch_california_housing(as_frame=True)

# "df" is short for "data frame". A data frame = a table, like an Excel sheet.
# Rows go down (one row = one neighborhood). Columns go across (one column = one fact).
df = data.frame

# ---------------------------------------------------------------
# 2. How big is the table?
# ---------------------------------------------------------------
# "=" * 60 makes a line of 60 "=" signs. It's just decoration.
print("=" * 60)

# len(df) = how many rows.  The ":," part adds commas: 20640 -> 20,640.
# The f"..." is an "f-string": anything inside { } gets replaced by its value.
print(f"Rows: {len(df):,}   (each row = one neighborhood in California, 1990)")

# df.columns = the list of column names.  len(...) counts them.
print(f"Columns: {len(df.columns)}")
print("=" * 60)

# ---------------------------------------------------------------
# 3. What do the columns mean?
#    The names are short and hard to guess, so we write them out.
# ---------------------------------------------------------------
# A "dictionary" { } stores pairs: a name -> its meaning.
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
# Note: "Med" = median = the middle value. "Ave" = average.
# So MedHouseVal = 2.5 means the typical house costs $250,000.

print("\nWhat each column means:")  # "\n" = start a new line (adds an empty line)

# A "for" loop repeats the same job for each item in a list.
# .items() gives us each pair: the column name AND its meaning.
for col, meaning in meanings.items():
    # {col:<12} = print the name, padded to 12 spaces, lined up on the left.
    # This makes the meanings line up in a neat column.
    print(f"  {col:<12} {meaning}")

# ---------------------------------------------------------------
# 4. Show the first 5 rows.
#    Looking at real rows helps you "feel" the data.
# ---------------------------------------------------------------
print("\nFirst 5 rows:")
# .head()       = take the first 5 rows
# .round(2)     = keep only 2 numbers after the dot (3.14159 -> 3.14)
# .to_string()  = turn the table into text so we can print all of it
print(df.head().round(2).to_string())

# ---------------------------------------------------------------
# 5. Basic numbers: smallest, average, biggest for each column.
#    This helps you spot strange values (too big, too small, cut off).
# ---------------------------------------------------------------
print("\nSmallest / average / biggest:")
# .describe() = a quick summary of every column (count, mean, min, max, ...)
# .loc[[...]] = keep only the rows we ask for: min, mean, max
print(df.describe().loc[["min", "mean", "max"]].round(2).to_string())

# ---------------------------------------------------------------
# 6. Which column moves together with the price the most?
#    "Correlation" = how much two columns go up and down together.
#      +1 = always together  (one goes up, the other goes up)
#       0 = no link at all
#      -1 = opposite         (one goes up, the other goes down)
# ---------------------------------------------------------------
print("\nWhich columns are linked to the price? (correlation)")

# df.corr()            = correlation of every column with every other column
# ["MedHouseVal"]      = we only care about the link with the PRICE column
# .drop("MedHouseVal") = remove the price itself (price vs price is always +1, useless)
# .sort_values(...)    = sort from biggest to smallest
corr = df.corr()["MedHouseVal"].drop("MedHouseVal").sort_values(ascending=False)

for col, value in corr.items():
    # Draw a simple text bar: a bigger link = a longer bar of "#".
    # abs() = remove the minus sign, so -0.5 and +0.5 get the same length bar.
    # int() = round down to a whole number (you can't print 12.7 "#" signs).
    bar = "#" * int(abs(value) * 40)
    # {value:+.2f} = always show the + or - sign, with 2 numbers after the dot.
    print(f"  {col:<12} {value:+.2f}  {bar}")

print("\nWhat to notice:")
print("  - Income (MedInc) is linked to price the most. Makes sense!")
print("  - Prices stop at 5.0 ($500,000). The data was capped. Real data is often messy like this.")
