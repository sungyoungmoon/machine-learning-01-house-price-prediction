"""
STEP 2: Train your first model.

Goal: learn the 3 most important ideas in machine learning:
  1. Split the data: TRAIN (to learn from) and TEST (to grade with).
  2. Always compare with a BASELINE (a dumb guess). Your model must beat it.
  3. Measure the error with a number.

Run:  python step2_first_model.py
"""
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

data = fetch_california_housing(as_frame=True)
df = data.frame

# X = the clues (income, rooms, location...).  y = the answer (price).
X = df.drop(columns="MedHouseVal")
y = df["MedHouseVal"]

# ---------------------------------------------------------------
# IDEA 1: Split into TRAIN and TEST.
#   The model learns ONLY from train (80%).
#   We grade it ONLY on test (20%), houses it has never seen.
#   Like a student: you can't grade them with the same questions they studied.
#   random_state=42 makes the split the same every time you run it.
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train rows: {len(X_train):,}   Test rows: {len(X_test):,}\n")


def dollars(value_in_100k):
    """Prices are stored in $100,000s. Turn them into normal dollars."""
    return f"${value_in_100k * 100_000:,.0f}"


# ---------------------------------------------------------------
# IDEA 2: The BASELINE. The dumbest possible guess:
#   "Every house costs the average price."
#   If your model can't beat this, it learned nothing.
# ---------------------------------------------------------------
average_price = y_train.mean()
baseline_error = mean_absolute_error(y_test, [average_price] * len(y_test))
print(f"BASELINE (always guess the average, {dollars(average_price)}):")
print(f"  off by {dollars(baseline_error)} on average\n")

# ---------------------------------------------------------------
# The real model: Linear Regression.
#   It finds one "weight" per clue, like the beach example:
#   price = (income x w1) + (rooms x w2) + ... + a starting number
# ---------------------------------------------------------------
model = LinearRegression()
model.fit(X_train, y_train)  # <-- THE LEARNING HAPPENS HERE

# ---------------------------------------------------------------
# IDEA 3: Measure the error on the TEST data.
#   "Mean absolute error" = on average, how far off is the guess?
# ---------------------------------------------------------------
predictions = model.predict(X_test)
model_error = mean_absolute_error(y_test, predictions)
print("LINEAR REGRESSION:")
print(f"  off by {dollars(model_error)} on average")
print(f"  that's {(1 - model_error / baseline_error):.0%} better than the baseline\n")

# What weights did it learn? (how much each clue pushes the price up or down)
print("Weights the model learned (per 1 unit of each clue):")
for col, w in sorted(zip(X.columns, model.coef_), key=lambda p: -abs(p[1])):
    direction = "pushes price UP" if w > 0 else "pushes price DOWN"
    print(f"  {col:<12} {w:+.3f}   {direction}")
print("  Careful: each column uses different units (income in $10,000s, age in years...).")
print("  So a big weight does NOT always mean 'most important'. Step 4 shows a fairer way.")

# Look at 5 real examples: the true price vs. the guess.
print("\n5 test houses: true price vs. model's guess")
for true, guess in list(zip(y_test, predictions))[:5]:
    print(f"  true {dollars(true):>10}   guess {dollars(guess):>10}   off by {dollars(abs(true - guess)):>9}")

print("\nWrite this in your score log (README.md):")
print(f"  v1 | Linear regression | off by {dollars(model_error)}")
