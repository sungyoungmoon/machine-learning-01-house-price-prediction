"""
STEP 2: Train your first model.

Goal: learn the 3 most important ideas in machine learning:
  1. Split the data: TRAIN (to learn from) and TEST (to grade with).
  2. Always compare with a BASELINE (a dumb guess). Your model must beat it.
  3. Measure the error with a number.

Words you'll see:
  model   = a math recipe that takes clues and makes a guess.
  train   = let the model look at examples and learn from them.
  predict = ask the trained model to make a guess.

Run:  python step2_first_model.py
"""

# Borrow ready-made tools (so we don't write them ourselves):
from sklearn.datasets import fetch_california_housing   # the house data
from sklearn.linear_model import LinearRegression       # our first model
from sklearn.metrics import mean_absolute_error         # measures "how wrong"
from sklearn.model_selection import train_test_split    # splits data in two

# Load the table of houses (same as step 1).
data = fetch_california_housing(as_frame=True)
df = data.frame

# ---------------------------------------------------------------
# Split the table into CLUES and ANSWER.
#   X = the clues (income, rooms, location...). Capital X is a habit in ML.
#   y = the answer we want to guess (the price).
# ---------------------------------------------------------------
# .drop(columns=...) = take the table, but WITHOUT the price column.
# We must hide the price from the clues, or the model would just "copy the answer".
X = df.drop(columns="MedHouseVal")

# Take ONLY the price column.
y = df["MedHouseVal"]

# ---------------------------------------------------------------
# IDEA 1: Split into TRAIN and TEST.
#   The model learns ONLY from train (80%).
#   We grade it ONLY on test (20%), houses it has never seen.
#   Like a student: you can't grade them with the same questions they studied.
#   random_state=42 makes the split the same every time you run it.
#   (42 is just a random number people like to use. Any number works.)
# ---------------------------------------------------------------
# test_size=0.2 means "put 20% in test".
# We get back 4 pieces:
#   X_train, y_train = clues + answers for STUDYING
#   X_test,  y_test  = clues + answers for the EXAM
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train rows: {len(X_train):,}   Test rows: {len(X_test):,}\n")


# A "function" = a small reusable helper. "def" means "define a function".
# We give it a number, it gives back nice text.
def dollars(value_in_100k):
    """Prices are stored in $100,000s. Turn them into normal dollars."""
    # Example: 2.5  ->  2.5 * 100,000 = 250,000  ->  "$250,000"
    # ":,.0f" = add commas, and show 0 numbers after the dot.
    return f"${value_in_100k * 100_000:,.0f}"


# ---------------------------------------------------------------
# IDEA 2: The BASELINE. The dumbest possible guess:
#   "Every house costs the average price."
#   If your model can't beat this, it learned nothing.
# ---------------------------------------------------------------
# .mean() = the average. We use ONLY train prices (the exam must stay secret).
average_price = y_train.mean()

# [average_price] * len(y_test) = a list with the SAME guess repeated
# once for every test house. Like: [2.07, 2.07, 2.07, ...]
#
# mean_absolute_error(true answers, guesses):
#   1. For each house: how far off is the guess? (ignore the minus sign)
#   2. Take the average of all those "how far off" numbers.
#   Example: true 3, guess 2 -> off by 1.  true 1, guess 2 -> off by 1.  average = 1.
baseline_error = mean_absolute_error(y_test, [average_price] * len(y_test))
print(f"BASELINE (always guess the average, {dollars(average_price)}):")
print(f"  off by {dollars(baseline_error)} on average\n")

# ---------------------------------------------------------------
# The real model: Linear Regression.
#   It finds one "weight" per clue, like the beach example:
#   price = (income x w1) + (rooms x w2) + ... + a starting number
#   A "weight" = how much that clue matters, and in which direction.
#   "Learning" = trying many weights and keeping the ones with the smallest error.
# ---------------------------------------------------------------
# Make an empty model. It knows nothing yet.
model = LinearRegression()

# .fit(clues, answers) = "here are examples, learn from them".
# After this line, the model has found its weights.
model.fit(X_train, y_train)  # <-- THE LEARNING HAPPENS HERE

# ---------------------------------------------------------------
# IDEA 3: Measure the error on the TEST data.
#   "Mean absolute error" = on average, how far off is the guess?
# ---------------------------------------------------------------
# .predict(clues) = "now guess the price for these houses".
# We give it ONLY the clues of the test houses. It never sees their true prices.
predictions = model.predict(X_test)

# Compare the true test prices with the model's guesses.
model_error = mean_absolute_error(y_test, predictions)
print("LINEAR REGRESSION:")
print(f"  off by {dollars(model_error)} on average")

# How much better than the baseline? Example: baseline off by 100, model off by 60
#   -> 1 - 60/100 = 0.40 -> "40% better".  ":.0%" shows 0.40 as "40%".
print(f"  that's {(1 - model_error / baseline_error):.0%} better than the baseline\n")

# ---------------------------------------------------------------
# What weights did it learn? (how much each clue pushes the price up or down)
# ---------------------------------------------------------------
print("Weights the model learned (per 1 unit of each clue):")

# model.coef_ = the list of weights the model learned (one per clue).
# zip(...)    = pair each column name with its weight: ("MedInc", 0.45), ...
# sorted(..., key=lambda p: -abs(p[1]))
#             = sort by the SIZE of the weight, biggest first.
#               p[1] is the weight. The minus sign makes it biggest-first.
#               "lambda" = a tiny one-line function with no name.
for col, w in sorted(zip(X.columns, model.coef_), key=lambda p: -abs(p[1])):
    # Plus weight = more of this clue -> higher price.
    # Minus weight = more of this clue -> lower price.
    direction = "pushes price UP" if w > 0 else "pushes price DOWN"
    print(f"  {col:<12} {w:+.3f}   {direction}")
print("  Careful: each column uses different units (income in $10,000s, age in years...).")
print("  So a big weight does NOT always mean 'most important'. Step 4 shows a fairer way.")

# ---------------------------------------------------------------
# Look at 5 real examples: the true price vs. the guess.
#   Numbers like "average error" are useful, but real examples help you trust them.
# ---------------------------------------------------------------
print("\n5 test houses: true price vs. model's guess")

# zip(y_test, predictions) = pair each true price with its guess.
# list(...)[:5]            = keep only the first 5 pairs.
for true, guess in list(zip(y_test, predictions))[:5]:
    # abs(true - guess) = the distance between them, always a plus number.
    # {...:>10} = pad to 10 spaces, lined up on the right (so numbers line up).
    print(f"  true {dollars(true):>10}   guess {dollars(guess):>10}   off by {dollars(abs(true - guess)):>9}")

print("\nWrite this in your score log (README.md):")
print(f"  v1 | Linear regression | off by {dollars(model_error)}")
