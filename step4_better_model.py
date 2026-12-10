"""
STEP 4: Build a better model and compare everything.

Goal: a "random forest" = many decision trees that each learn a bit differently,
then VOTE (average their guesses). One tree can overfit; a crowd of trees
cancels out each other's mistakes.
  Like asking 100 people to guess a price: some guess too high, some too low,
  but the average is usually close.

This step also shows the habit from evaluation: one score table, all versions.

Run:  python step4_better_model.py   (takes about 10-30 seconds)
"""
import time   # a clock, so we can measure how long each model takes

from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor   # many trees voting together
from sklearn.linear_model import LinearRegression    # from step 2
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor       # from step 3

# Same setup as before: load data, split clues (X) and answer (y), split train/test.
# Using the SAME split (random_state=42) in every step makes the scores fair to compare.
data = fetch_california_housing(as_frame=True)
df = data.frame
X = df.drop(columns="MedHouseVal")
y = df["MedHouseVal"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# An empty list. Each model will add one row: (name, error in dollars, seconds)
# Things in ( ) like this are called a "tuple" = a small group of values kept together.
results = []


# A helper function so we don't repeat the same 5 lines for every model.
# It trains the model, grades it, saves the result, and gives the model back.
def score(name, model):
    start = time.time()                  # note the time BEFORE training
    model.fit(X_train, y_train)          # learn from the train houses
    seconds = time.time() - start        # time AFTER minus BEFORE = how long it took
    # Grade on the test houses, and turn it into normal dollars.
    error = mean_absolute_error(y_test, model.predict(X_test)) * 100_000
    results.append((name, error, seconds))   # add one row to our score table
    return model                         # give the trained model back (we use it later)


# The baseline again: always guess the average. (Training takes 0 seconds.)
baseline = mean_absolute_error(y_test, [y_train.mean()] * len(y_test)) * 100_000
results.append(("Baseline (guess the average)", baseline, 0.0))

# Train and grade each model. Each call adds one row to "results".
score("Linear regression", LinearRegression())
score("Decision tree, depth 25 (overfit)", DecisionTreeRegressor(max_depth=25, random_state=42))
score("Decision tree, depth 13 (best from step 3)", DecisionTreeRegressor(max_depth=13, random_state=42))

# n_estimators = how many trees in the forest.
# n_jobs=-1    = use all CPU cores (your Mac's "brains") at the same time, so it's faster.
# We keep the trained forest in a variable, because we look inside it below.
forest = score(
    "Random forest (100 trees)",
    RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
)

# ---------------------------------------------------------------
# The score table. Lower error = better.
# ---------------------------------------------------------------
print("\nSCORE TABLE (error on test houses, lower is better)")
print("-" * 70)

# Each row in "results" has 3 parts. We unpack them into 3 names.
for name, error, seconds in results:
    # How much better than the baseline (0% for the baseline itself).
    better = 1 - error / baseline
    # {name:<42} = pad the name to 42 spaces so the numbers line up.
    print(f"  {name:<42} ${error:>8,.0f}   {better:>4.0%} better   {seconds:5.1f}s")
print("-" * 70)

# ---------------------------------------------------------------
# What did the forest think was important?
#   "Feature importance" = how much each clue helped the trees make good guesses.
#   (A "feature" is just another word for a clue / column.)
#   All the importances add up to 100%.
#   This is fairer than the weights in step 2, because units don't matter here.
# ---------------------------------------------------------------
print("\nWhat the forest found most useful for guessing the price:")

# Pair each column name with its importance, then sort biggest first.
pairs = sorted(zip(X.columns, forest.feature_importances_), key=lambda p: -p[1])
for col, importance in pairs:
    bar = "#" * int(importance * 60)   # a longer bar = more important
    # ":5.1%" shows 0.523 as " 52.3%"
    print(f"  {col:<12} {importance:5.1%}  {bar}")

print("\nWhat to notice:")
print("  - Every real model beats the baseline. Good.")
print("  - The overfit tree is WORSE than the tuned tree, even though it's 'more powerful'.")
print("  - The forest wins: many trees voting = fewer mistakes.")
print("  - Better models often cost more time. That's a real trade-off at work.")
