"""
STEP 4: Build a better model and compare everything.

Goal: a "random forest" = many decision trees that each learn a bit differently,
then VOTE (average their guesses). One tree can overfit; a crowd of trees
cancels out each other's mistakes.

This step also shows the habit from evaluation: one score table, all versions.

Run:  python step4_better_model.py   (takes about 10-30 seconds)
"""
import time

from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

data = fetch_california_housing(as_frame=True)
df = data.frame
X = df.drop(columns="MedHouseVal")
y = df["MedHouseVal"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

results = []  # (name, error in dollars, seconds)


def score(name, model):
    start = time.time()
    model.fit(X_train, y_train)
    seconds = time.time() - start
    error = mean_absolute_error(y_test, model.predict(X_test)) * 100_000
    results.append((name, error, seconds))
    return model


# The baseline again: always guess the average.
baseline = mean_absolute_error(y_test, [y_train.mean()] * len(y_test)) * 100_000
results.append(("Baseline (guess the average)", baseline, 0.0))

score("Linear regression", LinearRegression())
score("Decision tree, depth 25 (overfit)", DecisionTreeRegressor(max_depth=25, random_state=42))
score("Decision tree, depth 13 (best from step 3)", DecisionTreeRegressor(max_depth=13, random_state=42))

# n_estimators = how many trees in the forest. n_jobs=-1 = use all CPU cores.
forest = score(
    "Random forest (100 trees)",
    RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
)

# ---------------------------------------------------------------
# The score table. Lower error = better.
# ---------------------------------------------------------------
print("\nSCORE TABLE (error on test houses, lower is better)")
print("-" * 70)
for name, error, seconds in results:
    better = 1 - error / baseline
    print(f"  {name:<42} ${error:>8,.0f}   {better:>4.0%} better   {seconds:5.1f}s")
print("-" * 70)

# ---------------------------------------------------------------
# What did the forest think was important?
# ---------------------------------------------------------------
print("\nWhat the forest found most useful for guessing the price:")
pairs = sorted(zip(X.columns, forest.feature_importances_), key=lambda p: -p[1])
for col, importance in pairs:
    bar = "#" * int(importance * 60)
    print(f"  {col:<12} {importance:5.1%}  {bar}")

print("\nWhat to notice:")
print("  - Every real model beats the baseline. Good.")
print("  - The overfit tree is WORSE than the tuned tree, even though it's 'more powerful'.")
print("  - The forest wins: many trees voting = fewer mistakes.")
print("  - Better models often cost more time. That's a real trade-off at work.")
