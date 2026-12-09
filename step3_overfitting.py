"""
STEP 3: See OVERFITTING with your own eyes.

Goal: understand the #1 interview question in ML:
  "What is overfitting?"

Overfitting = the model MEMORIZES the training data instead of LEARNING the pattern.
  It looks perfect on data it studied, but does badly on new data.

We use a "decision tree": a chain of yes/no questions, like
  "Is income > 5?  Yes -> Is it near the coast?  Yes -> guess $350,000"
The "depth" = how many questions in a row it can ask.
  Small depth = too simple.  Huge depth = it memorizes every single house.

Run:  python step3_overfitting.py
Then open:  overfitting.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save the chart as a picture file (no pop-up window)
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

data = fetch_california_housing(as_frame=True)
df = data.frame
X = df.drop(columns="MedHouseVal")
y = df["MedHouseVal"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

depths = list(range(1, 26))
train_errors = []
test_errors = []

print("depth | error on TRAIN (studied) | error on TEST (new houses)")
print("-" * 62)
for depth in depths:
    tree = DecisionTreeRegressor(max_depth=depth, random_state=42)
    tree.fit(X_train, y_train)

    # Grade it twice: on the houses it studied, and on new houses.
    train_err = mean_absolute_error(y_train, tree.predict(X_train)) * 100_000
    test_err = mean_absolute_error(y_test, tree.predict(X_test)) * 100_000
    train_errors.append(train_err)
    test_errors.append(test_err)
    print(f"  {depth:>3} |        ${train_err:>9,.0f}        |        ${test_err:>9,.0f}")

best_depth = depths[test_errors.index(min(test_errors))]
print("-" * 62)
print(f"Best depth on NEW houses: {best_depth}  (off by ${min(test_errors):,.0f})")
print(f"At depth 25: TRAIN error ${train_errors[-1]:,.0f} looks amazing...")
print(f"             but TEST error is ${test_errors[-1]:,.0f}. That gap = OVERFITTING.")

# Draw the classic overfitting chart.
plt.figure(figsize=(9, 5))
plt.plot(depths, train_errors, marker="o", label="Train error (houses it studied)")
plt.plot(depths, test_errors, marker="o", label="Test error (new houses)")
plt.axvline(best_depth, linestyle="--", color="gray")
plt.text(best_depth + 0.3, max(test_errors) * 0.95, f"best depth = {best_depth}", color="gray")
plt.xlabel("Tree depth (how complex the model is)")
plt.ylabel("Average error in dollars")
plt.title("Overfitting: train error keeps falling, test error stops improving")
plt.legend()
plt.grid(alpha=0.3)
out = Path(__file__).parent / "overfitting.png"
plt.savefig(out, dpi=120, bbox_inches="tight")
print(f"\nChart saved: {out}")

print("\nWhat to notice in the chart:")
print("  - LEFT side: both errors high  = UNDERFITTING (too simple)")
print("  - MIDDLE: test error lowest    = just right")
print("  - RIGHT side: big gap          = OVERFITTING (memorizing)")
