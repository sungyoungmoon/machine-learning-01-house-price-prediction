"""
STEP 3: See OVERFITTING with your own eyes.

Goal: understand the #1 interview question in ML:
  "What is overfitting?"

Overfitting = the model MEMORIZES the training data instead of LEARNING the pattern.
  It looks perfect on data it studied, but does badly on new data.
  Like a student who memorizes old exam answers, then fails a new exam.

We use a "decision tree": a chain of yes/no questions, like
  "Is income > 5?  Yes -> Is it near the coast?  Yes -> guess $350,000"
The "depth" = how many questions in a row it can ask.
  Small depth = too simple.  Huge depth = it memorizes every single house.

Plan: build 25 trees (depth 1, 2, 3, ... 25), grade each one, and draw a chart.

Run:  python step3_overfitting.py
Then open:  overfitting.png
"""
# Path = a tool for working with file and folder locations.
from pathlib import Path

# matplotlib = the most common tool for drawing charts in Python.
import matplotlib

matplotlib.use("Agg")  # save the chart as a picture file (no pop-up window)
import matplotlib.pyplot as plt   # "plt" is the usual short name for it

from sklearn.datasets import fetch_california_housing
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor   # the yes/no question model

# Same setup as step 2: load the data, split into clues (X) and answer (y),
# then split into TRAIN (to study) and TEST (the exam).
data = fetch_california_housing(as_frame=True)
df = data.frame
X = df.drop(columns="MedHouseVal")
y = df["MedHouseVal"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# range(1, 26) = the numbers 1, 2, 3, ... 25 (it stops BEFORE 26).
# list(...) turns it into a normal list: [1, 2, 3, ..., 25].
depths = list(range(1, 26))

# Two empty lists. We'll fill them inside the loop below, one number per tree.
train_errors = []   # error on the houses it studied
test_errors = []    # error on new houses (the one that really matters)

print("depth | error on TRAIN (studied) | error on TEST (new houses)")
print("-" * 62)

# Loop: do the same job 25 times, once for each depth.
for depth in depths:
    # Make a tree that can ask at most "depth" questions in a row.
    # random_state=42 = make the result the same every run.
    tree = DecisionTreeRegressor(max_depth=depth, random_state=42)

    # Let it learn from the train houses.
    tree.fit(X_train, y_train)

    # Grade it twice: on the houses it studied, and on new houses.
    # "* 100_000" turns prices from $100,000s into normal dollars.
    # (The "_" in 100_000 is just to make it easy to read. Python ignores it.)
    train_err = mean_absolute_error(y_train, tree.predict(X_train)) * 100_000
    test_err = mean_absolute_error(y_test, tree.predict(X_test)) * 100_000

    # .append(...) = add this number to the end of the list.
    train_errors.append(train_err)
    test_errors.append(test_err)
    print(f"  {depth:>3} |        ${train_err:>9,.0f}        |        ${test_err:>9,.0f}")

# ---------------------------------------------------------------
# Find the best depth = the one with the SMALLEST test error.
# ---------------------------------------------------------------
# min(test_errors)           = the smallest error in the list
# test_errors.index(...)     = WHERE it is in the list (its position: 0, 1, 2...)
# depths[...]                = the depth at that same position
best_depth = depths[test_errors.index(min(test_errors))]
print("-" * 62)
print(f"Best depth on NEW houses: {best_depth}  (off by ${min(test_errors):,.0f})")

# [-1] = the LAST item in a list (here: the depth-25 tree).
print(f"At depth 25: TRAIN error ${train_errors[-1]:,.0f} looks amazing...")
print(f"             but TEST error is ${test_errors[-1]:,.0f}. That gap = OVERFITTING.")

# ---------------------------------------------------------------
# Draw the classic overfitting chart.
# ---------------------------------------------------------------
# Make an empty picture, 9 wide and 5 tall (in inches).
plt.figure(figsize=(9, 5))

# Draw 2 lines. Across (x) = depth. Up (y) = error.
# marker="o" puts a dot on each point.  label = the name shown in the legend.
plt.plot(depths, train_errors, marker="o", label="Train error (houses it studied)")
plt.plot(depths, test_errors, marker="o", label="Test error (new houses)")

# A gray dashed up-and-down line at the best depth.
plt.axvline(best_depth, linestyle="--", color="gray")

# Write a small label next to that line.
# (best_depth + 0.3 moves it a bit to the right; * 0.95 puts it near the top.)
plt.text(best_depth + 0.3, max(test_errors) * 0.95, f"best depth = {best_depth}", color="gray")

# Name the axes and the chart.
plt.xlabel("Tree depth (how complex the model is)")
plt.ylabel("Average error in dollars")
plt.title("Overfitting: train error keeps falling, test error stops improving")

plt.legend()          # the little box that says which line is which
plt.grid(alpha=0.3)   # light background grid (alpha = how see-through: 0 to 1)

# Save the picture in the SAME folder as this script.
# Path(__file__).parent = "the folder this file is in".
# The "/" joins the folder and the file name together.
out = Path(__file__).parent / "overfitting.png"
plt.savefig(out, dpi=120, bbox_inches="tight")   # dpi = sharpness; "tight" = trim empty edges
print(f"\nChart saved: {out}")

print("\nWhat to notice in the chart:")
print("  - LEFT side: both errors high  = UNDERFITTING (too simple)")
print("  - MIDDLE: test error lowest    = just right")
print("  - RIGHT side: big gap          = OVERFITTING (memorizing)")
