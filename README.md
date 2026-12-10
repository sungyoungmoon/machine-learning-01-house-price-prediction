# Project 1: Predict House Prices (Classic Machine Learning)

First project in my hands-on ML path: **machine learning → deep learning → fine-tuning**.

**Goal:** guess the typical house price in a California neighborhood from clues like income, house age and location.
**Data:** [California Housing](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset), 20,640 neighborhoods (1990 census), built into scikit-learn.
**Tools:** Python, scikit-learn, pandas, matplotlib.

## What I learn

| Step | File | Idea |
|---|---|---|
| 1 | `step1_look_at_data.py` | Always look at the data first |
| 2 | `step2_first_model.py` | Train vs. test split, baseline, measuring error |
| 3 | `step3_overfitting.py` | **Overfitting**, shown with a chart |
| 4 | `step4_better_model.py` | Random forest, comparing models in one table |
| 5 | `step5_app.py` | Ship it: a web app where you move sliders and the model guesses a price |

![Overfitting chart: train error keeps falling, test error stops improving](overfitting.png)

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python step1_look_at_data.py     # then step 2, 3, 4
streamlit run step5_app.py       # the app: opens in your browser, Ctrl + C to stop
```

## Score log

Lower error = better. Error = how far off the guess is, on average, for houses the model never saw.

| Version | Model | Error (test houses) | Notes |
|---|---|---|---|
| v0 | Baseline: always guess the average | $90,607 | The number to beat |
| v1 | Linear regression | | |
| v2 | Decision tree (best depth) | | |
| v3 | Random forest | | |
| | *experiments below* | | |

## Try this (after step 4)

1. **Remove the location.** In step 2, change the `X = ...` line to
   `X = df.drop(columns=["MedHouseVal", "Latitude", "Longitude"])`.
   Does the error go up or down? Why?
2. **More or fewer trees.** In step 4, change `n_estimators=100` to `10`, then `300`.
   Write down the error and the time. Is more always worth it?
3. **Thinking question.** In step 3 we picked the best depth by looking at the TEST score.
   That's a small cheat. Why?
   *(Hint: the test should be a surprise exam. The fix is a third split called a
   "validation set".)*

## Done when I can explain, in 2 sentences each

- What is overfitting? How do you spot it?
- Why split data into train and test?
- What is a baseline, and why do you need one?
- Why does a random forest usually beat a single tree?
