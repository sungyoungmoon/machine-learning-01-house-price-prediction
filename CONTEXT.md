# Project 1: Context

A short summary of where this project stands, what the results are, and what was learned.
Read this first when coming back to the project.

## What this project is

- **Goal:** guess the typical house price in a California neighborhood from 8 clues.
- **Data:** California Housing (1990 census), 20,640 neighborhoods, built into scikit-learn.
- **Part of:** a learning path: machine learning → deep learning → fine-tuning. This is project 1 of 6.
- **Style:** all code comments and docs use plain, simple words. Keep it that way.

## Status

| Step | File | Status |
|---|---|---|
| 1 | `step1_look_at_data.py` | ✅ done |
| 2 | `step2_first_model.py` | ✅ done |
| 3 | `step3_overfitting.py` | ✅ done |
| 4 | `step4_better_model.py` | ✅ done |
| 5 | `step5_app.py` (web app) | ✅ done |

**Still to do:**
1. Fill in the score log in `README.md` (v1, v2, v3 are empty; numbers are below).
2. Try at least one experiment from `README.md` ("Try this").
3. Mark project 1 as done in the main `ml-practice/README.md`, then start project 2.

## Results

Error = on average, how far off the guess is, on test houses the model never saw. Lower is better.

| Model | Error | Better than baseline |
|---|---|---|
| Baseline (always guess the average, $207,195) | $90,607 | 0% |
| Linear regression | $53,320 | 41% |
| Decision tree, depth 25 (overfit) | $45,477 | 50% |
| Decision tree, depth 13 (best depth) | $42,560 | 53% |
| **Random forest, 100 trees** | **$32,784** | **64%** |

**Most useful clues (random forest):** income 52.5%, location 17.8% (north/south 8.9% + east/west 8.9%),
people per home 13.8%, house age 5.5%, rooms 4.4%, population 3.1%, bedrooms 3.0%.

## What I learned

**Basics**
- **Model** = a math recipe that learns from examples, then guesses for new cases.
- **Train / test split** = study on 80%, take the exam on the other 20%. Only the exam score counts.
- **Baseline** = the dumbest guess (here: always guess the average). A model must beat it.
  Other baselines: the most common answer, a simple rule, or what people do today.
- **Error (mean absolute error)** = the average distance between the guess and the true answer.

**Overfitting**
- The model memorizes the study data instead of learning the pattern.
- Sign: very low error on study data, much higher error on new data.
- Example: the depth-25 tree was off by $189 on study houses but $45,477 on new houses.

**Decision trees**
- A tree is a chain of yes/no questions, like "Is income more than $50,900?"
- **Nobody writes the questions.** `RandomForestRegressor(...)` only builds an empty machine.
  The questions are created inside `.fit()`.
- How it picks a question: try every clue and every cut point, split the houses in two,
  guess each side's average, and keep the question with the smallest mistake. Then repeat inside each side.
  This is called **greedy** (take the best question now, never go back).
- A trained tree really is if/else code. A tree turned into Python matched the model on all 4,128 test houses.

**Random forests**
- 100 trees, each trained on a random mix of study houses, so each makes different mistakes.
- The final guess = the **average** of all 100 trees, so the mistakes cancel out.
- Each tree alone is very deep (up to 34 questions) and overfits, but the average does not.
- All 100 trees start with an income question (cut near $50,800).
  Top questions: income, then people per home. Location comes a bit deeper.
- Counting questions ≠ importance. Deep questions only sort 2 or 3 houses.
  Feature importance measures how much each question **helped**.
- The forest has about 1 million questions. Saved to a file, it was 249 MB.

**Choosing and using models**
- **No Free Lunch:** no model is best every time. Linear regression wins on straight-line patterns,
  small data, or when you need to explain the result. Test a few and compare on the same test set.
- 4 ways to improve: a better-fitting model, tuning settings, better clues, more data.
- **Train once, use many times:** train (slow), save to a file, then load and predict (fast).
- **Drift:** the world changes (this data is from 1990), so check the error over time and retrain when it grows.

## The app (step 5)

- Run: `streamlit run step5_app.py`, which opens in the browser. Press Ctrl + C in Terminal to stop.
- Sliders: income, house age, rooms per home, people per home, and a city list (coast and inland).
- Shows the model's guess, the lazy guess, and the typical error ($32,784).
- The model trains once when the app starts (`@st.cache_resource`), then every guess is instant.
- Limits: 1990 prices, and it never guesses above $500,000 (the data was capped there).
- Example at $40,000 income: San Francisco $244,355, Santa Monica $247,708, Sacramento $116,921.
  Open question: San Diego comes out low (~$145,000). Why?

## How to run

```bash
cd ~/Desktop/ml-practice
source .venv/bin/activate
cd project1-house-prices
python step1_look_at_data.py     # then steps 2, 3, 4
streamlit run step5_app.py
```
