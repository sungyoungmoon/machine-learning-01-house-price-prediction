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

Moved on to project 2 on 2026-12-09.

**Optional extras, if I come back:**
1. Fill in the score log in `README.md` (v1, v2, v3 are empty; numbers are below).
2. Try an experiment from `README.md` ("Try this").
3. Fix the "small cheat" in step 3: pick the best depth with a **validation set**, not the test set.
4. Cleaning experiment: remove the 992 capped prices, retrain, and compare the error.
5. Put the app online with Streamlit Community Cloud (free, deploys from this GitHub repo).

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

**What an ML engineer does**
1. Understand the problem: what to guess, and what counts as "good".
2. Get the data.
3. Clean the data.
4. Try models and lower the mistake (the core loop).
5. Ship it, so people can use it (like the step 5 app).
6. Watch it and retrain when the mistake grows.
- The data steps often take the most time. A lower mistake isn't the only goal:
  speed, cost, file size and being easy to explain matter too.

**Getting data**
- Most common at a job: the company's own database (asked for with **SQL**).
- Also: public datasets (scikit-learn, Kaggle, Hugging Face), APIs, people labeling data by hand, logs and sensors.

**Cleaning data**
- Usual problems: empty cells, duplicates, impossible values, extreme values,
  wrong formats (price stored as text), the same thing written differently, capped values.
- Golden rule: **look before you clean.** A strange value may be a mistake, or real and important.
- This dataset (checked): 0 empty cells, 0 duplicates, but 992 prices capped at $500,000,
  1,273 house ages capped at 52, 37 areas with more than 10 people per home,
  69 areas with more than 20 rooms per home.

**Splitting data**
- 80/20 is the usual start. Small data: 70/30. Huge data: 98/2 or 99/1.
  The test set just has to be big enough to trust.
- Better: 3 groups. **Train** (study), **validation** (pick settings), **test** (one final grade at the very end).
- Small data: **cross-validation** (5 parts, take turns being the test, average the scores).
- Data over time: train on the past, test on the future, and don't shuffle.
- Same person many times: keep each person entirely in train or entirely in test.
- Rare answers (like fraud): **stratify**, so each group keeps the same share.

## The app (step 5)

- Run: `streamlit run step5_app.py`, which opens in the browser. Press Ctrl + C in Terminal to stop.
- Sliders: income, house age, rooms per home, people per home, and a city list (coast and inland).
- Shows the model's guess, the lazy guess, and the typical error ($32,784).
- The model trains once when the app starts (`@st.cache_resource`), then every guess is instant.
- Limits: 1990 prices, and it never guesses above $500,000 (the data was capped there).
- The code is on GitHub, but it isn't a live website yet. `localhost:8501` only works on this Mac.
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
