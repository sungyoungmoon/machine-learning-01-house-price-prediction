"""
STEP 5: Turn your model into an app.

Goal: put the random forest from step 4 into a small web page.
  You move sliders, the model guesses a house price right away.

This is what ML engineers do after a model works: they SHIP it,
so people (not just programmers) can use it.

"Streamlit" = a free tool that turns a Python script into a web page.
  No web design needed. Each st.something(...) line adds one thing to the page.

Run:  streamlit run step5_app.py
  It opens in your browser. To stop it, go back to Terminal and press Ctrl + C.
"""
import pandas as pd
import streamlit as st   # "st" is the usual short name for Streamlit
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

# The name and icon shown on the browser tab.
st.set_page_config(page_title="House Price Guesser", page_icon="🏠")


# ---------------------------------------------------------------
# PART 1: Train the model ONCE.
#   Streamlit re-runs this whole file every time you move a slider.
#   Training takes a few seconds, so we don't want to train every time.
#   @st.cache_resource = "run this only the first time, then remember the result".
#   So: train once (slow), then every guess is instant (fast).
# ---------------------------------------------------------------
@st.cache_resource
def train_model():
    # Same setup as steps 2-4: load data, clues (X) and answer (y), train/test split.
    df = fetch_california_housing(as_frame=True).frame
    X = df.drop(columns="MedHouseVal")
    y = df["MedHouseVal"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # The winner from step 4: a random forest with 100 trees.
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    # Grade it on the test houses, so the app can honestly say how wrong it usually is.
    typical_mistake = mean_absolute_error(y_test, model.predict(X_test))

    # The lazy guess (baseline): the average price of the study houses.
    lazy_guess = y_train.mean()

    # The "middle" value of each clue. We use these for clues
    # that don't have a slider (to keep the page simple).
    typical_values = X_train.median()

    # Give back everything the page needs.
    return model, typical_mistake, lazy_guess, typical_values, list(X.columns)


# Call the function. (Only slow the very first time.)
model, typical_mistake, lazy_guess, typical_values, column_order = train_model()


def dollars(value_in_100k):
    """Prices are stored in $100,000s. Turn them into normal dollars."""
    return f"${value_in_100k * 100_000:,.0f}"


# ---------------------------------------------------------------
# PART 2: The page.
# ---------------------------------------------------------------
st.title("🏠 California House Price Guesser")
st.caption("Prices are from 1990, because that's when the data was collected.")

# A few cities, with their location (north/south, east/west).
# The model learned from these 2 numbers, so we turn a city name into them.
cities = {
    "San Francisco (coast)":       (37.77, -122.42),
    "Santa Monica (LA, coast)":    (34.02, -118.49),
    "Los Angeles (downtown)":      (34.05, -118.24),
    "San Diego (coast)":           (32.72, -117.16),
    "Sacramento (inland)":         (38.58, -121.49),
    "Fresno (inland)":             (36.74, -119.79),
    "Bakersfield (inland)":        (35.37, -119.02),
}

st.subheader("Describe the neighborhood")

# st.slider(label, smallest, biggest, starting value, step size)
# Each slider gives back the number you picked.
# We start income at $40,000, close to the typical area in 1990 (about $35,000).
income = st.slider("Typical income per year ($)", 5_000, 150_000, 40_000, step=1_000)
house_age = st.slider("Typical house age (years)", 1, 52, 20)
rooms = st.slider("Rooms per home", 1.0, 10.0, 5.0, step=0.5)
people = st.slider("People per home", 1.0, 6.0, 3.0, step=0.5)

# st.selectbox = a drop-down list. It gives back the city you picked.
# index=0 = start with the first city in the list (San Francisco).
city = st.selectbox("City", list(cities.keys()), index=0)
latitude, longitude = cities[city]

# ---------------------------------------------------------------
# PART 3: Turn the sliders into the 8 clues the model knows.
#   The model learned with special units, so we must use the same ones.
#   Example: income $60,000 -> 6.0 (because income is in $10,000s).
# ---------------------------------------------------------------
clues = typical_values.copy()        # start with "typical" values for every clue
clues["MedInc"] = income / 10_000     # $60,000 -> 6.0
clues["HouseAge"] = house_age
clues["AveRooms"] = rooms
clues["AveOccup"] = people
clues["Latitude"] = latitude
clues["Longitude"] = longitude

# The model expects a TABLE with the columns in the SAME order it learned.
# [clues[column_order]] = a table with just 1 row (our 1 neighborhood).
one_house = pd.DataFrame([clues[column_order]])

# ---------------------------------------------------------------
# PART 4: Ask the model to guess, and show the answer.
#   .predict(...) gives back a list. [0] = the first (and only) guess.
# ---------------------------------------------------------------
guess = model.predict(one_house)[0]

st.subheader("The model's guess")

# st.columns(2) = split the page into 2 side-by-side boxes.
left, right = st.columns(2)
# st.metric = a big number with a small label.
left.metric("🤖 Model's guess", dollars(guess))
right.metric("😴 Lazy guess (the average)", dollars(lazy_guess))

st.write(
    f"On houses it never saw, this model is off by about **{dollars(typical_mistake)}** "
    f"on average. So treat the guess as a rough range, not an exact price."
)

# st.expander = a box you can click to open or close.
with st.expander("How does this work?"):
    st.markdown(
        f"""
1. When the app starts, a **random forest** (100 decision trees) studies
   {16_512:,} California neighborhoods and their prices. This happens **once**.
2. When you move a slider, your choices become the **8 clues** the model knows.
   Clues without a slider (like bedrooms and population) use a typical value.
3. Each of the 100 trees makes a guess, and the app shows their **average**.

**Limits to know:**
- The data stops at **$500,000** (prices were capped), so the model never guesses above that.
- It only knows **1990** prices. Today's houses cost much more.
"""
    )
