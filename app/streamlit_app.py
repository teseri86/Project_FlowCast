import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

# Part 1, step 2: API address comes from an environment variable
API = os.environ.get(
    "FLOWCAST_API", "https://4lgodh4wy8.execute-api.us-east-1.amazonaws.com"
)

st.set_page_config(page_title="FlowCast", page_icon="🌊")


# Part 1, step 5: cache API calls for 10 minutes.
# Network failures raise, so they are NOT cached (only real API responses are).
@st.cache_data(ttl=600, show_spinner=False)
def api_get(path, params=None):
    r = requests.get(f"{API}{path}", params=params, timeout=60)
    if r.status_code >= 500:   # e.g. a cold-start timeout: don't cache it, so "Check" again retries
        raise requests.HTTPError(f"HTTP {r.status_code}")
    return r.json()


def safe_get(path, params=None):
    """Call the API and turn network problems into the same {"error": ...} shape."""
    try:
        return api_get(path, params)
    except (requests.RequestException, ValueError) as e:
        return {"error": f"Could not reach the FlowCast service ({e}). Please try again."}


def pct(x):
    return f"{x * 100:.0f}%" if x is not None else "n/a"


def show_answer(col, title, block, yes_text, no_text):
    """One prediction card: the answer, the date, and how the model did in testing."""
    with col:
        st.subheader(title)
        if block["answer"]:
            st.error(yes_text)
        else:
            st.success(no_text)
        st.caption(f"Forecast for {block['for_date']} · {block.get('method', '')}")
        # The API sends past_test: null when no accuracy figures are saved, so use `or {}`
        past = block.get("past_test") or {}
        if str(block.get("method", "")).startswith("same as today"):
            st.write("No rain forecast was available, so this just repeats today's condition.")
        elif past:
            st.write(
                f"**In past testing:** caught {pct(past.get('caught_avg'))} of real events; "
                f"right {pct(past.get('right_when_flagged_avg'))} of the times it raised a flag."
            )


# ---------------------------------------------------------------- Part 2 charts
def show_charts(gauge_id):
    st.header("Trends")
    days = st.selectbox("Time range (days)", [30, 90, 180, 365], index=1)
    hist = safe_get("/history", {"gauge": gauge_id, "days": days})

    if "error" in hist:
        st.info(f"Trend charts aren't available right now: {hist['error']}")
        return

    df = pd.DataFrame(hist["days"])
    df["date"] = pd.to_datetime(df["date"])

    # One date axis for both charts: short "Sep 06" labels, tilted 45 degrees so they don't crowd
    date_x = alt.X("date:T", title=None, axis=alt.Axis(format="%b %d", labelAngle=-45, labelAlign="right",
                                                       labelBaseline="middle", labelPadding=6, labelOverlap=True))
    CHART_HEIGHT = 320

    # Chart 1: daily level + 7-day average, with high-water and drought lines
    levels = df.melt(
        id_vars="date",
        value_vars=["level", "avg7"],
        var_name="series",
        value_name="value",
    ).replace({"level": "Daily level", "avg7": "7-day average"})

    lines = (
        alt.Chart(levels)
        .mark_line()
        .encode(
            x=date_x,
            y=alt.Y("value:Q", title=f"Level ({hist.get('units', 'cfs')})"),
            color=alt.Color("series:N", title=None),
        )
    )
    hw_rule = (
        alt.Chart(pd.DataFrame({"y": [hist["hw_threshold"]]}))
        .mark_rule(color="red", strokeDash=[6, 4])
        .encode(y="y:Q")
    )
    # the drought line changes with the time of year, so it is a line, not a flat rule
    dry_rule = (
        alt.Chart(df)
        .mark_line(color="orange", strokeDash=[6, 4])
        .encode(x=date_x, y="dry_line:Q")
    )
    st.subheader(f"Water level ({hist.get('units', 'cfs')})")
    st.altair_chart((lines + hw_rule + dry_rule).properties(height=CHART_HEIGHT, padding={"bottom": 40}).interactive(),
                    use_container_width=True)
    st.caption("Red dashed = high-water line (90th percentile). Orange dashed = drought line (10th percentile of the 7-day average).")

    # Chart 2: condition scores with lines at 90 and 10
    scores = df.melt(
        id_vars="date",
        value_vars=["hw_score", "dry_score"],
        var_name="series",
        value_name="score",
    ).replace({"hw_score": "High-water score", "dry_score": "Drought score"})

    score_lines = (
        alt.Chart(scores)
        .mark_line()
        .encode(
            x=date_x,
            y=alt.Y("score:Q", title="Score (0-100)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("series:N", title=None),
        )
    )
    s90 = (
        alt.Chart(pd.DataFrame({"y": [90]}))
        .mark_rule(color="red", strokeDash=[6, 4])
        .encode(y="y:Q")
    )
    s10 = (
        alt.Chart(pd.DataFrame({"y": [10]}))
        .mark_rule(color="orange", strokeDash=[6, 4])
        .encode(y="y:Q")
    )
    st.subheader("Condition scores")
    st.altair_chart((score_lines + s90 + s10).properties(height=CHART_HEIGHT, padding={"bottom": 40}).interactive(),
                    use_container_width=True)
    st.caption("A high-water score above 90 or a drought score below 10 means that condition is in effect.")


# ---------------------------------------------------------------- Part 1 screen
st.title("🌊 FlowCast")
st.write("Check high-water and drought conditions for the nearest river gauge to your address.")

# Part 1, step 3.1: address box + Check button
address = st.text_input("Address", placeholder="600 E 4th St, Charlotte, NC")
if st.button("Check", type="primary") and address.strip():
    with st.spinner("Checking... the first lookup can take up to 30 seconds."):
        st.session_state["result"] = safe_get("/predict", {"address": address.strip()})

# Results live in session_state so changing the chart dropdown doesn't wipe them
data = st.session_state.get("result")

if data and "error" in data:
    # Step 3.3: show the error (no st.stop, so the disclaimer and attribution still show below)
    st.warning(data["error"])
elif data and "gauge" in data:
    st.caption(f"Matched address: {data.get('matched_address', address)}")

    # Step 3.4: the two answers
    c1, c2 = st.columns(2)
    show_answer(c1, "High water", data["high_water"],
                "High water likely", "No high water expected")
    show_answer(c2, "Drought", data["drought"],
                "Drought conditions likely", "No drought expected")

    # Step 3.5: gauge info
    g = data["gauge"]
    st.subheader("Nearest gauge")
    miles = g.get("miles_away")
    away = f", {miles:.1f} miles away" if miles is not None else ""
    st.write(f"**{g['name']}**{away}")
    st.metric(f"Latest reading ({data['latest_complete_day']})",
              f"{data['latest_reading']} {data['units']}")

    # Part 2 charts
    show_charts(g["id"])
elif data:
    # e.g. API Gateway's own timeout message, which has no "error" key
    st.warning("The service didn't return a usable answer (it may have timed out while starting up). "
               "Please click Check again.")

# Step 4 (optional): map of every gauge with a model.
# Only fetched when ticked, so the first page load never waits on the API.
if st.checkbox("Show map of all monitored gauges"):
    with st.spinner("Loading gauges..."):
        gauges = safe_get("/gauges")
    rows = gauges.get("gauges", gauges) if isinstance(gauges, dict) else gauges
    if isinstance(rows, list) and rows:
        st.map(pd.DataFrame(rows)[["latitude", "longitude"]])
    else:
        st.write("Gauge list unavailable right now.")

st.divider()

# Step 3.7: not-an-official-warning line
st.warning(
    "FlowCast is **not an official warning**. For official alerts see "
    "[weather.gov](https://www.weather.gov) and "
    "[droughtmonitor.unl.edu](https://droughtmonitor.unl.edu)."
)

# Step 3.6: attribution (required by Open-Meteo's free license)
if data and isinstance(data, dict) and "attribution" in data:
    st.caption(data["attribution"])
else:
    st.caption("River data: USGS Water Data. Weather data by Open-Meteo.com (CC BY 4.0).")



