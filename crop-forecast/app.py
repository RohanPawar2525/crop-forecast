
import calendar
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Crop Yield Forecast",
    page_icon="🌾",
    layout="wide"
)


# ==================================================
# LOAD MODEL
# ==================================================

@st.cache_resource
def load():

    here = Path(__file__).parent

    for folder in (
        here / "artifacts",
        here.parent / "artifacts",
        Path("artifacts")
    ):

        f = folder / "forecast_model.json"

        if f.exists():

            with open(f) as fh:
                return json.load(fh)

    st.error(
        "forecast_model.json not found. "
        "Put it in an 'artifacts' folder next to app.py."
    )

    st.stop()


A = load()

V = pd.DataFrame(A["validation"]).set_index("checkpoint")


# ==================================================
# PARAMETER LABELS
# ==================================================

VN = {
    "PRECTOTCORR": "Rain (mm/day)",
    "T2M_MAX": "Max temp (°C)",
    "T2M_MIN": "Min temp (°C)",
    "GWETROOT": "Root-zone soil wetness (0-1)",
    "ALLSKY_SFC_SW_DWN": "Solar radiation (MJ/m²/day)",
    "RAINYFRAC": "Share of rainy days",
    "DRYSPELL": "Longest dry spell (days)"
}

WN = {
    "PRE": "Mar-May to date",
    "MON": "Jun-Sep to date",
    "POST": "Oct-Nov to date"
}


# ==================================================
# YEAR PARAMETERS
# ==================================================

LAST_OBS = 2017

N_TRAIN = 11

T_MEAN = 2012

T_SCALE = 3.2

SXX = N_TRAIN * 10.0

Z = NormalDist().inv_cdf


# ==================================================
# TREND CALCULATION
# ==================================================

def trend_year(year, mode="Damped trend", phi=0.8):

    if year <= LAST_OBS:
        return year

    if mode == "Flat after 2017":
        return LAST_OBS

    h = year - LAST_OBS

    return LAST_OBS + phi * (
        1 - phi ** h
    ) / (1 - phi)


# ==================================================
# UNCERTAINTY CALCULATION
# ==================================================

def horizon_factor(year):

    if year <= LAST_OBS:
        return 1.0

    def f(y):

        return np.sqrt(
            1
            + 1 / N_TRAIN
            + (y - T_MEAN) ** 2 / SXX
        )

    return float(
        f(year) / f(LAST_OBS)
    )


# ==================================================
# CALIBRATION
# ==================================================

def calibration(label):

    v = V.loc[label]

    c80 = Z(0.90) / Z(
        0.5 + v["coverage80_%"] / 200
    )

    c94 = Z(0.97) / Z(
        0.5 + v["coverage94_%"] / 200
    )

    return (
        float(np.clip(c80, 1, 1.6)),
        float(np.clip(c94, 1, 1.6))
    )


# ==================================================
# FORECAST FUNCTION
# ==================================================

def forecast(
    model,
    label,
    district,
    crop,
    year,
    x,
    mode="Damped trend",
    phi=0.8
):

    cols = A["columns"] + (
        model["features"]
        if model["weather_scale"] > 0
        else []
    )

    idx = {
        c: i
        for i, c in enumerate(cols)
    }

    v = np.zeros(len(cols))

    # District and crop parameter

    v[idx[f"cd|{crop}|{district}"]] = 1.0

    # Year trend parameter

    v[idx[f"ct|{crop}"]] = (
        trend_year(year, mode, phi) - T_MEAN
    ) / T_SCALE

    # Weather parameters

    if model["weather_scale"] > 0:

        for f in model["features"]:

            v[idx[f]] = (
                (x[f] - model["mean"][f])
                / model["std"][f]
            )

    # Model prediction

    z = (
        model["intercept"]
        + v @ np.array(model["coef"])
    )

    sd = model["sd"][crop]

    mu = model["mu"][crop]

    def g(zz):

        return float(
            np.exp(zz * sd + mu)
        )

    # Prediction interval calibration

    k80, k94 = calibration(label)

    h = horizon_factor(year)

    q80 = model["q80"] * k80 * h

    q94 = model["q94"] * k94 * h

    median = g(z)

    range80 = (
        g(z - q80),
        g(z + q80)
    )

    range94 = (
        g(z - q94),
        g(z + q94)
    )

    return median, range80, range94


# ==================================================
# TREND INFORMATION
# ==================================================

def trend_pct(model, crop):

    i = A["columns"].index(
        f"ct|{crop}"
    )

    return (
        100
        * model["coef"][i]
        * model["sd"][crop]
        / T_SCALE
    )


# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("🌾 Crop Yield Forecast")

st.sidebar.caption(
    "Kolhapur · Sangli · Satara"
)

page = st.sidebar.radio(
    "Page",
    [
        "Forecast",
        "Validation",
        "Biases and limits"
    ],
    key="page_nav"
)


# ==================================================
# FORECAST PAGE
# ==================================================

if page == "Forecast":

    st.title("In-season Crop Yield Forecast")

    st.caption(
        "Adjust the parameters below to generate "
        "a crop yield prediction."
    )

    # ----------------------------------------------
    # DISTRICT, CROP AND YEAR
    # ----------------------------------------------

    st.subheader("Forecast Parameters")

    c1, c2, c3 = st.columns(3)

    district = c1.selectbox(
        "District",
        A["districts"]
    )

    crop = c2.selectbox(
        "Crop",
        A["crops"],
        format_func=str.title
    )

    year = c3.slider(
        "Prediction Year",
        2008,
        2030,
        2017
    )

    # ----------------------------------------------
    # MONTH AND DAY
    # ----------------------------------------------

    st.subheader("Forecast Date")

    d1, d2 = st.columns(2)

    mon = d1.selectbox(
        "Forecast as of: Month",
        list(range(5, 12)),
        index=3,
        format_func=lambda m: calendar.month_name[m]
    )

    day = d2.slider(
        "Day",
        1,
        30 if mon in (6, 9, 11) else 31,
        15
    )

    label = f"{mon:02d}-{day:02d}"

    model = A["models"][label]

    # ----------------------------------------------
    # TREND INFORMATION
    # ----------------------------------------------

    mode = "Damped trend"

    tp = trend_pct(model, crop)

    if year > LAST_OBS:

        st.info(
            f"Selected prediction year: {year}. "
            f"The fitted historical trend for "
            f"{crop.title()} is {tp:+.1f}% per year. "
            f"Prediction uncertainty is adjusted "
            f"by a factor of x{horizon_factor(year):.2f}."
        )

        if abs(tp) > 5:

            st.warning(
                "The fitted trend is steep for the "
                "available training data. Treat "
                "predictions beyond the observed "
                "period with extra caution."
            )

    # ----------------------------------------------
    # WEATHER PARAMETERS
    # ----------------------------------------------

    x = {}

    if model["weather_scale"] > 0:

        st.subheader(
            "Weather Observed So Far This Season"
        )

        st.caption(
            "Default values are district-level weather "
            "averages. Adjust them using observed "
            "weather data or future weather scenarios."
        )

        cols = st.columns(3)

        for i, f in enumerate(model["features"]):

            var, win = f.rsplit("_", 1)

            lo = model["lo"][f]

            hi = model["hi"][f]

            pad = 0.1 * (hi - lo) or 0.1

            x[f] = cols[i % 3].slider(
                f"{VN[var]}, {WN[win]}",
                float(lo - pad),
                float(hi + pad),
                float(model["clim"][district][f]),
                step=float(
                    (hi - lo + 2 * pad) / 200
                ),
                key=f"{label}_{district}_{f}"
            )

    else:

        st.info(
            "Weather parameters have zero weight "
            "for this forecast date."
        )

    # ----------------------------------------------
    # GENERATE FORECAST
    # ----------------------------------------------

    st.divider()

    st.subheader("Crop Yield Prediction")

    med, r80, r94 = forecast(
        model,
        label,
        district,
        crop,
        year,
        x,
        mode
    )

    # ----------------------------------------------
    # DISPLAY RESULTS
    # ----------------------------------------------

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Forecast Yield (Median)",
        f"{med:,.0f} kg/ha"
    )

    m2.metric(
        "80% Prediction Range",
        f"{r80[0]:,.0f} - {r80[1]:,.0f} kg/ha"
    )

    m3.metric(
        "94% Prediction Range",
        f"{r94[0]:,.0f} - {r94[1]:,.0f} kg/ha"
    )

    st.divider()

    # ----------------------------------------------
    # HISTORICAL AVERAGE
    # ----------------------------------------------

    st.subheader("District Crop Average")

    historical_mean = A["hist_mean"][crop][district]

    st.write(
        f"Average yield for {crop.title()} "
        f"in {district}: "
        f"**{historical_mean:,.0f} kg/ha**."
    )

    # ----------------------------------------------
    # VALIDATION INFORMATION
    # ----------------------------------------------

    v = V.loc[label]

    msg = (
        f"Back-test at {label}: weather changed "
        f"the error compared with the no-weather "
        f"baseline by "
        f"{v['skill_vs_baseline_%']:+.1f}%. "
        f"The 95% confidence interval on the "
        f"log-error gain is "
        f"{v['gain_CI_low']:+.3f} to "
        f"{v['gain_CI_high']:+.3f}. "
        f"The original 80% range covered "
        f"{v['coverage80_%']:.0f}% of actual yields."
    )

    n_sig = int(
        (V["gain_CI_low"] > 0).sum()
    )

    msg += (
        f" {n_sig} of {len(V)} validation dates "
        f"show a positive gain. These dates are "
        f"correlated, so interpret the results cautiously."
    )

    if v["gain_CI_low"] > 0:

        st.success(msg)

    else:

        st.warning(
            msg
            + " Weather is not shown to beat "
            "the baseline at this forecast date."
        )


# ==================================================
# VALIDATION PAGE
# ==================================================

elif page == "Validation":

    st.title("Model Validation")

    st.write(
        "Historical back-testing performance "
        "of the crop yield forecasting model."
    )

    st.write(
        "Positive skill means the weather model "
        "performs better than the no-weather baseline."
    )

    st.subheader("Weekly Validation Checkpoints")

    show = V.iloc[::7]

    st.dataframe(
        show.round(2),
        use_container_width=True
    )

    st.subheader("Validation by Season Group")

    st.dataframe(
        pd.DataFrame(A["validation_groups"]),
        use_container_width=True
    )


# ==================================================
# BIASES AND LIMITATIONS PAGE
# ==================================================

else:

    st.title("Biases Addressed and Model Limitations")

    st.markdown("""
### Biases Reduced

- **Look-ahead features:** Each forecast uses only weather information available up to the selected forecast date.
- **Validation leakage:** Historical validation uses earlier observations to predict later observations.
- **Preprocessing leakage:** Scaling, crop statistics and weather penalties are fitted within each training window.
- **Feature-selection bias:** The feature set was fixed in advance using weather averages across three seasonal windows.
- **Trend extrapolation:** The fitted trend is damped beyond the observed data period. This is an unvalidated assumption.
- **Interval calibration:** Prediction ranges are widened to improve agreement with historical validation coverage.

### Soil Fertility

Soil fertility is not directly included in the data.

Fixed fertility, soil type and irrigation differences are absorbed by district-crop averages. Changes in fertiliser use and soil conditions cannot be directly measured.

### Remaining Limitations

- Limited historical yield observations.
- Yield data available only at district level.
- Only one weather data source is used.
- Pest and disease information is not included.
- Crop prices and market conditions are not included.
- Validation checkpoints are correlated.
- Forecasts are estimates, not actual daily or weekly yield measurements.

### Important Note

The model predicts crop yield in kg/ha.

It does not predict total crop production. Total production also requires the cultivated area under the selected crop.
""")
