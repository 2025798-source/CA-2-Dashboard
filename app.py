import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Energy Dashboard", layout="wide")
st.title("⚡ Energy Dashboard (Ireland + Europe)")
st.caption("Simple interactive dashboard for utilities and customers (clean visuals aligned with Tuft’s principles).")

# ----------------------------
# Load Data
# ----------------------------
@st.cache_data
def load_ireland(path):
    df = pd.read_csv(path, encoding="latin1")
    df = df.rename(columns={"ï»¿STATISTIC": "STATISTIC"})
    return df

@st.cache_data
def load_euro(path):
    df = pd.read_csv(path, encoding="latin1")
    return df

# Sidebar inputs (simple)
st.sidebar.header("Data")
ire_path = st.sidebar.text_input("Ireland CSV", "SEI01.20251209162028.csv")
euro_path = st.sidebar.text_input("Europe CSV", "ten00124_page_linear_2_0.csv")

try:
    irl_data = load_ireland(ire_path)
    euro_data = load_euro(euro_path)
except Exception as e:
    st.error(f"Could not load files. Check paths. Error: {e}")
    st.stop()

# ----------------------------
# Prepare Euro dataset (simple cleaning)
# ----------------------------
euro = euro_data.rename(columns={
    "Geopolitical entity (reporting)": "Country",
    "TIME_PERIOD": "Year",
    "OBS_VALUE": "OBS_VALUE"
}).copy()

# Drop non-informative columns if present
drop_cols = ["Confidentiality status (flag)", "CONF_STATUS", "Observation status (Flag) V2 structure",
             "OBS_FLAG", "Observation value", "Time"]
euro = euro.drop(columns=[c for c in drop_cols if c in euro.columns], errors="ignore")

# Remove aggregates / non-target entities (as per your earlier work)
exclude = ["European Union - 27 countries (from 2020)", "United Kingdom", "Türkiye", "Turkey"]
euro = euro[~euro["Country"].isin(exclude)].copy()

euro["Year"] = pd.to_numeric(euro["Year"], errors="coerce")
euro["OBS_VALUE"] = pd.to_numeric(euro["OBS_VALUE"], errors="coerce")
euro = euro.dropna(subset=["Country", "Year", "OBS_VALUE"])

# ----------------------------
# Tabs (Tufts: small multiples, easy navigation)
# ----------------------------
tab1, tab2, tab3 = st.tabs(["Ireland", "Europe", "Forecast (ML Evidence)"])

# ============================================================
# TAB 1: Ireland (Filters + clean plots)
# ============================================================
with tab1:
    st.subheader("Ireland Energy Balance")

    # Filters
    min_year, max_year = int(irl_data["Year"].min()), int(irl_data["Year"].max())
    yr = st.slider("Select year range", min_year, max_year, (min_year, max_year))

    fuel_list = sorted(irl_data["Fuel Type"].unique().tolist())
    selected_fuels = st.multiselect("Select Fuel Type(s)", fuel_list, default=fuel_list[:5])

    filt = irl_data[(irl_data["Year"] >= yr[0]) & (irl_data["Year"] <= yr[1])]
    filt = filt[filt["Fuel Type"].isin(selected_fuels)]

    # 1) Time-series: Total VALUE over time (Year, VALUE)
    yearly_total = filt.groupby("Year", as_index=False)["VALUE"].sum().sort_values("Year")

    st.markdown("### Total Energy (ktoe) over time")
    fig = plt.figure(figsize=(10, 4))
    plt.plot(yearly_total["Year"], yearly_total["VALUE"])
    plt.xlabel("Year")
    plt.ylabel("Total VALUE (ktoe)")
    plt.title("Ireland: Total Energy VALUE by Year")
    plt.tight_layout()
    st.pyplot(fig)

    # 2) Bar: Top Energy Supply and Consumption categories by total VALUE
    st.markdown("### Top Energy Supply & Consumption categories (by total VALUE)")
    top_n = st.slider("Top N categories", 5, 20, 10)
    cat_totals = (
        filt.groupby("Energy Supply and Consumption")["VALUE"].sum()
        .sort_values(ascending=False).head(top_n)
    )

    fig2 = plt.figure(figsize=(10, 4))
    plt.barh(cat_totals.index[::-1], cat_totals.values[::-1])
    plt.xlabel("Total VALUE (ktoe)")
    plt.ylabel("Energy Supply and Consumption")
    plt.title(f"Top {top_n} Categories by Total VALUE")
    plt.tight_layout()
    st.pyplot(fig2)

    st.caption("Tufts note: clean line/bar charts, clear units, minimal decoration, strong comparisons.")

# ============================================================
# TAB 2: Europe (Top countries + Ireland comparison)
# ============================================================
with tab2:
    st.subheader("European Benchmark (Euro dataset)")

    # Top countries by average OBS_VALUE
    top_k = st.slider("Top K countries", 5, 25, 10)
    top_countries = (
        euro.groupby("Country")["OBS_VALUE"].mean()
        .sort_values(ascending=False).head(top_k)
    )

    st.markdown("### Top countries by average energy value (ktoe)")
    fig = plt.figure(figsize=(10, 4))
    plt.bar(top_countries.index, top_countries.values)
    plt.xlabel("Country")
    plt.ylabel("Average OBS_VALUE (ktoe)")
    plt.title(f"Top {top_k} Countries by Average Energy Value (Filtered)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    st.pyplot(fig)

    # Compare Ireland vs selected countries (simple)
    st.markdown("### Ireland vs selected countries (time-series)")
    available = sorted(euro["Country"].unique().tolist())
    selected = st.multiselect("Select countries to compare", available, default=available[:3])

    euro_sel = euro[euro["Country"].isin(selected)].copy()
    euro_sel = euro_sel.groupby(["Year", "Country"], as_index=False)["OBS_VALUE"].mean()

    # Ireland yearly total (from full Ireland dataset)
    irl_total = irl_data.groupby("Year", as_index=False)["VALUE"].sum().rename(columns={"VALUE": "OBS_VALUE"})
    irl_total["Country"] = "Ireland"
    combined = pd.concat([irl_total, euro_sel], ignore_index=True)

    fig2 = plt.figure(figsize=(10, 4))
    for c in ["Ireland"] + selected:
        s = combined[combined["Country"] == c].sort_values("Year")
        plt.plot(s["Year"], s["OBS_VALUE"], label=c)
    plt.xlabel("Year")
    plt.ylabel("Energy (ktoe)")
    plt.title("Ireland vs Selected European Countries")
    plt.legend()
    plt.tight_layout()
    st.pyplot(fig2)

# ============================================================
# TAB 3: Forecast (Simple ML Evidence)
# ============================================================
with tab3:
    st.subheader("Forecast (Simple ML Evidence)")

    st.write("This section provides a simple baseline forecast using Linear Regression on yearly totals.")

    horizon = st.slider("Forecast horizon (years)", 3, 15, 5)

    # Build yearly series (Ireland total)
    irl_total = irl_data.groupby("Year", as_index=False)["VALUE"].sum().sort_values("Year")
    X = irl_total["Year"].values.reshape(-1, 1)
    y = irl_total["VALUE"].values

    model = LinearRegression()
    model.fit(X, y)

    last_year = int(irl_total["Year"].max())
    future_years = np.arange(last_year + 1, last_year + horizon + 1)
    preds = model.predict(future_years.reshape(-1, 1))

    forecast_df = pd.DataFrame({"Year": future_years, "Forecast_VALUE": preds})

    # Plot actual + forecast
    fig = plt.figure(figsize=(10, 4))
    plt.plot(irl_total["Year"], irl_total["VALUE"], label="Actual")
    plt.plot(forecast_df["Year"], forecast_df["Forecast_VALUE"], label="Forecast")
    plt.xlabel("Year")
    plt.ylabel("Total VALUE (ktoe)")
    plt.title("Ireland Total Energy: Actual vs Forecast")
    plt.legend()
    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("### Forecast table")
    st.dataframe(forecast_df, use_container_width=True)

    # Download evidence
    st.download_button(
        "Download forecast CSV",
        data=forecast_df.to_csv(index=False).encode("utf-8"),
        file_name="ireland_energy_forecast.csv",
        mime="text/csv"
    )

    st.caption("Tufts note: forecast is shown with historical context and a simple, interpretable model.")
