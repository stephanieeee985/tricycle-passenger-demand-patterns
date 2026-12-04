import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="Tricycle Passenger Demand Dashboard", page_icon="🚲", layout="wide")
st.title("Tricycle Passenger Demand Dashboard")
st.caption("Data Mining Tricycle Passenger Demand Patterns Across Selected Areas of Bunawan, Agusan del Sur Using K-Means Clustering")

REQUIRED = ["Observation ID", "Date of Observation", "Selected Area", "Time Period", "Observation Interval", "Passenger Count", "Number of Tricycle Trips"]
NUMERIC = ["Passenger Count", "Number of Tricycle Trips"]

@st.cache_data
def demo_data():
    rng = np.random.default_rng(42)
    areas = ["Poblacion", "San Andres", "Consuelo", "Libertad"]
    periods = ["Morning", "Afternoon", "Evening"]
    rows = []
    start = pd.Timestamp("2026-10-01")
    for i in range(240):
        area = rng.choice(areas)
        period = rng.choice(periods, p=[.35, .35, .30])
        af = {"Poblacion": 1.35, "San Andres": 1.10, "Consuelo": .85, "Libertad": .70}[area]
        tf = {"Morning": 1.15, "Afternoon": 1.25, "Evening": .90}[period]
        trips = max(1, int(rng.poisson(5 * af * tf)))
        passengers = max(0, int(rng.poisson(2.2 * trips * af)))
        rows.append({"Observation ID": f"DEMO-{i+1:03d}", "Date of Observation": (start + pd.Timedelta(days=int(rng.integers(42)))).date(),
                     "Selected Area": area, "Time Period": period, "Observation Interval": rng.choice(["15 minutes", "30 minutes", "1 hour"]),
                     "Passenger Count": passengers, "Number of Tricycle Trips": trips})
    return pd.DataFrame(rows)

with st.sidebar:
    st.header("Dataset")
    upload = st.file_uploader("Upload collected observation data (CSV)", type=["csv"])
    st.caption("If no CSV is uploaded, artificial demonstration data is used.")
    st.divider()
    k_choice = st.slider("Number of clusters (K)", 2, 8, 3)

try:
    raw = pd.read_csv(upload) if upload else demo_data()
    raw.columns = [str(c).strip() for c in raw.columns]
    missing_cols = [c for c in REQUIRED if c not in raw.columns]
    if missing_cols:
        st.error("Missing required CSV columns: " + ", ".join(missing_cols))
        st.stop()
except Exception as e:
    st.error(f"Could not read the dataset: {e}")
    st.stop()

# Quality analysis before cleaning
quality = pd.DataFrame({"Column": raw.columns,
                        "Missing Values": [int(raw[c].isna().sum()) for c in raw.columns],
                        "Missing (%)": [round(raw[c].isna().mean()*100, 2) for c in raw.columns]})
duplicates = int(raw.duplicated().sum())
data = raw.copy()
data["Date of Observation"] = pd.to_datetime(data["Date of Observation"], errors="coerce")
for col in NUMERIC:
    data[col] = pd.to_numeric(data[col], errors="coerce")
for col in ["Selected Area", "Time Period", "Observation Interval"]:
    data[col] = data[col].astype("string").str.strip()
clean = data.dropna(subset=REQUIRED).copy()
clean = clean[(clean["Passenger Count"] >= 0) & (clean["Number of Tricycle Trips"] >= 0)]
if clean.empty:
    st.error("No valid data remains after cleaning. Check your CSV values.")
    st.stop()

# K-Means and evaluation
X = clean[NUMERIC].astype(float)
scaled = StandardScaler().fit_transform(X)
max_k = min(8, len(clean)-1, X.drop_duplicates().shape[0])
eval_rows = []
if max_k >= 2:
    for k in range(2, max_k+1):
        model_k = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model_k.fit_predict(scaled)
        score = silhouette_score(scaled, labels) if len(set(labels)) > 1 else np.nan
        eval_rows.append({"K": k, "Inertia": model_k.inertia_, "Silhouette Score": score})
    evaluation = pd.DataFrame(eval_rows)
    k_used = min(k_choice, max_k)
    model = KMeans(n_clusters=k_used, random_state=42, n_init=10)
    clean["Cluster"] = model.fit_predict(scaled)
    sil = silhouette_score(scaled, clean["Cluster"]) if len(set(clean["Cluster"])) > 1 else np.nan
else:
    evaluation = pd.DataFrame(columns=["K", "Inertia", "Silhouette Score"])
    k_used, sil = 1, np.nan
    clean["Cluster"] = 0

with st.sidebar:
    st.divider()
    st.header("Filters")
    areas = sorted(clean["Selected Area"].astype(str).unique())
    periods = sorted(clean["Time Period"].astype(str).unique())
    sel_areas = st.multiselect("Selected Area", areas, default=areas)
    sel_periods = st.multiselect("Time Period", periods, default=periods)
    sel_clusters = st.multiselect("Cluster", sorted(clean["Cluster"].unique()), default=sorted(clean["Cluster"].unique()))
    dmin, dmax = clean["Date of Observation"].min().date(), clean["Date of Observation"].max().date()
    dates = st.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax)

if isinstance(dates, (tuple, list)) and len(dates) == 2:
    d1, d2 = dates
else:
    d1 = d2 = dates
view = clean[clean["Selected Area"].astype(str).isin(sel_areas) & clean["Time Period"].astype(str).isin(sel_periods)
             & clean["Cluster"].isin(sel_clusters) & clean["Date of Observation"].dt.date.between(d1, d2)]
if view.empty:
    st.warning("No records match these filters. Adjust the sidebar filters.")
    st.stop()
if upload is None:
    st.warning("DEMONSTRATION DATA ONLY: generated records are for testing the dashboard, not actual research observations.")
else:
    st.success(f"Loaded {len(clean)} valid observation records.")

tabs = st.tabs(["1. Data Exploration", "2. Data Mining Analysis", "3. Interactive Visualization",
                "4. Interpretation & Insights", "5. Decision Support", "6. Reporting"])

# Module 1
with tabs[0]:
    st.subheader("Dataset Overview")
    a,b,c,d = st.columns(4)
    a.metric("Observation records", f"{len(view):,}")
    b.metric("Total passengers", f"{int(view['Passenger Count'].sum()):,}")
    c.metric("Total tricycle trips", f"{int(view['Number of Tricycle Trips'].sum()):,}")
    d.metric("Selected areas", view["Selected Area"].nunique())
    st.subheader("Summary Statistics")
    st.dataframe(view[NUMERIC].describe().round(2), use_container_width=True)
    left,right = st.columns(2)
    left.plotly_chart(px.histogram(view, x="Passenger Count", nbins=20, title="Passenger Count Distribution"), use_container_width=True)
    right.plotly_chart(px.histogram(view, x="Number of Tricycle Trips", nbins=20, title="Tricycle Trips Distribution"), use_container_width=True)
    trend = view.groupby(view["Date of Observation"].dt.date)["Passenger Count"].sum().reset_index()
    trend.columns = ["Date", "Passenger Count"]
    st.plotly_chart(px.line(trend, x="Date", y="Passenger Count", markers=True, title="Passenger Demand Trend"), use_container_width=True)
    st.subheader("Missing-Value Analysis")
    st.write(f"Original rows: {len(raw)} | Duplicate rows: {duplicates} | Valid rows after cleaning: {len(clean)}")
    st.dataframe(quality, use_container_width=True, hide_index=True)

# Module 2
with tabs[1]:
    st.subheader("K-Means Clustering Implementation")
    st.write("K-Means groups observations using the numerical variables Passenger Count and Number of Tricycle Trips. Area and time period are retained for interpretation.")
    st.metric("Selected K", k_used)
    if not evaluation.empty:
        left,right = st.columns(2)
        left.plotly_chart(px.line(evaluation, x="K", y="Inertia", markers=True, title="Elbow Method"), use_container_width=True)
        right.plotly_chart(px.line(evaluation, x="K", y="Silhouette Score", markers=True, title="Silhouette Score"), use_container_width=True)
        st.dataframe(evaluation.round(4), use_container_width=True, hide_index=True)
        st.metric("Silhouette Score for selected K", f"{sil:.3f}" if pd.notna(sil) else "Unavailable")
        st.caption("Use both evaluation methods to justify K in your research. The slider does not automatically select the best K.")
    profiles = clean.groupby("Cluster", as_index=False).agg(Observations=("Observation ID","count"),
             Average_Passengers=("Passenger Count","mean"), Average_Trips=("Number of Tricycle Trips","mean"),
             Total_Passengers=("Passenger Count","sum"))
    profiles[["Average_Passengers","Average_Trips"]] = profiles[["Average_Passengers","Average_Trips"]].round(2)
    st.subheader("Cluster Profiles")
    st.dataframe(profiles, use_container_width=True, hide_index=True)
    st.plotly_chart(px.scatter(clean, x="Passenger Count", y="Number of Tricycle Trips", color=clean["Cluster"].astype(str),
                     hover_data=["Observation ID","Selected Area","Time Period"], title="K-Means Cluster Groups",
                     labels={"color":"Cluster"}), use_container_width=True)

# Module 3
with tabs[2]:
    st.subheader("Interactive Charts, Comparisons, and Drill-Down")
    area_summary = view.groupby("Selected Area", as_index=False).agg(Passengers=("Passenger Count","sum"), Trips=("Number of Tricycle Trips","sum"))
    st.plotly_chart(px.bar(area_summary, x="Selected Area", y="Passengers", text_auto=True, title="Passenger Demand by Area"), use_container_width=True)
    area_time = view.groupby(["Selected Area","Time Period"], as_index=False)["Passenger Count"].sum()
    st.plotly_chart(px.bar(area_time, x="Selected Area", y="Passenger Count", color="Time Period", barmode="group",
                           title="Compare Areas by Time Period"), use_container_width=True)
    drill_area = st.selectbox("Drill down to selected area", sorted(view["Selected Area"].astype(str).unique()))
    drill = view[view["Selected Area"].astype(str) == drill_area]
    st.write(f"{drill_area}: {len(drill)} records, {int(drill['Passenger Count'].sum())} passengers, {int(drill['Number of Tricycle Trips'].sum())} trips.")
    st.dataframe(drill[REQUIRED + ["Cluster"]], use_container_width=True, hide_index=True)

# Module 4
with tabs[3]:
    st.subheader("Interpretation and Insights")
    avg_p, avg_t = clean["Passenger Count"].mean(), clean["Number of Tricycle Trips"].mean()
    cp = clean.groupby("Cluster").agg(Observations=("Observation ID","count"), Passengers=("Passenger Count","mean"),
                                      Trips=("Number of Tricycle Trips","mean")).reset_index()
    for _, row in cp.iterrows():
        if row.Passengers >= avg_p and row.Trips >= avg_t:
            desc = "above-average passenger and trip activity"
        elif row.Passengers < avg_p and row.Trips < avg_t:
            desc = "below-average passenger and trip activity"
        elif row.Passengers >= avg_p:
            desc = "above-average passengers but below-average trips"
        else:
            desc = "below-average passengers but above-average trips"
        st.markdown(f"**Cluster {int(row.Cluster)}:** {int(row.Observations)} observations, mean {row.Passengers:.2f} passengers and {row.Trips:.2f} trips — {desc}.")
    ar = clean.groupby("Selected Area")["Passenger Count"].mean().sort_values(ascending=False)
    pr = clean.groupby("Time Period")["Passenger Count"].mean().sort_values(ascending=False)
    st.write(f"Highest average passenger count by area: **{ar.index[0]}** ({ar.iloc[0]:.2f} passengers per observation).")
    st.write(f"Highest average passenger count by time period: **{pr.index[0]}** ({pr.iloc[0]:.2f} passengers per observation).")
    st.caption("These are descriptive patterns in the uploaded data, not forecasts. Interpret them with the study's sampling limitations.")

# Module 5
with tabs[4]:
    st.subheader("Decision Support: Indicators and Possible Actions")
    st.write("Suggestions below are based on observed counts and are intended to support discussion, not automatically direct tricycle dispatch.")
    area_stats = clean.groupby("Selected Area", as_index=False).agg(Average_Passengers=("Passenger Count","mean"),
                   Average_Trips=("Number of Tricycle Trips","mean"), Observation_Count=("Observation ID","count")).sort_values("Average_Passengers", ascending=False)
    high, low = area_stats.iloc[0], area_stats.iloc[-1]
    period_stats = clean.groupby("Time Period")["Passenger Count"].mean().sort_values(ascending=False)
    st.markdown(f"- **Higher-demand area to monitor:** {high['Selected Area']} (average {high['Average_Passengers']:.2f} passengers per observation). Drivers/operators may review whether trip availability during observed busy intervals is adequate.")
    st.markdown(f"- **Lower observed-demand area:** {low['Selected Area']} (average {low['Average_Passengers']:.2f}). Review service coverage and observation counts before considering any change.")
    st.markdown(f"- **Time period to monitor:** {period_stats.index[0]} has the highest average passenger count ({period_stats.iloc[0]:.2f}). Consider collecting additional observations during this period.")
    st.markdown("- **Management action:** Share the area, time-period, and cluster summaries with drivers, operators, barangay officials, and relevant municipal personnel as supporting information for transport planning discussions.")
    st.dataframe(area_stats.round(2), use_container_width=True, hide_index=True)

# Module 6
with tabs[5]:
    st.subheader("Downloadable Reports and Summaries")
    summary = view.groupby("Selected Area", as_index=False).agg(Observation_Count=("Observation ID","count"),
             Total_Passengers=("Passenger Count","sum"), Total_Trips=("Number of Tricycle Trips","sum"),
             Average_Passengers=("Passenger Count","mean"))
    summary["Average_Passengers"] = summary["Average_Passengers"].round(2)
    st.dataframe(summary, use_container_width=True, hide_index=True)
    st.download_button("Download filtered observations (CSV)", view[REQUIRED+["Cluster"]].to_csv(index=False).encode(), "filtered_observations.csv", "text/csv")
    st.download_button("Download cluster profiles (CSV)", profiles.to_csv(index=False).encode(), "cluster_profiles.csv", "text/csv")
    st.download_button("Download K-Means evaluation (CSV)", evaluation.to_csv(index=False).encode(), "kmeans_evaluation.csv", "text/csv")
    st.download_button("Download area summary (CSV)", summary.to_csv(index=False).encode(), "area_summary.csv", "text/csv")

st.divider()
st.caption("Capstone dashboard prototype. Replace demonstration data with verified field observations before reporting research findings.")
