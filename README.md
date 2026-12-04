# Tricycle Passenger Demand Dashboard

Research title: **Data Mining Tricycle Passenger Demand Patterns Across Selected Areas of Bunawan, Agusan del Sur Using K-Means Clustering**

## Six required dashboard modules
1. **Data Exploration** — dataset overview, summary statistics, trends, distributions, and missing-value analysis.
2. **Data Mining Analysis** — K-Means clustering, cluster profiles, Elbow Method, and Silhouette Score.
3. **Interactive Visualization** — dynamic charts, filters for area/date/time/cluster, comparisons, and area drill-down.
4. **Interpretation and Insights** — explanations of area, time-period, and cluster patterns.
5. **Decision Support** — observed-demand indicators and possible management actions.
6. **Reporting** — downloadable observations, cluster profiles, model evaluation, and area summaries.

## Required CSV headers
`Observation ID`, `Date of Observation`, `Selected Area`, `Time Period`, `Observation Interval`, `Passenger Count`, `Number of Tricycle Trips`

The app uses Passenger Count and Number of Tricycle Trips as the numerical clustering variables. Area and Time Period are used for filtering and interpretation. Missing required values, invalid dates, and negative numeric counts are excluded from cleaned analysis. Missing-value counts are shown before cleaning.

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Run `pip install -r requirements.txt`
4. Run `streamlit run app.py`
5. Open the local URL printed in the terminal (usually http://localhost:8501).

## Upload to GitHub
1. Extract this ZIP file on your computer.
2. In your GitHub repository, choose **Add file → Upload files**.
3. Upload `app.py`, `requirements.txt`, `README.md`, and `.gitignore` directly into the repository root.
4. Do not upload only the ZIP file. Commit the uploaded files to the `main` branch.

## Deploy to Streamlit Community Cloud
1. Visit https://share.streamlit.io/ and sign in with GitHub.
2. Create/deploy an app and select your repository and `main` branch.
3. Set **Main file path** to `app.py` if it is at the repository root.
4. Click Deploy. If the app file is inside a folder, use its relative path, such as `folder-name/app.py`.

## Important data note
Without an uploaded CSV, the app uses artificial demonstration data so you can test the interface. It is **not actual field data from Bunawan** and must not be presented as research findings. Upload verified observation records before interpreting results for your capstone.

K-Means is an unsupervised clustering method, not a passenger-demand forecasting model. Use the Elbow Method and Silhouette Score to justify the selected K and discuss sample limitations when making recommendations.
