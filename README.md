# retail-analytics-big-data

![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python)
![PySpark](https://img.shields.io/badge/PySpark-3.4-orange?style=flat-square&logo=apachespark)
![Plotly](https://img.shields.io/badge/Plotly-5.x-3F4F75?style=flat-square&logo=plotly)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28-FF4B4B?style=flat-square&logo=streamlit)

> CS226 Big Data Management · UC Riverside

A full big-data analytics pipeline for retail strategy — from raw transactions to a live dashboard with customer segments, churn predictions, CLV scores, and regional sales forecasts.

---

## What does this actually do?

**1. Customer Segmentation** — Runs K-Means on RFM scores (Recency, Frequency, Monetary) to split your customer base into four buckets: High-Value, Occasional Shoppers, Budget-Conscious, and Inactive. Tells you who's worth retaining vs. who's already gone.

**2. Churn Prediction** — Two-stage pipeline. First a K-Means pass flags behaviorally dormant customers. Then a Random Forest classifier puts a probability on each customer churning. Output is an at-risk list with tiered retention strategies already attached.

**3. CLV Estimation** — Random Forest regression predicts how much revenue each customer will generate over a forward window. Customers get bucketed into Platinum / Gold / Silver / Bronze tiers so marketing can prioritize spend.

**4. Location Analysis** — PySpark Linear Regression models the relationship between regional factors (income, population density) and sales volume. Geopandas maps the results so you can actually see coastal vs. inland performance differences.

**5. Sales Forecasting** — Decision Tree Regressor trained on historical daily sales with lag features, rolling averages, and seasonal signals. Produces region-level predictions you can actually hand to a merchandising team.

---

## Setup

### 1. Clone

```bash
git clone https://github.com/<your-username>/retail-analytics-big-data.git
cd retail-analytics-big-data
```

### 2. Install dependencies

Python 3.10+ recommended. A virtual environment is strongly suggested.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

PySpark requires Java 8 or 11. Check with `java -version`. If you don't have it:

```bash
# macOS
brew install openjdk@11

# Ubuntu/Debian
sudo apt install openjdk-11-jdk
```

### 3. Download the dataset

Get the dataset from Kaggle (free account required):
**[Retail Analysis Large Dataset](https://www.kaggle.com/datasets/sahilprajapati143/retail-analysis-large-dataset/data)**

Place the CSV at:

```
data/retail_data.csv
```

### 4. Run the pipeline

Run each module in order — each one writes Parquet output that the next one reads:

```bash
python src/data_processing.py        # Clean + RFM features
python src/customer_segmentation.py  # K-Means segments
python src/churn_prediction.py       # Churn labels + RF classifier
python src/clv_estimation.py         # CLV scores
python src/location_analysis.py      # Geo regression + GeoJSON
python src/sales_forecasting.py      # Sales forecast
```

Processed data lands in `data/processed/`.

---

## Launch the dashboard

```bash
streamlit run app/dashboard.py
```

Opens at `http://localhost:8501`. The sidebar lets you switch between pages.
Pages gracefully degrade — if a module hasn't been run yet they tell you exactly what to run.

---

## Results

| Module | Metric | Target |
|---|---|---|
| Customer Segmentation | Silhouette Score | 0.72 |
| Churn Prediction | Accuracy | 84% |
| Churn Prediction | F1-Score | 80% |
| CLV Estimation | R² | 0.86 |
| CLV Estimation | MAPE | 12.5% |
| Location Analysis | RMSE | 0.79 |
| Sales Forecasting | MAE | $5,200 |

---

## Project structure

```
retail-analytics-big-data/
├── data/                        # Raw + processed data (gitignored)
├── src/
│   ├── data_processing.py       # ETL: clean, RFM, normalize, partition
│   ├── customer_segmentation.py # K-Means on RFM
│   ├── churn_prediction.py      # RF classifier for churn
│   ├── clv_estimation.py        # RF regression for CLV
│   ├── location_analysis.py     # Linear regression + Geopandas
│   ├── sales_forecasting.py     # Decision Tree sales forecast
│   └── visualization.py        # All Plotly/Folium chart functions
├── app/
│   └── dashboard.py             # Streamlit multi-page dashboard
├── notebooks/
│   └── exploratory_analysis.ipynb
├── requirements.txt
└── README.md
```

---

## Tech stack

- **PySpark + MLlib** — distributed processing, all ML models
- **Pandas / NumPy / SciPy** — local data wrangling and stats
- **Geopandas + Folium** — geospatial mapping
- **Plotly** — interactive charts throughout
- **Streamlit** — dashboard frontend

---

*This was a university project built for CS226 Big Data Management at UC Riverside.*
