# Smart Bike Demand Prediction

Predicting hourly bike-sharing rental demand (`cnt`) from weather conditions, seasonal and calendar patterns, and leakage-free historical demand features using the UCI Bike Sharing dataset.

## Project Structure

```text
Smart_Bike_Demand_Prediction/
├── README.md
├── .gitignore
└── Smart_Bike_Demand_Prediction/
    ├── Smart_Bike_Demand_Prediction.ipynb   # End-to-end EDA, feature engineering, modeling & evaluation
    ├── data/
    │   └── hour.csv                         # UCI Bike Sharing hourly dataset (17,379 rows, 17 columns)
    ├── random_forest_bike_demand_model.pkl  # Tuned RandomForestRegressor saved with joblib
    └── model_features.pkl                   # Ordered list of 23 selected feature names
```

## Dataset & Exploratory Analysis

- **Source:** UCI Bike Sharing Dataset (`Smart_Bike_Demand_Prediction/data/hour.csv`)
- **Size:** 17,379 hourly records across 17 columns (`2011-01-01 00:00:00` to `2012-12-31 23:00:00`), with 0 missing values and 0 duplicate rows.
- **Target Variable:** `cnt` (total hourly bike rentals; min `1`, median `142`, mean `189.46`, max `977`). The `casual` and `registered` columns are excluded from features to avoid target leakage.
- **Key EDA Insights:**
  - **Hourly peaks:** Commuter spikes around **8:00 AM** (~359 avg rentals) and **5:00 PM** (~461 avg rentals), with lowest demand around **4:00 AM** (~6.4 avg rentals).
  - **Seasonality:** Highest average demand in **Fall** (~236), followed by **Summer** (~208), **Winter** (~199), and **Spring** (~111).
  - **Weather impact:** Clear weather averages ~205 rentals vs. ~175 for mist/cloudy, ~112 for light rain/snow, and ~74 for heavy rain/snow.

## Feature Engineering

To build accurate lag and rolling statistics without leaking future values or shifting across timeline gaps:

1. Combined `dteday` and `hr` into a chronological `datetime` index and reindexed onto a complete hourly grid (`17,544` timestamps, identifying `165` missing hours).
2. **Calendar Features:** `year`, `month`, `day`, `hour`, `day_of_week`, `day_of_year`, `is_weekend`.
3. **Cyclical Encodings:** `hour_sin`, `hour_cos`, `month_sin`, `month_cos`.
4. **Lag Features:** `lag_1` (1 hour), `lag_24` (24 hours), `lag_168` (1 week / 168 hours).
5. **Shifted Rolling Averages (shifted by 1 hour):** `rolling_mean_3`, `rolling_mean_24`, `rolling_mean_168`.

After dropping rows with missing historical lag/rolling values, the final modeling dataset contains **11,840 rows** and **23 selected features**, split chronologically (80/20):
- **Training set:** 9,472 samples (`2011-04-04 05:00:00` to `2012-08-24 21:00:00`)
- **Testing set:** 2,368 samples (`2012-08-24 22:00:00` to `2012-12-24 03:00:00`)

## Model Comparison & Results

All models are evaluated on the chronological hold-out test set:

| Model / Baseline | MAE | RMSE | R² Score |
| :--- | :---: | :---: | :---: |
| Previous Hour Baseline (`lag_1`) | 88.94 | 134.04 | 0.6455 |
| Weekly Seasonal Baseline (`lag_168`) | 61.39 | 105.69 | 0.7796 |
| Linear Regression | 52.80 | 78.15 | 0.8795 |
| Random Forest (Weather & Calendar only, 17 features) | 49.79 | 78.02 | 0.8799 |
| Decision Tree (`max_depth=12`, `min_samples_leaf=5`) | 44.74 | 73.98 | 0.8920 |
| Random Forest (Original, 23 features) | 34.36 | 56.29 | 0.9375 |
| **Tuned Random Forest (`GridSearchCV` + `TimeSeriesSplit`)** | **34.21** | **55.40** | **0.9394** |

- **3-Fold `TimeSeriesSplit` CV (Original RF):** Mean MAE `34.66`, Mean RMSE `56.73`, Mean R² `0.8977`.
- **Best Hyperparameters:** `n_estimators=200`, `max_depth=15`, `min_samples_leaf=2`, `max_features=0.7` (CV MAE `34.07`).
- **Demand-wise Performance (Peak threshold = 305.0, 75th percentile of training `cnt`):**
  - Normal Demand (1,545 test records): **MAE 22.36**
  - Peak Demand (823 test records): **MAE 56.45**

## Getting Started

### Prerequisites

- Python 3.9+
- Core packages: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `joblib`, `jupyter`

Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

### Running the Notebook

1. Clone the repository:
   ```bash
   git clone https://github.com/Sushanty6767/Smart_Bike_Demand_Prediction.git
   cd Smart_Bike_Demand_Prediction/Smart_Bike_Demand_Prediction
   ```
2. Launch Jupyter and open `Smart_Bike_Demand_Prediction.ipynb`:
   ```bash
   jupyter notebook Smart_Bike_Demand_Prediction.ipynb
   ```

### Loading the Saved Model

```python
import joblib
import pandas as pd

model = joblib.load("Smart_Bike_Demand_Prediction/random_forest_bike_demand_model.pkl")
features = joblib.load("Smart_Bike_Demand_Prediction/model_features.pkl")

# Provide a DataFrame with the 23 columns in `features`
# predictions = model.predict(input_df[features])
```
