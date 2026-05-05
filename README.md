# 🏨 Hotel Price Prediction System

> **Production-ready ML pipeline + Beautiful Streamlit Dashboard for hotel price intelligence**

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red?logo=streamlit)
![XGBoost](https://img.shields.io/badge/XGBoost-✓-orange)
![LightGBM](https://img.shields.io/badge/LightGBM-✓-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📋 Project Overview

An end-to-end machine learning system that:
- **Auto-detects** your CSV and target price column
- **Trains 6 regression models** and selects the best automatically
- **Segments hotels** into 4 meaningful clusters (Luxury, Business, Budget, Seasonal)
- **Generates a stunning Streamlit dashboard** with 5 pages of insights
- **Exports Power BI-ready CSVs** for executive reporting

---

## 🛠 Tech Stack

| Layer | Tools |
|-------|-------|
| Data Processing | Pandas, NumPy, Scikit-learn |
| Machine Learning | LinearRegression, RandomForest, GradientBoosting, XGBoost, LightGBM |
| Visualization | Plotly, Seaborn, Matplotlib |
| Dashboard | Streamlit |
| Model Persistence | Joblib |
| Clustering | KMeans (scikit-learn) |

---

## 📁 Project Structure

```
hotel-price-prediction/
├── data/
│   ├── raw/              ← Place your CSV here
│   └── processed/        ← Auto-generated cleaned data
├── models/               ← Saved ML models (.pkl)
├── notebooks/
│   └── EDA.ipynb         ← Exploratory Data Analysis
├── src/
│   ├── preprocess.py     ← Data cleaning & encoding
│   ├── train.py          ← Model training (6 models)
│   ├── predict.py        ← Price scoring & categories
│   └── segment.py        ← KMeans hotel segmentation
├── dashboard/
│   ├── app.py            ← Streamlit dashboard
│   └── README_POWERBI.md ← Power BI guide
├── exports/              ← CSV exports + charts
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Installation
venv\Scripts\activate
### 1. Clone / Download the project
```bash
git clone https://github.com/yourname/hotel-price-prediction
cd hotel-price-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Place your CSV
```
Copy your hotel dataset CSV into:  data/raw/
(e.g. data/raw/hotel_bookings.csv)
```

### 4. Run the full pipeline
```bash
python src/preprocess.py   # Clean & encode data
python src/train.py        # Train & select best model
python src/predict.py      # Score all hotels
python src/segment.py      # Cluster into segments
```

### 5. Launch the dashboard
```bash
streamlit run dashboard/app.py
```

---

## 📊 Dashboard Pages

| Page | Description |
|------|-------------|
| 🏠 Overview | KPI cards, donut chart, price distribution |
| 📋 Predictions Table | Filter, sort, download predictions |
| 🧩 Customer Segments | Cluster pie chart + scatter plot |
| 🔮 Predict New Hotel | Dynamic form → instant price prediction |
| 📊 Model Performance | R², RMSE, MAE comparison + feature importance |

---

## 🎯 Target Column Auto-Detection

The system will automatically detect your price column if it's named:

`price`, `rate`, `adr`, `cost`, `room_price`, `avg_price`, `avg_price_per_night`, `total_price`, `daily_rate`

Otherwise, the last numeric column is used. Rename your column to `price` for best results.

---

## 📸 Screenshots

| Overview | Predictions | Segments |
|----------|-------------|----------|
| *(screenshot)* | *(screenshot)* | *(screenshot)* |

| Predict New Hotel | Model Performance |
|-------------------|-------------------|
| *(screenshot)* | *(screenshot)* |

---

## 🔮 How to Use with a New Dataset

1. Drop your CSV into `data/raw/`
2. Make sure price column is named `price`, `adr`, or `rate`
3. Re-run the pipeline (4 commands above)
4. Refresh the Streamlit dashboard

The system handles:
- Mixed types (e.g. "₹1,200" → 1200.0)
- Missing values (median/mode imputation)
- Categorical encoding (LabelEncoder)
- ID column removal

---

## 📈 Business Value

- 💰 **Revenue optimization**: Identify under-priced and over-priced properties
- 🎯 **Market segmentation**: Tailor marketing per segment
- 📊 **Data-driven decisions**: Replace gut feeling with ML predictions
- ⚡ **Real-time pricing**: Instant prediction for new hotels

---

## 📄 License

MIT License — free to use, modify, and distribute.
