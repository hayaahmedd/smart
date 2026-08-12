# ⚙️ Smart Manufacturing — Predictive Maintenance

A Streamlit app that predicts whether an industrial machine requires maintenance,
based on a leakage-safe LightGBM model trained on sensor data (temperature, vibration,
humidity, pressure, predicted remaining life).

Original analysis (EDA, encoding, Logistic Regression / Random Forest / LightGBM /
Stacking comparison) lives in `notebook/smart_manufacturing_final_organized.py`.
This app deploys the LightGBM model, which gave the best balance of accuracy and
deployment size.

## Features

- 🔮 **Single prediction** — move sliders for live sensor readings, get an instant
  maintenance-required prediction with probability gauge
- 📊 **Batch upload** — score a whole CSV of machines at once, download results
- 📈 Feature importance chart
- ℹ️ Model card with performance metrics

## Run locally

```bash
git clone https://github.com/<your-username>/predictive-maintenance-app.git
cd predictive-maintenance-app
pip install -r requirements.txt

# (optional) retrain the model on data/smart_manufacturing_data.csv
python train_model.py

streamlit run app.py
```

## Project structure

```
├── app.py                  # Streamlit app
├── train_model.py          # Trains & saves model/model.pkl
├── requirements.txt
├── .streamlit/config.toml  # Theme
├── data/                   # Training CSV
├── model/                  # Saved model (model.pkl)
└── notebook/                # Original analysis script
```

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. New app → select this repo → main file: `app.py`
4. Deploy

## Model

- Algorithm: LightGBM (`class_weight='balanced'`, tuned via `RandomizedSearchCV` +
  `TimeSeriesSplit`)
- Split: chronological — first two months train, final month test (no random shuffling)
- Features: `temperature`, `vibration`, `humidity`, `pressure`, `predicted_remaining_life`
- Excluded as leakage: `machine_status`, `failure_type`, `anomaly_flag`, `downtime_risk`
