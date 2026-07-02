# Solar + BESS Unit Economics

Streamlit app modelling rooftop solar and battery storage economics for an upper-end urban household in Gujarat, India.

## What it does

Compares three scenarios over a 25-year project life:

| Scenario | Description |
|----------|-------------|
| **S1** | Solar only, flat tariff, net billing export |
| **S2** | Solar + battery (charges from solar only), flat tariff |
| **S3** | Same as S2 with time-of-day (ToD) pricing |

**Fixed system sizing:** 3.27 kWp solar (6 × 545 W panels) · 5 kWh battery

**Fixed load profile:** 1–2 ACs + water heater · 5,500 kWh/yr · peak-to-solar ratio 3.8×  
Winter (Jan–Feb) adds a morning peak; Mar–Dec use the summer profile.

Outputs include IRR, simple payback, lifetime bill savings, cash-flow charts, battery degradation, monthly savings breakdown (S3), and tornado sensitivity.

## Run locally

```bash
cd RTS+Bess
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run solar_bess_economics.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`).

## Deploy (Streamlit Community Cloud)

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. **New app** → select this repo → main file: `solar_bess_economics.py`
4. Deploy. You get a public URL like `https://your-app.streamlit.app`.

## Project structure

```
solar_bess_economics.py   # App entry point (UI + simulation)
requirements.txt          # Python dependencies
```

## Requirements

- Python 3.10+
- See `requirements.txt` for packages (Streamlit, Plotly, NumPy, pandas, matplotlib, seaborn, scipy, numpy-financial)
