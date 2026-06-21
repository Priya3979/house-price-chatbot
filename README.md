# 🏠 Home Price Predictor — AI Chatbot

A conversational chatbot that estimates home prices across 6 major Indian cities using a machine learning model trained on real housing data. Built end-to-end: data cleaning, model training, a Flask REST API, and a chat-based frontend — fully deployed and live.

**Live demo:** https://house-price-chatbot.onrender.com
*(Free hosting tier — first load may take ~50s if the server has been idle)*

## How it works

The chatbot asks a few quick questions (city, neighborhood, BHK, square footage, and a few amenities like parking/security/gym), sends those answers to a Flask API, which feeds them into a trained Random Forest Regression model and returns an estimated price.

## Tech stack

- **Data & modeling:** Python, pandas, scikit-learn (trained in Google Colab)
- **Backend:** Flask, Gunicorn
- **Frontend:** HTML/CSS/JavaScript (vanilla, no framework)
- **Deployment:** Render (backend + frontend served together)
- **Dataset:** [Metropolitan Cities House Price Dataset (Kaggle)](https://www.kaggle.com/datasets/tusharpaul2001/house-price-prediction) — ~33,000 listings across Bangalore, Mumbai, Delhi, Chennai, Kolkata, and Hyderabad

## Model performance

- **R² score:** 0.315
- **Mean Absolute Error:** ~₹33.8 lakh

Area and location dominate the model's predictions (feature importance ~0.47 and ~0.40 of total combined), while amenities like parking, security, and gym access have a smaller but measurable effect. The relatively modest R² reflects the inherent noise in real estate listing data and the limited feature set (no property age, floor number, or condition data was available) — documented honestly rather than overstated.

## Pipeline / what I built

1. Combined and cleaned 6 separate city datasets (~33K rows, 40 columns each)
2. Handled high-cardinality categorical data (1,776 unique locations) by grouping rare locations into an "other" bucket
3. Removed statistical outliers in price-per-sqft, grouped by city + location
4. One-hot encoded city and location into ~515 features
5. Trained and compared Linear Regression vs. Random Forest, diagnosing why the linear model underperformed (inability to capture location × feature interactions)
6. Iterated on the Random Forest (added amenity features, tuned tree count/depth for both accuracy and deployability — reduced model file size from 133MB to 8MB with no accuracy loss)
7. Built a Flask REST API (`/predict`, `/cities`, `/locations` endpoints)
8. Built a chat-based frontend that walks the user through input collection
9. Deployed the full stack on Render, version-controlled with Git/GitHub

## Known limitations / next steps

- Location input is free-text and doesn't handle typos (falls back silently to a generic "other" category) — a dropdown or fuzzy-matching would fix this
- Limited feature set (no property age, floor, furnishing status, or exact condition)
- Free hosting tier means the server sleeps after inactivity, causing a cold-start delay

## Running locally

```bash
git clone https://github.com/Priya3979/house-price-chatbot.git
cd house-price-chatbot
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then visit `http://127.0.0.1:5000`