from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd

app = Flask(__name__)
CORS(app)  # allows your chatbot frontend to call this API from a browser

# Load everything we saved from the notebook
model = joblib.load('house_price_model.pkl')
model_columns = joblib.load('model_columns.pkl')
valid_cities = joblib.load('valid_cities.pkl')
valid_locations = joblib.load('valid_locations.pkl')
amenity_columns = joblib.load('amenity_columns.pkl')

@app.route('/cities', methods=['GET'])
def get_cities():
    return jsonify(valid_cities)

@app.route('/locations', methods=['GET'])
def get_locations():
    return jsonify(valid_locations)

from flask import render_template

@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')
@app.route('/predict', methods=['POST'])
def predict():
    data = request.json

    city = data.get('city')
    location = data.get('location')
    bedrooms = data.get('bedrooms')
    area = data.get('area')
    amenities = data.get('amenities', {})  # e.g. {"CarParking": 1, "Gymnasium": 0, ...}

    # Basic validation
    if not city or not location or bedrooms is None or area is None:
        return jsonify({"error": "Missing required fields: city, location, bedrooms, area"}), 400

    if city not in valid_cities:
        return jsonify({"error": f"Invalid city. Must be one of {valid_cities}"}), 400

    # Unknown/rare locations fall back to 'other', same as in training
    if location not in valid_locations:
        location = 'other'

    # Start with a row of all zeros matching the model's expected columns
    input_data = pd.DataFrame(0, index=[0], columns=model_columns)

    # Fill in the numeric features
    input_data['Area'] = area
    input_data['No. of Bedrooms'] = bedrooms

    # Fill in amenities (default 0 if chatbot didn't ask about one)
    for col in amenity_columns:
        input_data[col] = amenities.get(col, 0)

    # Flip the matching one-hot columns to 1
    city_col = f'City_{city}'
    if city_col in input_data.columns:
        input_data[city_col] = 1  # if not found, it's the dropped reference city - leave as all zeros

    location_col = f'Location_grouped_{location}'
    if location_col in input_data.columns:
        input_data[location_col] = 1

    predicted_price = model.predict(input_data)[0]

    return jsonify({
        "predicted_price": round(predicted_price),
        "predicted_price_formatted": f"₹{predicted_price:,.0f}",
        "input_used": {"city": city, "location": location, "bedrooms": bedrooms, "area": area, "amenities": amenities}
    })
if __name__ == '__main__':
    app.run(debug=True, port=5000)