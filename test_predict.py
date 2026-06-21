import requests

response = requests.post('http://127.0.0.1:5000/predict', json={
    "city": "Bangalore",
    "location": "Whitefield",
    "bedrooms": 3,
    "area": 1500,
    "amenities": {"CarParking": 1, "24X7Security": 1, "LiftAvailable": 1, "Gymnasium": 0, "SwimmingPool": 0}
})

print(response.json())