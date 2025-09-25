from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load('eurovision_model.pkl')
FEATURES = ['energy', 'acousticness', 'danceability', 'tempo', 'speechiness']

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    input_features = [float(data.get(feat, 0)) for feat in FEATURES]
    prediction = model.predict([input_features])[0]
    return jsonify({'predicted_points': round(float(prediction), 2)})

if __name__ == '__main__':
    app.run(debug=True)

