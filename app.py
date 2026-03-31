from flask import Flask, request, jsonify
from flask_cors import CORS   # ✅ ADD THIS
import joblib
from train import extract_features

app = Flask(__name__)
CORS(app)   # ✅ VERY IMPORTANT LINE

model = joblib.load("ser_model.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("audio")
    if not file:
        return jsonify({"error": "No audio file provided"}), 400

    file_path = "temp.wav"
    file.save(file_path)

    features = extract_features(file_path).reshape(1, -1)
    emotion = model.predict(features)[0]

    return jsonify({"emotion": emotion})

if __name__ == "__main__":
    app.run(debug=True)