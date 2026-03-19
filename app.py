from flask import Flask, request, jsonify
import joblib
from train import extract_features

app = Flask(__name__)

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