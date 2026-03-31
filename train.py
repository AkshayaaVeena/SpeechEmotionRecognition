# ----------------------------
# Imports
# ----------------------------
import os
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
import joblib
def extract_features(file_path):
    """
    Extract MFCC, Chroma, and Mel features from audio.
    Returns a fixed-size numpy array for ML input.
    """
    audio, sr = librosa.load(file_path, duration=3, offset=0.5)

    # MFCC features
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    mfcc_scaled = np.mean(mfcc.T, axis=0)

    # Chroma features
    chroma = np.mean(librosa.feature.chroma_stft(y=audio, sr=sr).T, axis=0)

    # Mel spectrogram
    mel = np.mean(librosa.feature.melspectrogram(y=audio, sr=sr).T, axis=0)

    # Combine all features into a single vector
    return np.concatenate([mfcc_scaled, chroma, mel])
emotion_map = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
    "08": "surprised"
}

dataset_path = "dataset/"

X, y = [], []

for root, dirs, files in os.walk(dataset_path):
    for file in files:
        if file.endswith(".wav"):
            emotion_code = file.split("-")[2]
            if emotion_code in emotion_map:
                label = emotion_map[emotion_code]
                file_path = os.path.join(root, file)
                features = extract_features(file_path)
                X.append(features)
                y.append(label)

X = np.array(X)
y = np.array(y)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=1000, solver='adam')
model.fit(X_train, y_train)
accuracy = model.score(X_test, y_test)
print(f"Test Accuracy: {accuracy*100:.2f}%")
joblib.dump(model, "ser_model.pkl")
print("Model saved as ser_model.pkl")