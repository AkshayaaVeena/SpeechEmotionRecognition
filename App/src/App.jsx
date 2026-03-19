import React, { useState } from "react";

export default function AudioUpload() {
  const [file, setFile] = useState(null);
  const [emotion, setEmotion] = useState("");

  const handleUpload = async () => {
    const formData = new FormData();
    formData.append("audio", file);

    const res = await fetch("http://127.0.0.1:5000/predict", {
      method: "POST",
      body: formData
    });
    const data = await res.json();
    setEmotion(data.emotion);
  };

  return (
    <div>
      <input type="file" accept="audio/*" onChange={e => setFile(e.target.files[0])} />
      <button onClick={handleUpload}>Predict Emotion</button>
      {emotion && <p>Predicted Emotion: {emotion}</p>}
    </div>
  );
}