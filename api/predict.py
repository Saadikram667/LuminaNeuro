import io
import os

import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, request
from PIL import Image

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model", "best_brain_tumor_model.onnx")
session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name

labels = {0: "glioma", 1: "meningioma", 2: "notumor", 3: "pituitary"}


@app.route("/api/predict", methods=["POST"])
@app.route("/predict", methods=["POST"])  # the vercel.json rewrite keeps the original path
def predict():
    if "mri" not in request.files:
        return jsonify({"error": "No MRI file uploaded"})

    try:
        img = Image.open(io.BytesIO(request.files["mri"].read())).convert("RGB").resize((224, 224))
        # EfficientNet's preprocess_input is a no-op (rescaling lives inside the model): raw 0-255 floats.
        x = np.expand_dims(np.asarray(img, dtype="float32"), 0)
        pred = session.run(None, {input_name: x})[0][0]
        confidence = float(pred.max() * 100)
        label = labels[int(pred.argmax())]
        is_tumor = label != "notumor"

        return jsonify({
            "tumorDetected": is_tumor,
            "tumorType": label.capitalize() if is_tumor else "None Detected",
            "confidence": f"{confidence:.2f}%",
            "riskLevel": ("CRITICAL" if confidence >= 90 else "ELEVATED") if is_tumor else "MINIMAL",
        })
    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({"error": "Failed to process image on server."})
