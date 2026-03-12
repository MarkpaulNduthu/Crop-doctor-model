from fastapi import FastAPI, UploadFile, File
import tensorflow as tf
import numpy as np
from PIL import Image
import io
from tensorflow.keras.applications.efficientnet import preprocess_input

app = FastAPI(title="Crop Doctor API")

MODEL_PATH = "app/model/crop-doctor-full.keras"

model = tf.keras.models.load_model(MODEL_PATH,custom_objects={'preprocess_input': preprocess_input})

class_names = [
    "Bean_Angular_Leaf_Spot",
    "Bean_Rust",
    "Bean_healthy",
    "Maize_Blight",
    "Maize_Common_Rust",
    "Maize_Gray_Leaf_Spot",
    "Maize_Healthy"
]

IMG_SIZE = 224


def preprocess_image(image):
    image = image.resize((IMG_SIZE, IMG_SIZE))
    img = np.array(image)
    img = np.expand_dims(img, axis=0)
    img = tf.keras.applications.efficientnet.preprocess_input(img)
    return img


@app.get("/")
def health():
    return {"status": "Crop Doctor API running"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    contents = await file.read()

    image = Image.open(io.BytesIO(contents)).convert("RGB")

    processed = preprocess_image(image)

    predictions = model.predict(processed)

    predicted_class = class_names[np.argmax(predictions)]
    confidence = float(np.max(predictions))

    return {
        "prediction": predicted_class,
        "confidence": confidence
    }