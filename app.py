from predict import predict_image
from main import main

import os
from shutil import copyfileobj
from typing import List
from fastapi import (
    FastAPI, 
    UploadFile, 
    File,
)
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse


UPLOAD_FOLDER = "uploads/original"
PROCESSED_FOLDER = "uploads/processed"

os.makedirs(UPLOAD_FOLDER,exist_ok=True)
os.makedirs(PROCESSED_FOLDER,exist_ok=True)

app = FastAPI()
main()

app.mount("/uploads",StaticFiles(directory="uploads"),name="uploads")

@app.get("/ui")
def ui():
    return FileResponse("static/index.html")

@app.get("/")
def home():
    return {
        "message": "Welcome to the Handwritten Digit Recognition API",
    }

@app.post("/predict")
def predict(file: UploadFile = File(...)):
    org_path = os.path.join(UPLOAD_FOLDER,file.filename)

    with open(org_path,'wb') as buf:
        copyfileobj(file.file,buf)
    prediction,confidence,processed_img = predict_image(org_path)

    processed_path = os.path.join("uploads","processed",file.filename)
    processed_img.save(processed_path)

    print(
        f"""
        OUTPUT:
            "filename":{file.filename}
            "prediction":{prediction}
            "confidence score":{round(confidence * 100, 2)}
            "original_img":"http://127.0.0.1:8000/uploads/original/{file.filename}"
            "processed_img":"http://127.0.0.1:8000/uploads/processed/{file.filename}"
        """
    )
    
    return {
        "filename":file.filename,
        "prediction":prediction,
        "confidence_score": round(confidence * 100, 2),
        "original_image": f"/uploads/original/{file.filename}",
        "processed_image": f"/uploads/processed/{file.filename}"
    }

@app.post("/predict-multiple")
def predict_multiple(files: List[UploadFile] = File(...)):
    res = []
    for file in files:
        path = os.path.join(UPLOAD_FOLDER, file.filename)

        with open(path, "wb") as buffer:
            copyfileobj(file.file, buffer)

        prediction, confidence, processed_img = predict_image(path)

        processed_path = os.path.join(PROCESSED_FOLDER, file.filename)
        processed_img.save(processed_path)
        
        res.append({
            "filename":file.filename,
            "prediction":prediction,
            "confidence_score": round(confidence * 100, 2),
            "original_image": f"/uploads/original/{file.filename}",
            "processed_image": f"/uploads/processed/{file.filename}"
        })
    print(res)

    return res