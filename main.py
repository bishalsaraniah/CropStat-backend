import os
import json
import numpy as np
from PIL import Image
from io import BytesIO
import tensorflow as tf
from dotenv import load_dotenv
import google.generativeai as genai
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import JSONResponse
from typing import Optional
import uvicorn
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware


# Load environment variables
load_dotenv()

# FastAPI App
app = FastAPI(
    title="Crop Disease Detection API",
    description="API for detecting crop diseases and providing treatment recommendations",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Get API key from environment variables
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
else:
    print("Warning: GEMINI_API_KEY not found in environment variables")

# Set working directory
working_dir = os.path.dirname(os.path.abspath(__file__))

# List of crop models
CROP_MODELS = ["apple", "corn", "cherry", "peach", "pepper", "potato", "strawberry", "grape", "tomato"]

# Global variables to store loaded models and class indices
loaded_models = {}
all_class_indices = None

# Response models
class PredictionResponse(BaseModel):
    crop_type: str
    detected_disease: str
    confidence: float
    treatment_recommendations: str
    status: str

class ErrorResponse(BaseModel):
    error: str
    status: str

# Load model function
def load_model(crop_name: str):
    """Load a specific crop model"""
    if crop_name in loaded_models:
        return loaded_models[crop_name]
    
    model_path = os.path.join(working_dir, f"model/{crop_name}.h5")
    if os.path.exists(model_path):
        model = tf.keras.models.load_model(model_path)
        loaded_models[crop_name] = model
        return model
    else:
        return None

# Load class indices
def load_class_indices():
    """Load class indices for all crops"""
    global all_class_indices
    if all_class_indices is None:
        indices_path = os.path.join(working_dir, "class_indices.json")
        if os.path.exists(indices_path):
            with open(indices_path, 'r') as f:
                all_class_indices = json.load(f)
        else:
            all_class_indices = {}
    return all_class_indices

# Function to preprocess image
def load_and_preprocess_image(image_bytes: bytes, target_size=(224, 224)):
    """Preprocess image for model prediction"""
    try:
        img = Image.open(BytesIO(image_bytes))
        img = img.convert('RGB')  # Ensure RGB format
        img = img.resize(target_size)
        img_array = np.array(img)
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
        img_array = img_array.astype('float32') / 255.  # Normalize
        return img_array, img
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing image: {str(e)}")

# Function to predict the class
def predict_image_class(model, image_bytes: bytes, crop_name: str, all_indices: dict):
    """Predict disease class from image"""
    if all_indices is None or crop_name not in all_indices:
        raise HTTPException(status_code=400, detail=f"Class indices not found for crop: {crop_name}")
    
    # Get the class indices specific to the selected crop
    crop_indices = all_indices[crop_name]
    preprocessed_img, original_img = load_and_preprocess_image(image_bytes)
    predictions = model.predict(preprocessed_img)
    predicted_class_index = np.argmax(predictions, axis=1)[0]
    confidence = float(np.max(predictions))
    
    # Convert to string since JSON keys are strings
    predicted_class_key = str(predicted_class_index)
    if predicted_class_key in crop_indices:
        return crop_indices[predicted_class_key], confidence, original_img
    else:
        raise HTTPException(status_code=400, detail=f"Unknown class index: {predicted_class_index}")

# Function to get treatment recommendations from Gemini
def get_treatment_recommendation(crop_type: str, disease_name: str, image: Optional[Image.Image] = None):
    """Get treatment recommendations using Gemini AI"""
    try:
        if not GEMINI_API_KEY:
            return "GEMINI_API_KEY not found in environment variables. Please configure your API key."
        
        # Configure the model
        model = genai.GenerativeModel('gemini-1.5-flash')
        
        # Prepare the prompt
        prompt = f"Provide detailed treatment recommendations for {disease_name} in {crop_type} plants. Include:" + \
                 "\n1. Brief description of the disease" + \
                 "\n2. Chemical treatments (conventional)" + \
                 "\n3. Organic treatments" + \
                 "\n4. Preventive measures" + \
                 "\n5. Environmental conditions to avoid"
        
        # If we have an image, use multimodal capabilities
        if image:
            # Convert PIL image to bytes for Gemini
            img_byte_arr = BytesIO()
            image.save(img_byte_arr, format='JPEG')
            img_byte_arr = img_byte_arr.getvalue()
            
            response = model.generate_content([prompt, {"mime_type": "image/jpeg", "data": img_byte_arr}])
        else:
            response = model.generate_content(prompt)
            
        return response.text
    except Exception as e:
        return f"Error getting treatment recommendation: {str(e)}"

# Initialize class indices on startup
@app.on_event("startup")
async def startup_event():
    """Load class indices on startup"""
    load_class_indices()
    print("FastAPI Crop Disease Detection API started successfully!")

# Health check endpoint
@app.get("/")
async def root():
    return {"message": "Crop Disease Detection API", "status": "running", "supported_crops": CROP_MODELS}

# Get supported crops
@app.get("/crops")
async def get_supported_crops():
    """Get list of supported crop types"""
    return {"supported_crops": CROP_MODELS}

# Main prediction endpoint
@app.post("/predict", response_model=PredictionResponse)
async def predict_disease(
    crop_type: str = Form(...),
    file: UploadFile = File(...)
):
    """
    Predict crop disease from uploaded image
    
    - **crop_type**: Type of crop (must be one of the supported crops)
    - **file**: Image file (jpg, jpeg, png)
    """
    
    # Validate crop type
    if crop_type not in CROP_MODELS:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported crop type: {crop_type}. Supported crops: {CROP_MODELS}"
        )
    
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read image bytes
        image_bytes = await file.read()
        
        # Load model for the specific crop
        model = load_model(crop_type)
        if model is None:
            raise HTTPException(status_code=404, detail=f"Model not found for crop: {crop_type}")
        
        # Load class indices
        class_indices = load_class_indices()
        
        # Predict disease
        disease_name, confidence, img_for_gemini = predict_image_class(
            model, image_bytes, crop_type, class_indices
        )
        
        # Get treatment recommendations
        treatment = get_treatment_recommendation(crop_type, disease_name, img_for_gemini)
        
        return PredictionResponse(
            crop_type=crop_type,
            detected_disease=disease_name,
            confidence=confidence,
            treatment_recommendations=treatment,
            status="success"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

# Prediction without treatment recommendations (faster)
@app.post("/predict-only")
async def predict_disease_only(
    crop_type: str = Form(...),
    file: UploadFile = File(...)
):
    """
    Predict crop disease from uploaded image without treatment recommendations
    
    - **crop_type**: Type of crop (must be one of the supported crops)
    - **file**: Image file (jpg, jpeg, png)
    """
    
    # Validate crop type
    if crop_type not in CROP_MODELS:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported crop type: {crop_type}. Supported crops: {CROP_MODELS}"
        )
    
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read image bytes
        image_bytes = await file.read()
        
        # Load model for the specific crop
        model = load_model(crop_type)
        if model is None:
            raise HTTPException(status_code=404, detail=f"Model not found for crop: {crop_type}")
        
        # Load class indices
        class_indices = load_class_indices()
        
        # Predict disease
        disease_name, confidence, _ = predict_image_class(
            model, image_bytes, crop_type, class_indices
        )
        
        return {
            "crop_type": crop_type,
            "detected_disease": disease_name,
            "confidence": confidence,
            "status": "success"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

# Get treatment recommendations for a specific disease
@app.post("/treatment")
async def get_treatment(
    crop_type: str = Form(...),
    disease_name: str = Form(...),
    file: Optional[UploadFile] = File(None)
):
    """
    Get treatment recommendations for a specific crop disease
    
    - **crop_type**: Type of crop
    - **disease_name**: Name of the disease
    - **file**: Optional image file for better recommendations
    """
    
    try:
        img_for_gemini = None
        
        if file and file.content_type.startswith('image/'):
            image_bytes = await file.read()
            _, img_for_gemini = load_and_preprocess_image(image_bytes)
        
        treatment = get_treatment_recommendation(crop_type, disease_name, img_for_gemini)
        
        return {
            "crop_type": crop_type,
            "disease_name": disease_name,
            "treatment_recommendations": treatment,
            "status": "success"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting treatment: {str(e)}")