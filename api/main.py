from fastapi import FastAPI, HTTPException, File, UploadFile
from pydantic import BaseModel
from pydantic.types import Base64Bytes
from enum import Enum
from PIL import Image

import logging

app = FastAPI()
logger = logging.getLogger(__name__)

class ImageModel(BaseModel):
    base64_image: Base64Bytes
    
class ModelName(str, Enum):
    rcnn = "faster_rcnn"
    rfdetr = "rfdetr"
    yolo = "yolo26"
    yolo26tversky = "yolo26tversky"
    retinanet = "retinanet"
    
@app.get("/data/{item_id}")
async def read_item(item_id:int):
    # insert logging and reading logic to a database here
    return {"id": item_id,
            "name":"[INSERT NAME OF MODEL HERE]",
            "class":"[CLASS PREDICTION]",
            "bbox":"[BBOX COORD]"}
    
@app.get("/models/{model_name}")
async def get_model_results(model_name: ModelName):
    if model_name not in ModelName:
        raise HTTPException() #TODO: Format proper error code for model not existing
    else:
        return {
            "model_name":model_name,
            "list of preds": [1,1,1,1,1]
        }

@app.post("/predict")
async def predict(file: UploadFile = File(...), data:list): 
    image_bytes = await file.read()
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    
    result = {}
    for model in data: 
        result[model] = {
                "label": "Negative",
                "score" : 0.95,
                "bbox": [120,85,340,290]
            }
    return result

@app.delete("/")
async def delete(idx):
    # insert logic to delete prediction from database
    return 204

def main():
    print("Hello from cervai-inference!")

if __name__ == "__main__":
    main()
