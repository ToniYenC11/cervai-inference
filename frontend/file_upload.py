import streamlit as st
from io import StringIO
from PIL import Image
from enum import Enum
import requests

st.title("CervAI+ Inference Test")

class ModelName(str, Enum):
    rcnn = "Faster R-CNN"
    rfdetr = "RF-DeTr"
    yolo = "YOLO26"
    yolo26tversky = "YOLO26 with Tversky Loss"
    retinanet = "RetinaNet"

image_file = st.file_uploader(
    label = "Insert image (JPG, PNG)",
    type = 'image',
    key = "image_upload"
)

selected_models = []

for model in ModelName:
    if st.checkbox(model.value):
        selected_models.append(model.name)   # or model.value

if image_file is not None:
    try:
        img = Image.open(image_file)
        if st.button("Submit"):
            st.success("Image uploaded successfully!")
            st.subheader("Uploaded Image")
            st.image(img, use_container_width=True)
            
        # Send image to FastAPI
        files = {
            "file": (
                image_file.name,
                image_file.getvalue(),
                image_file.type
            )
        }
        data = [
            ("models", model)
            for model in selected_models
        ]
        
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            files=files,
            data=data
        )
        
        if response.status_code == 200:

            result = response.json()

            draw = ImageDraw.Draw(img)

            colors = {
                "model1": "red",
                "model2": "blue"
            }

            # Draw predictions
            for model_name, preds in result.items():

                for pred in preds:

                    box = pred["bbox"]

                    draw.rectangle(
                        box,
                        outline=colors[model_name],
                        width=4
                    )

                    draw.text(
                        (box[0], box[1]-20),
                        f"{model_name}: {pred['label']} ({pred['score']:.2f})",
                        fill=colors[model_name]
                    )

            st.subheader("Predictions")
            st.image(img, use_container_width=True)

            st.json(result)
        else:
            st.info("Something went wrong")
        
    except Exception as e:
        st.error(f"The following error occured: {e}", icon="🚨")
