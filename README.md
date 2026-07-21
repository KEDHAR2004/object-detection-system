# Object Detection System

A multi-object detection application for images, uploaded videos, and live browser-camera feeds. It is built with Python, YOLOv8, OpenCV, NumPy, and Streamlit.

**Designed and developed by Kedhar**

## Features

- Detects multiple objects in a single frame
- Supports images: JPG, JPEG, PNG, and WEBP
- Supports videos: MP4, AVI, MOV, MKV, and WEBM
- Provides live webcam detection through the browser
- Shows class labels, confidence scores, counts, and processing statistics
- Allows confidence threshold, IoU threshold, model, and class filtering
- Downloads processed images and videos
- Includes YOLOv8 Nano, Small, and Medium model choices
- Uses a custom responsive Streamlit interface

The pretrained YOLOv8 models detect the 80 standard COCO object classes, including people, cars, buses, animals, phones, laptops, bottles, chairs, and many common everyday objects.

## Project structure

```text
object-detection-system/
├── .streamlit/
│   └── config.toml
├── app.py
├── detector.py
├── packages.txt
├── requirements.txt
├── PROJECT_REPORT.md
├── LICENSE
└── README.md
```

## Run locally

Python 3.10 or 3.11 is recommended.

1. Open a terminal in the project folder.
2. Create and activate a virtual environment.
3. Install the requirements.
4. Start Streamlit.

### Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The app normally opens at `http://localhost:8501`.

The selected YOLOv8 weights are downloaded automatically the first time that model is used. Start with YOLOv8 Nano for the fastest setup and best live-camera performance.

## Using the application

### Image

Choose **Image**, upload a supported image, review the bounding boxes and statistics, and download the detected PNG.

### Video

Choose **Video**, upload a supported video, select **Process video**, wait for all frames to complete, and download the detected MP4. Shorter videos are recommended when running without a GPU.

### Live Camera

Choose **Live Camera**, select **START**, and allow camera permission in the browser. Use HTTPS when the application is deployed publicly because most browsers require a secure origin for camera access.

## Streamlit Community Cloud deployment

1. Upload the complete project to a GitHub repository.
2. Sign in to Streamlit Community Cloud.
3. Create an app and select the repository.
4. Set the main file path to `app.py`.
5. Deploy the app.

No paid API key is required. The app runs a pretrained YOLOv8 model. The hosting service still needs enough CPU/RAM, and live camera performance depends on the server and internet connection.

## Customize or train for new objects

The included pretrained model recognizes common COCO objects. To detect a special object that is not one of those 80 classes, train a custom YOLOv8 model, copy the resulting `best.pt` into the project, and change a model path in `MODEL_OPTIONS` inside `app.py`.

## Important notes

- Object detection is probabilistic and may miss or mislabel objects.
- Video processing is CPU-intensive; a GPU makes it much faster.
- Do not use this demonstration as the only decision system for safety-critical tasks.
- Only process recordings when you have permission from the people involved.

## Ownership

Application name: **Object Detection System**  
Creator: **Kedhar**  
Copyright: **© 2026 Kedhar**
