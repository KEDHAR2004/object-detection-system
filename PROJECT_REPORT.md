# Object Detection System — Project Report

## Project details

- **Project title:** Object Detection System
- **Creator:** Kedhar
- **Technology:** Python, YOLOv8, OpenCV, NumPy, Streamlit, WebRTC
- **Year:** 2026

## Abstract

The Object Detection System is a computer-vision application that identifies and localizes multiple objects in images, recorded videos, and live camera feeds. The application uses a pretrained YOLOv8 model for detection, OpenCV and NumPy for frame processing, and Streamlit for an interactive browser interface. Each detected object is displayed with a bounding box, class label, and confidence score.

## Objectives

1. Detect multiple objects in a single image or frame.
2. Support image, video, and live-camera input.
3. Show understandable visual results and detection statistics.
4. Allow users to control confidence, IoU, model size, and object classes.
5. Provide downloadable processed output.
6. Create a user-friendly system that can run locally or be deployed online.

## Technologies used

| Technology | Purpose |
| --- | --- |
| Python | Main programming language |
| YOLOv8 / Ultralytics | Pretrained multi-object detection model |
| OpenCV | Image and video reading, conversion, annotation, and writing |
| NumPy | Image-frame array processing |
| Streamlit | Browser-based user interface |
| streamlit-webrtc / PyAV | Real-time browser-camera frame transmission |

## System workflow

```mermaid
flowchart TD
    A[Select input source] --> B{Input type}
    B -->|Image| C[Decode uploaded image]
    B -->|Video| D[Read video frames]
    B -->|Live camera| E[Receive WebRTC frames]
    C --> F[YOLOv8 inference]
    D --> F
    E --> F
    F --> G[Apply confidence and IoU settings]
    G --> H[Draw boxes, labels, and scores]
    H --> I[Display results and statistics]
    I --> J[Download image or video]
```

## Main modules

### `app.py`

Controls the Streamlit interface, input selection, configuration controls, uploads, result displays, downloads, and live-camera connection.

### `detector.py`

Loads the YOLOv8 model, performs thread-safe detection, summarizes detected classes, and processes every frame of an uploaded video.

## Detection process

1. A user selects Image, Video, or Live Camera.
2. The input is converted into a BGR NumPy array for OpenCV and YOLOv8.
3. YOLOv8 predicts bounding boxes, class IDs, and confidence scores.
4. Predictions below the selected confidence threshold are removed.
5. Non-maximum suppression uses the IoU threshold to reduce overlapping boxes.
6. The remaining detections are drawn on the frame.
7. The application displays the output and summarizes detected objects.
8. Processed images and videos can be downloaded.

## Supported objects

The included pretrained YOLOv8 weights use the COCO dataset’s 80 standard classes. These include people, bicycles, cars, motorcycles, buses, trucks, common animals, bottles, chairs, televisions, laptops, phones, and other everyday objects.

## Functional requirements

- Upload a supported image or video.
- Access a browser camera with user permission.
- Detect more than one object in the same frame.
- Show class labels and confidence scores.
- Filter detections by class.
- Adjust confidence and IoU values.
- Export detected images and videos.

## Non-functional requirements

- Clear and responsive interface.
- Thread-safe model access for live video.
- Compatible with local computers and Streamlit hosting.
- No paid inference API key required.
- Faster performance when a GPU is available.

## Limitations

- A pretrained model only recognizes the classes on which it was trained.
- Accuracy can decrease with poor lighting, blur, very small objects, or occlusion.
- Long videos may take significant time on a CPU.
- Live-camera connectivity may require HTTPS and, on restricted networks, a TURN service.
- Computer-vision predictions should not be the only basis for safety-critical decisions.

## Future enhancements

- Train a custom dataset for specialised objects.
- Add persistent object tracking and unique object IDs.
- Store detection history in a database.
- Generate CSV or PDF detection reports.
- Add alerts for selected object classes.
- Export the model to ONNX or TensorRT for faster inference.

## Conclusion

The Object Detection System demonstrates an end-to-end computer-vision workflow across static images, recorded videos, and real-time video. Its modular Python design allows the model, interface, and supported objects to be extended for future academic or practical applications.

---

**Designed and developed by Kedhar**  
**© 2026 Kedhar**
