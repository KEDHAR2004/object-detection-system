"""Core detection helpers for the Object Detection System.

Created by Kedhar.
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class DetectionSummary:
    """Compact information about a completed prediction."""

    object_count: int
    class_counts: dict[str, int]
    inference_ms: float


class ObjectDetector:
    """Thread-safe wrapper around an Ultralytics YOLOv8 model."""

    def __init__(self, model_path: str = "yolov8n.pt") -> None:
        self.model_path = model_path
        self.model = YOLO(model_path)
        self.lock = threading.Lock()

    @property
    def class_names(self) -> dict[int, str]:
        names = self.model.names
        if isinstance(names, list):
            return dict(enumerate(names))
        return {int(index): str(name) for index, name in names.items()}

    def detect(
        self,
        frame_bgr: np.ndarray,
        confidence: float = 0.35,
        iou: float = 0.45,
        class_ids: Iterable[int] | None = None,
    ) -> tuple[np.ndarray, DetectionSummary]:
        """Detect and annotate multiple objects in one BGR image."""

        started_at = time.perf_counter()
        selected_classes = list(class_ids) if class_ids is not None else None

        with self.lock:
            results = self.model.predict(
                source=frame_bgr,
                conf=confidence,
                iou=iou,
                classes=selected_classes,
                verbose=False,
            )

        result = results[0]
        annotated_frame = result.plot()
        counts: Counter[str] = Counter()

        if result.boxes is not None and len(result.boxes) > 0:
            detected_classes = result.boxes.cls.detach().cpu().numpy().astype(int)
            counts.update(self.class_names[class_id] for class_id in detected_classes)

        inference_ms = (time.perf_counter() - started_at) * 1000
        summary = DetectionSummary(
            object_count=sum(counts.values()),
            class_counts=dict(sorted(counts.items())),
            inference_ms=inference_ms,
        )
        return annotated_frame, summary


def process_video(
    detector: ObjectDetector,
    input_path: str | Path,
    output_path: str | Path,
    confidence: float,
    iou: float,
    class_ids: list[int] | None,
    progress_callback=None,
) -> dict[str, float | int | dict[str, int]]:
    """Run detection on every frame of a video and write an annotated MP4."""

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise ValueError("The uploaded video could not be opened.")

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if width <= 0 or height <= 0:
        capture.release()
        raise ValueError("The uploaded video has an invalid frame size.")

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError("The processed video file could not be created.")

    processed_frames = 0
    total_detections = 0
    aggregate_counts: Counter[str] = Counter()
    started_at = time.perf_counter()

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            annotated, summary = detector.detect(
                frame,
                confidence=confidence,
                iou=iou,
                class_ids=class_ids,
            )
            writer.write(annotated)
            processed_frames += 1
            total_detections += summary.object_count
            aggregate_counts.update(summary.class_counts)

            if progress_callback:
                denominator = max(frame_count, processed_frames, 1)
                progress_callback(min(processed_frames / denominator, 1.0))
    finally:
        capture.release()
        writer.release()

    elapsed = max(time.perf_counter() - started_at, 0.001)
    return {
        "frames": processed_frames,
        "video_fps": fps,
        "processing_fps": processed_frames / elapsed,
        "total_detections": total_detections,
        "class_counts": dict(sorted(aggregate_counts.items())),
    }

