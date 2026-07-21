"""Streamlit interface for Object Detection System.

Created by Kedhar.
"""

from __future__ import annotations

import hashlib
import io
import tempfile
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import av
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from streamlit_webrtc import webrtc_streamer

from detector import ObjectDetector, process_video


APP_NAME = "Object Detection System"
CREATOR = "Kedhar"
MODEL_OPTIONS = {
    "YOLOv8 Nano — fastest": "yolov8n.pt",
    "YOLOv8 Small — balanced": "yolov8s.pt",
    "YOLOv8 Medium — more accurate": "yolov8m.pt",
}
PUBLIC_CAMERAS = {
    "Piccadilly Circus": "00001.07450",
    "Westminster Bridge / Waterloo Road": "00001.04244",
    "Cromwell Road / Earls Court Road": "00001.06600",
    "Blackheath Road / Greenwich High Road": "00001.03675",
    "Romford Road / Tennyson Road": "00001.02151",
    "A205 Tulse Hill / Thurlow Park Road": "00001.03758",
    "A406 / A124 Barking": "00002.00882",
    "A406 Billet Underpass": "00002.00865",
}
TFL_CAMERA_ROOT = "https://s3-eu-west-1.amazonaws.com/jamcams.tfl.gov.uk"


st.set_page_config(
    page_title=APP_NAME,
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --accent: #42e8c4;
        --accent-blue: #6ba7ff;
        --panel: rgba(20, 29, 43, 0.88);
    }
    .stApp {
        background:
            radial-gradient(circle at 15% 5%, rgba(35, 102, 122, .28), transparent 28rem),
            radial-gradient(circle at 90% 15%, rgba(52, 75, 140, .22), transparent 30rem),
            #081019;
    }
    .main .block-container {max-width: 1200px; padding-top: 2rem;}
    .hero {
        padding: 1.7rem 1.9rem;
        border: 1px solid rgba(119, 229, 211, .22);
        border-radius: 22px;
        background: linear-gradient(135deg, rgba(24, 44, 60, .94), rgba(15, 25, 41, .86));
        box-shadow: 0 18px 55px rgba(0, 0, 0, .28);
        margin-bottom: 1.4rem;
    }
    .eyebrow {color: var(--accent); font-size: .78rem; letter-spacing: .18em; font-weight: 800;}
    .hero h1 {margin: .35rem 0 .25rem; font-size: clamp(2rem, 5vw, 3.6rem); line-height: 1.03;}
    .hero p {color: #b6c7d9; margin: 0; max-width: 780px; font-size: 1.04rem;}
    .creator {color: #8ba0b6; font-size: .9rem; margin-top: .8rem;}
    .creator span {color: var(--accent); font-weight: 700;}
    [data-testid="stMetric"] {
        background: var(--panel);
        border: 1px solid rgba(136, 175, 206, .16);
        border-radius: 16px;
        padding: .8rem 1rem;
    }
    [data-testid="stSidebar"] {background: #0b1521;}
    .footer {text-align:center; color:#71869a; padding: 2.8rem 0 1rem; font-size:.85rem;}
    .footer strong {color:#9cb0c3;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading YOLOv8 model…")
def load_detector(model_path: str) -> ObjectDetector:
    return ObjectDetector(model_path)


def show_counts(class_counts: dict[str, int]) -> None:
    if not class_counts:
        st.info("No objects matched the current settings.")
        return
    st.markdown("#### Detected classes")
    columns = st.columns(min(len(class_counts), 4))
    for index, (class_name, count) in enumerate(class_counts.items()):
        columns[index % len(columns)].metric(class_name.title(), count)


def fetch_public_camera_clip(camera_id: str) -> bytes:
    """Fetch the newest short public TfL JamCam MP4 clip."""

    cache_buster = int(time.time())
    video_url = f"{TFL_CAMERA_ROOT}/{camera_id}.mp4?t={cache_buster}"
    request = urllib.request.Request(
        video_url,
        headers={"User-Agent": "Kedhar-Object-Detection-System/1.0"},
    )
    with urllib.request.urlopen(request, timeout=25) as response:
        video_bytes = response.read()

    if len(video_bytes) < 1_000:
        raise ValueError("The camera provider returned an empty video clip.")
    return video_bytes


def detect_public_camera_clip(
    detector: ObjectDetector,
    video_bytes: bytes,
    confidence: float,
    iou: float,
    class_ids: list[int] | None,
) -> tuple[bytes, dict[str, int | float | dict[str, int]]]:
    """Turn a public MP4 into a compact, continuously looping detected GIF."""

    target_fps = 4.0
    max_output_frames = 36
    frames: list[Image.Image] = []
    aggregate_counts: Counter[str] = Counter()
    total_detections = 0

    with tempfile.TemporaryDirectory() as temp_directory:
        input_path = Path(temp_directory) / "public_camera.mp4"
        input_path.write_bytes(video_bytes)
        capture = cv2.VideoCapture(str(input_path))

        if not capture.isOpened():
            raise ValueError("The latest public-camera clip could not be opened.")

        source_fps = capture.get(cv2.CAP_PROP_FPS)
        source_fps = source_fps if source_fps and source_fps > 0 else 25.0
        frame_step = max(int(round(source_fps / target_fps)), 1)
        frame_index = 0

        try:
            while len(frames) < max_output_frames:
                success, frame_bgr = capture.read()
                if not success:
                    break

                if frame_index % frame_step == 0:
                    annotated_bgr, summary = detector.detect(
                        frame_bgr,
                        confidence=confidence,
                        iou=iou,
                        class_ids=class_ids,
                    )
                    annotated_rgb = cv2.cvtColor(
                        annotated_bgr,
                        cv2.COLOR_BGR2RGB,
                    )
                    frames.append(Image.fromarray(annotated_rgb))
                    total_detections += summary.object_count
                    aggregate_counts.update(summary.class_counts)

                frame_index += 1
        finally:
            capture.release()

    if len(frames) < 2:
        raise ValueError("The provider did not return a moving camera clip.")

    animation = io.BytesIO()
    frames[0].save(
        animation,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=int(1_000 / target_fps),
        loop=0,
        optimize=True,
        disposal=2,
    )
    return animation.getvalue(), {
        "frames": len(frames),
        "total_detections": total_detections,
        "class_counts": dict(sorted(aggregate_counts.items())),
        "playback_seconds": len(frames) / target_fps,
    }


def image_mode(
    detector: ObjectDetector,
    confidence: float,
    iou: float,
    class_ids: list[int] | None,
) -> None:
    st.subheader("Image detection")
    st.caption("Upload a JPG, JPEG, PNG, or WEBP image.")
    uploaded_image = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "webp"],
        key="image_upload",
    )

    if uploaded_image is None:
        st.info("Upload an image to begin detection.")
        return

    try:
        pil_image = Image.open(uploaded_image).convert("RGB")
        image_rgb = np.asarray(pil_image)
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        with st.spinner("Detecting objects…"):
            annotated_bgr, summary = detector.detect(
                image_bgr,
                confidence=confidence,
                iou=iou,
                class_ids=class_ids,
            )

        before, after = st.columns(2)
        before.image(image_rgb, caption="Original image", use_container_width=True)
        after.image(
            cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB),
            caption="Detected objects",
            use_container_width=True,
        )

        metric_a, metric_b = st.columns(2)
        metric_a.metric("Objects detected", summary.object_count)
        metric_b.metric("Inference time", f"{summary.inference_ms:.0f} ms")
        show_counts(summary.class_counts)

        encoded, buffer = cv2.imencode(".png", annotated_bgr)
        if encoded:
            st.download_button(
                "Download detected image",
                data=buffer.tobytes(),
                file_name="kedhar_detected_image.png",
                mime="image/png",
                use_container_width=True,
            )
    except Exception as error:
        st.error(f"Image processing failed: {error}")


def video_mode(
    detector: ObjectDetector,
    confidence: float,
    iou: float,
    class_ids: list[int] | None,
) -> None:
    st.subheader("Video detection")
    st.caption("Upload an MP4, AVI, MOV, MKV, or WEBM video.")
    uploaded_video = st.file_uploader(
        "Choose a video",
        type=["mp4", "avi", "mov", "mkv", "webm"],
        key="video_upload",
    )

    if uploaded_video is None:
        st.info("Upload a video to begin detection.")
        return

    size_mb = uploaded_video.size / (1024 * 1024)
    st.caption(f"Selected file: {uploaded_video.name} · {size_mb:.1f} MB")

    if st.button("Process video", type="primary", use_container_width=True):
        suffix = Path(uploaded_video.name).suffix or ".mp4"
        progress = st.progress(0, text="Preparing video…")

        try:
            with tempfile.TemporaryDirectory() as temp_directory:
                input_path = Path(temp_directory) / f"input{suffix}"
                output_path = Path(temp_directory) / "kedhar_detected_video.mp4"
                input_path.write_bytes(uploaded_video.getbuffer())

                stats = process_video(
                    detector=detector,
                    input_path=input_path,
                    output_path=output_path,
                    confidence=confidence,
                    iou=iou,
                    class_ids=class_ids,
                    progress_callback=lambda value: progress.progress(
                        value,
                        text=f"Processing frames… {value * 100:.0f}%",
                    ),
                )
                output_bytes = output_path.read_bytes()

            progress.progress(1.0, text="Video processing complete")
            st.video(output_bytes)

            metric_a, metric_b, metric_c = st.columns(3)
            metric_a.metric("Frames processed", int(stats["frames"]))
            metric_b.metric("Total detections", int(stats["total_detections"]))
            metric_c.metric("Processing speed", f"{stats['processing_fps']:.1f} FPS")
            show_counts(stats["class_counts"])

            st.download_button(
                "Download detected video",
                data=output_bytes,
                file_name="kedhar_detected_video.mp4",
                mime="video/mp4",
                use_container_width=True,
            )
        except Exception as error:
            progress.empty()
            st.error(f"Video processing failed: {error}")


def live_mode(
    detector: ObjectDetector,
    confidence: float,
    iou: float,
    class_ids: list[int] | None,
) -> None:
    st.subheader("Live camera detection")
    st.caption(
        "Select START and allow camera access in your browser. "
        "Stop the camera before changing detection settings."
    )

    def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
        frame_bgr = frame.to_ndarray(format="bgr24")
        annotated, _ = detector.detect(
            frame_bgr,
            confidence=confidence,
            iou=iou,
            class_ids=class_ids,
        )
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    webrtc_streamer(
        key="kedhar-object-detection-camera",
        rtc_configuration={
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
        },
        media_stream_constraints={"video": True, "audio": False},
        video_frame_callback=video_frame_callback,
        async_processing=True,
    )

    st.info(
        "For the best live performance, use YOLOv8 Nano and good lighting. "
        "The camera feed stays in your browser session."
    )


def public_camera_mode(
    detector: ObjectDetector,
    confidence: float,
    iou: float,
    class_ids: list[int] | None,
) -> None:
    st.subheader("Automatic public-camera detection")
    st.caption(
        "Select a London traffic camera. The newest public moving clip is "
        "detected, looped continuously, and replaced automatically."
    )

    controls_a, controls_b = st.columns([2, 1])
    camera_name = controls_a.selectbox(
        "Public camera location",
        options=list(PUBLIC_CAMERAS),
        key="public_camera_location",
    )
    refresh_seconds = controls_b.selectbox(
        "Check for a newer clip",
        options=[60, 120, 300],
        index=1,
        format_func=lambda seconds: (
            f"{seconds // 60} minute" if seconds == 60 else f"{seconds // 60} minutes"
        ),
        key="public_camera_refresh",
    )
    camera_id = PUBLIC_CAMERAS[camera_name]

    @st.fragment(run_every=refresh_seconds)
    def render_latest_clip() -> None:
        try:
            with st.spinner("Checking for the newest moving clip…"):
                source_video = fetch_public_camera_clip(camera_id)
            source_fingerprint = hashlib.sha256(source_video).hexdigest()
            settings_fingerprint = (
                camera_id,
                detector.model_path,
                confidence,
                iou,
                tuple(class_ids or []),
                source_fingerprint,
            )
            cached_clip = st.session_state.get("public_camera_detected_clip")

            if not cached_clip or cached_clip["key"] != settings_fingerprint:
                with st.spinner("Detecting objects across the moving clip…"):
                    animation_bytes, stats = detect_public_camera_clip(
                        detector,
                        source_video,
                        confidence=confidence,
                        iou=iou,
                        class_ids=class_ids,
                    )
                cached_clip = {
                    "key": settings_fingerprint,
                    "animation": animation_bytes,
                    "stats": stats,
                }
                st.session_state["public_camera_detected_clip"] = cached_clip

            animation_bytes = cached_clip["animation"]
            stats = cached_clip["stats"]
            checked_at = datetime.now(timezone.utc).strftime(
                "%d %b %Y · %H:%M:%S UTC"
            )

            st.image(
                animation_bytes,
                caption=f"{camera_name} · moving detected clip · checked {checked_at}",
                use_container_width=True,
            )

            metric_a, metric_b, metric_c = st.columns(3)
            metric_a.metric("Analysed frames", int(stats["frames"]))
            metric_b.metric("Detection events", int(stats["total_detections"]))
            metric_c.metric("Next source check", f"{refresh_seconds // 60} min")
            show_counts(stats["class_counts"])

            st.download_button(
                "Download moving detected clip",
                data=animation_bytes,
                file_name="kedhar_public_camera_detection.gif",
                mime="image/gif",
                use_container_width=True,
                key=f"download_public_{camera_id}",
            )
        except Exception as error:
            st.warning(
                "This public camera is temporarily unavailable. Choose another "
                f"location or try again shortly. Technical detail: {error}"
            )

    render_latest_clip()
    st.caption(
        "TfL supplies short near-live clips rather than a continuous public stream. "
        "This app loops the newest clip without stopping and checks automatically "
        "for the next one. Clips are processed temporarily and are not stored."
    )
    st.link_button(
        "TfL open-data information",
        "https://api-portal.tfl.gov.uk/",
        use_container_width=True,
    )


st.markdown(
    f"""
    <section class="hero">
        <div class="eyebrow">AI · COMPUTER VISION · YOLOv8</div>
        <h1>{APP_NAME}</h1>
        <p>Detect and label multiple objects in images, videos, live webcams, and automatic public-camera feeds using YOLOv8 and OpenCV.</p>
        <div class="creator">Designed and developed by <span>{CREATOR}</span></div>
    </section>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## Detection settings")
    model_label = st.selectbox("YOLOv8 model", list(MODEL_OPTIONS))
    confidence = st.slider("Confidence threshold", 0.10, 0.95, 0.35, 0.05)
    iou = st.slider("IoU threshold", 0.10, 0.90, 0.45, 0.05)

detector = load_detector(MODEL_OPTIONS[model_label])
class_names = detector.class_names

with st.sidebar:
    selected_names = st.multiselect(
        "Object classes",
        options=list(class_names.values()),
        default=[],
        placeholder="All 80 classes",
        help="Leave empty to detect every supported class.",
    )
    name_to_id = {name: class_id for class_id, name in class_names.items()}
    selected_class_ids = [name_to_id[name] for name in selected_names] or None

    st.divider()
    st.caption("Powered by Python, YOLOv8, OpenCV, NumPy, and Streamlit.")
    st.markdown(f"**Created by {CREATOR}**")

mode = st.radio(
    "Input source",
    ["Image", "Video", "Live Camera", "Public Cameras"],
    horizontal=True,
    label_visibility="collapsed",
)

if mode == "Image":
    image_mode(detector, confidence, iou, selected_class_ids)
elif mode == "Video":
    video_mode(detector, confidence, iou, selected_class_ids)
elif mode == "Live Camera":
    live_mode(detector, confidence, iou, selected_class_ids)
else:
    public_camera_mode(detector, confidence, iou, selected_class_ids)

st.markdown(
    f'<div class="footer"><strong>{APP_NAME}</strong> · © 2026 {CREATOR}</div>',
    unsafe_allow_html=True,
)
