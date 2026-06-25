import streamlit as st
import cv2
import cvzone
import tempfile
import numpy as np
import pandas as pd
import datetime
import os
from PIL import Image
from ultralytics import YOLO

# Page Configuration
st.set_page_config(
    page_title="AlertaVision AI | Advanced Surveillance",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Custom CSS for "Cyberpunk / Modern Surveillance" Look
# -----------------------------------------------------------------------------
st.markdown(
    """
<style>
    /* Headers */
    h1, h2, h3 {
        color: #58a6ff; /* Cyber blue */
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        font-weight: 600;
    }
    h1 {
        text-shadow: 0 0 10px rgba(88, 166, 255, 0.3);
    }

    /* Cards / Metrics containers */
    .metric-card {
        background-color: #21262d;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 15px;
        margin-bottom: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
    .metric-title {
        color: #8b949e;
        font-size: 0.9em;
        margin-bottom: 5px;
    }
    .metric-value {
        color: #f0f6fc;
        font-size: 1.8em;
        font-weight: bold;
    }
    
    /* Alert Styles */
    .alert-normal {
        background-color: #238636;
        color: white;
        padding: 10px;
        border-radius: 5px;
        text-align: center;
        font-weight: bold;
        box-shadow: 0 0 10px rgba(35, 134, 54, 0.5);
    }
    .alert-danger {
        background-color: #da3633;
        color: white;
        padding: 10px;
        border-radius: 5px;
        text-align: center;
        font-weight: bold;
        animation: pulse 1s infinite;
        box-shadow: 0 0 15px rgba(218, 54, 51, 0.7);
    }

    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.02); }
        100% { transform: scale(1); }
    }

    /* Buttons */
    .stButton>button {
        background-color: #238636;
        color: white;
        border: none;
        border-radius: 6px;
        font-weight: 600;
        transition: all 0.2s;
    }
    .stButton>button:hover {
        background-color: #2ea043;
        box-shadow: 0 0 8px rgba(46, 160, 67, 0.4);
    }
    
    /* History Table */
    .dataframe {
        font-size: 0.9em;
    }

</style>
""",
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Helper Functions & Model Loading
# -----------------------------------------------------------------------------

# Incident History File
HISTORY_FILE = "incident_history.csv"


def log_incident(incident_type):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new_data = pd.DataFrame({"Timestamp": [timestamp], "Type": [incident_type]})

    if not os.path.exists(HISTORY_FILE):
        new_data.to_csv(HISTORY_FILE, index=False)
    else:
        new_data.to_csv(HISTORY_FILE, mode="a", header=False, index=False)


def load_history():
    if os.path.exists(HISTORY_FILE):
        return pd.read_csv(HISTORY_FILE)
    return pd.DataFrame(columns=["Timestamp", "Type"])


def clear_history():
    if os.path.exists(HISTORY_FILE):
        os.remove(HISTORY_FILE)


# Helper function to resize with padding (Letterbox)
def resize_with_padding(image, target_size=(1200, 900)):
    h, w = image.shape[:2]
    target_w, target_h = target_size

    # Calculate scaling factor
    scale = min(target_w / w, target_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    # Resize image
    resized_image = cv2.resize(image, (new_w, new_h))

    # Create blank canvas
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)

    # Calculate centering offsets
    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2

    # Paste resized image onto canvas
    canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized_image

    return canvas


# Helper function to draw violence boxes
def draw_violence_boxes(frame, boxes):
    for x1, y1, x2, y2, label in boxes:
        w, h = x2 - x1, y2 - y1
        cvzone.cornerRect(
            frame,
            (x1, y1, w, h),
            l=15,
            t=2,
            rt=2,
            colorR=(0, 0, 255),
            colorC=(0, 0, 255),
        )
        cvzone.putTextRect(
            frame,
            label,
            (max(0, x1), max(35, y1 - 10)),
            scale=1.2,
            thickness=2,
            colorR=(0, 0, 255),
        )
    return frame


@st.cache_resource
def load_model(device="cpu"):
    try:
        if os.path.exists("violence_model_openvino_model"):
            violence_model = YOLO("violence_model_openvino_model", task="detect")
        else:
            violence_model = YOLO("violence_model.pt", task="detect")
        
        # Warm up & compile the model for the selected device
        dummy_frame = np.zeros((640, 640, 3), dtype=np.uint8)
        violence_model.predict(dummy_frame, device=device, verbose=False)
        return violence_model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


def process_frame(frame, violence_model, conf_threshold, device="cpu"):
    annotated_frame = frame.copy()

    # Violence Detection
    violence_results = violence_model.predict(
        frame, conf=conf_threshold, imgsz=640, device=device, verbose=False
    )

    max_violence_conf = 0.0
    violence_boxes = []

    if len(violence_results[0].boxes) > 0:
        confs = [box.conf[0].item() for box in violence_results[0].boxes]
        if confs:
            max_violence_conf = max(confs)

        for box in violence_results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = box.conf[0]
            cls = int(box.cls[0])
            label = f"{violence_model.names[cls]} {conf:.2f}"
            violence_boxes.append((x1, y1, x2, y2, label))

    return annotated_frame, max_violence_conf, violence_boxes


# -----------------------------------------------------------------------------
# Main Application Layout
# -----------------------------------------------------------------------------


def main():
    # --- Sidebar Controls ---
    with st.sidebar:
        st.title("🛡️ AlertaVision")

        mode = st.radio("⚙️ Operation Mode", ["Live Monitor", "Video Feed"], index=0)

        st.markdown("---")

        # Detect available OpenVINO devices
        available_devices = ["CPU"]
        try:
            import openvino as ov
            core = ov.Core()
            if "GPU" in core.available_devices:
                available_devices.append("Intel GPU")
        except Exception:
            pass

        # If Intel GPU is available, make it the default by reversing options
        device_options = available_devices[::-1] if "Intel GPU" in available_devices else available_devices
        device_option = st.selectbox(
            "💻 Inference Device",
            device_options,
            index=0
        )
        device = "intel:gpu" if device_option == "Intel GPU" else "cpu"

        st.markdown("---")

        confidence_threshold = st.slider(
            "🎯 Detection Sensitivity", 0.0, 1.0, 0.75, 0.05
        )
        enable_alerts = st.checkbox("🔔 Audio/Visual Alerts", value=True)

        st.markdown("---")

        uploaded_file = None
        if mode == "Live Monitor":
            source_type = st.radio("📹 Input Source", ["Webcam", "CCTV URL"])
            if source_type == "Webcam":
                source = 0
            else:
                source = st.text_input("RTSP/HTTP URL", "rtsp://example.com/stream")
        elif mode == "Video Feed":
            uploaded_file = st.file_uploader(
                "Upload Video Evidence", type=["mp4", "avi", "mov"]
            )

    # --- Main Content Area ---
    # Header
    col_header_1, col_header_2 = st.columns([3, 1])
    with col_header_1:
        st.title("AlertaVision AI Dashboard")
        st.caption("Real-time Violence Detection & Crowd Monitoring System")
    with col_header_2:
        violence_model = load_model(device)
        if violence_model:
            st.success("✅ AI Model Active")
        else:
            st.error("❌ Model Failed")
            st.stop()

    # Main Grid (Video + Stats)
    col_video, col_stats = st.columns([3, 1.2])

    cap = None
    stop_button = False

    process_video = False
    with col_video:
        st.markdown("### 📹 Video Feed" if mode == "Video Feed" else "### 📹 Live Feed")

        if mode == "Live Monitor":
            btn_col1, btn_col2, btn_col3 = st.columns([1, 2, 1])
            with btn_col2:
                if st.button("▶️ Start Monitoring", use_container_width=True):
                    cap = cv2.VideoCapture(source)
                    stop_button = st.button("⏹️ Stop", use_container_width=True)
        elif mode == "Video Feed":
            if uploaded_file:
                st.info(
                    "Click 'Process Video' to begin analysis and generate a downloadable file."
                )
                btn_col1, btn_col2, btn_col3 = st.columns([1, 2, 1])
                with btn_col2:
                    process_video = st.button(
                        "⚙️ Process Video", use_container_width=True
                    )

        video_placeholder = st.empty()

    with col_stats:
        st.markdown("### 📊 Live Analytics")

        # Metric Cards
        alert_status_placeholder = st.empty()

        st.markdown("### 📝 Incident Log")
        history_placeholder = st.empty()

        if st.button("🗑️ Clear Log"):
            clear_history()

    # --- Logic for Modes ---

    process_interval = 3  # Process every N frames

    if mode == "Live Monitor":
        if cap is not None and cap.isOpened():
            frame_count = 0
            violence_end_time = None
            last_logged_time = None
            last_violence_boxes = []

            try:
                while cap.isOpened():
                    if stop_button:
                        break

                    ret, frame = cap.read()
                    if not ret:
                        st.warning("Video stream interrupted.")
                        break

                    frame_count += 1

                    # Inference Skip Logic
                    if frame_count % process_interval == 0:
                        processed_frame, max_v_conf, v_boxes = process_frame(
                            frame, violence_model, confidence_threshold, device=device
                        )
                        last_violence_boxes = v_boxes

                        # Logic for Alerts
                        if max_v_conf > 0:
                            violence_end_time = (
                                datetime.datetime.now() + datetime.timedelta(seconds=5)
                            )

                            # Logging
                            current_time = datetime.datetime.now()
                            if (
                                last_logged_time is None
                                or (current_time - last_logged_time).total_seconds() > 5
                            ):
                                log_incident("Violence Detected")
                                last_logged_time = current_time
                    else:
                        processed_frame = frame

                    # Draw overlay
                    processed_frame = draw_violence_boxes(
                        processed_frame, last_violence_boxes
                    )

                    # Display Updates

                    # 1. Video
                    display_frame = resize_with_padding(processed_frame, (1200, 900))
                    video_placeholder.image(
                        cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB),
                        channels="RGB",
                        use_container_width=True,
                    )

                    # 3. Status Alert
                    if violence_end_time and datetime.datetime.now() < violence_end_time:
                        alert_status_placeholder.markdown(
                            """
                            <div class="alert-danger">
                                ⚠️ VIOLENCE DETECTED
                            </div>
                        """,
                            unsafe_allow_html=True,
                        )
                    else:
                        alert_status_placeholder.markdown(
                            """
                            <div class="alert-normal">
                                ✅ MONITORING ACTIVE
                            </div>
                        """,
                            unsafe_allow_html=True,
                        )

                    # 4. History Log
                    df_history = load_history()
                    if not df_history.empty:
                        history_placeholder.dataframe(
                            df_history.sort_values(by="Timestamp", ascending=False).head(5),
                            hide_index=True,
                            use_container_width=True,
                        )
                    else:
                        history_placeholder.info("No incidents recorded.")
            finally:
                cap.release()

    elif mode == "Video Feed":

        if uploaded_file:

            if process_video:
                # Save input video to a temp file
                tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                tfile.write(uploaded_file.read())
                tfile.close()

                # Create output temp file path
                output_temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                output_path = output_temp.name
                output_temp.close()

                cap = cv2.VideoCapture(tfile.name)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                if fps == 0 or np.isnan(fps):
                    fps = 30.0

                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

                # Write back into a brand new mp4 file using cv2.VideoWriter
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

                progress_bar = st.progress(0)
                status_text = st.empty()

                with st.spinner("Processing video frame by frame. Please wait..."):
                    frame_idx = 0
                    last_logged_time = None
                    violence_end_time = None

                    try:
                        while cap.isOpened():
                            ret, frame = cap.read()
                            if not ret:
                                break

                            # Process every single frame through custom YOLOv8 model
                            processed_frame, max_v_conf, v_boxes = process_frame(
                                frame, violence_model, confidence_threshold, device=device
                            )

                            # Draw bounding boxes using newly added cvzone
                            processed_frame = draw_violence_boxes(processed_frame, v_boxes)

                            # Write the frame with cvzones to output video
                            out.write(processed_frame)

                            # Update the dashboard with the processed frame
                            display_frame = resize_with_padding(
                                processed_frame, (1200, 900)
                            )
                            video_placeholder.image(
                                cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB),
                                channels="RGB",
                                use_container_width=True,
                            )

                            # Handle alerts and logging
                            if max_v_conf > 0:
                                violence_end_time = (
                                    datetime.datetime.now() + datetime.timedelta(seconds=5)
                                )
                                current_time = datetime.datetime.now()
                                if (
                                    last_logged_time is None
                                    or (current_time - last_logged_time).total_seconds() > 5
                                ):
                                    log_incident("Violence Detected")
                                    last_logged_time = current_time

                            # Status Alert update
                            if (
                                violence_end_time
                                and datetime.datetime.now() < violence_end_time
                            ):
                                alert_status_placeholder.markdown(
                                    """
                                    <div class="alert-danger">
                                        ⚠️ VIOLENCE DETECTED
                                    </div>
                                """,
                                    unsafe_allow_html=True,
                                )
                            else:
                                alert_status_placeholder.markdown(
                                    """
                                    <div class="alert-normal">
                                        ✅ PROCESSING VIDEO
                                    </div>
                                """,
                                    unsafe_allow_html=True,
                                )

                            # Update History Log
                            df_history = load_history()
                            if not df_history.empty:
                                history_placeholder.dataframe(
                                    df_history.sort_values(
                                        by="Timestamp", ascending=False
                                    ).head(5),
                                    hide_index=True,
                                    use_container_width=True,
                                )
                            else:
                                history_placeholder.info("No incidents recorded.")

                            frame_idx += 1
                            if total_frames > 0:
                                progress_bar.progress(min(frame_idx / total_frames, 1.0))
                                status_text.text(
                                    f"Processed frame {frame_idx}/{total_frames}"
                                )
                    finally:
                        cap.release()
                        out.release()

                progress_bar.empty()
                status_text.empty()

                st.success("✅ Video Processing Complete!")

                # Clear standard live video preview component
                video_placeholder.empty()

                # Clean temp input
                try:
                    os.remove(tfile.name)
                except Exception:
                    pass

                # Provide download button for the newly generated clip
                with open(output_path, "rb") as file:
                    st.download_button(
                        label="📥 Download Processed Clip",
                        data=file,
                        file_name="violence_detection_output.mp4",
                        mime="video/mp4",
                    )


if __name__ == "__main__":
    main()
