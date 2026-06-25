# AlertaVision

AlertaVision is an AI-powered, real-time violence detection system engineered to identify physical security threats in live surveillance feeds. By optimizing deep learning models for edge deployment, the system minimizes latency and eliminates the dependency on high-end server GPUs. This makes it an efficient solution for real-world security frameworks running on localized hardware.

---

## Core Features

* **Real-Time Edge Inference:** Optimized pipeline designed to process live video streams with minimal frame drops on standard Intel processors.
* **Anomalous Behavior Detection:** Utilizes a custom-trained object detection framework calibrated specifically to recognize aggressive physical interactions and violence.
* **Hardware Acceleration:** Leverages execution providers to maximize hardware utilization, ensuring high frame-per-second (FPS) output on constrained systems.
* **Automated Alert System:** Built-in logic to trigger instant logging or visual notifications immediately upon verification of an ongoing threat.

---

## Technical Pipeline

The video processing framework follows a strict sequential pipeline to maintain low latency:

```text
[Live Video Input / RTSP Stream]
               │
               ▼
   [Frame Extraction & Resize]
               │
               ▼
[OpenVINO Intermediate Representation (IR)]
               │
               ▼
     [YOLOv8 Inference Core]
               │
               ▼
 [Confidence & Non-Maximum Suppression]
               │
               ▼
 [Violence Detection Event Flagged] ──► [System Alert / Log Trigger]
```

---

## How to Run the Project

1. **Install Dependencies**  
   Open your terminal or command prompt in the project folder and run:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the App**  
   Start the Streamlit dashboard by running:
   ```bash
   streamlit run app.py
   ```
   OR
   ```bash
   python -m streamlit run app.py
   ```

4. **(Optional) Speed Up Inference**  
   If you want faster, optimized CPU performance, run the export script to convert the AI model into OpenVINO format before starting the app:
   ```bash
   python export_model.py
   ```
