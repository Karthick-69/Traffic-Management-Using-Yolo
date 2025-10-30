import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
import time
from collections import deque

# --- Configuration ---
MODEL_PATH = 'yolov8m.pt'  # Path to your YOLOv8 model
VIDEO_PATHS = {
    "Video 1": "traffic_video_1.mp4",
    "Video 2": "traffic_video_2.mp4",
    "Video 3": "traffic_video_3.mp4",
    "Video 4": "traffic_video_4.mp4",
}
LANE_NAMES = ["North", "East", "South", "West"]

# YOLOv8 COCO dataset class IDs for common vehicles and a placeholder for ambulance
# You might need to adjust these based on your specific YOLO model and its trained classes.
# If 'ambulance' is not a distinct class, you might need a custom-trained model or a different detection strategy.
VEHICLE_CLASS_IDS = [2, 3, 5, 7]  # Example: car, motorcycle, bus, truck (COCO dataset IDs)
AMBULANCE_CLASS_ID = -1 # YOLOv8m (COCO-trained) does NOT have an 'ambulance' class by default.
                                # Set to a non-existent ID to prevent false positives.
                                # For ambulance detection, you would need a custom-trained YOLO model.
GREEN_LIGHT_DURATION = 10  # seconds
YELLOW_LIGHT_DURATION = 3  # seconds
RED_LIGHT_DURATION = 10 # seconds (Green + Yellow)

FRAME_SKIP_INTERVAL = 5 # Process every Nth frame to improve performance

# --- Helper Functions ---

import torch
from ultralytics.nn.tasks import DetectionModel

@st.cache_resource
def load_yolo_model():
    """Loads the YOLOv8 model."""
    try:
        with torch.serialization.safe_globals([DetectionModel]):
            model = YOLO(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"Error loading YOLO model: {e}. Make sure '{MODEL_PATH}' is in the project directory.")
        st.stop()

def get_video_capture(source_type, source_value):
    """Returns a cv2.VideoCapture object based on source type and value."""
    if source_type == "Video File":
        cap = cv2.VideoCapture(source_value)
    elif source_type == "Local Webcam":
        cap = cv2.VideoCapture(0)  # 0 for default webcam
    elif source_type == "IP Camera":
        cap = cv2.VideoCapture(source_value)
    else:
        return None

    if not cap.isOpened():
        st.error(f"Error: Could not open video source: {source_value}")
        return None
    return cap

def process_frame(model, frame):
    """Runs YOLO inference on a frame and returns processed frame, vehicle count, and ambulance detection."""
    # Resize frame for faster inference
    inference_size = (160, 120) # You can try (320, 240) for even faster, less accurate
    resized_frame = cv2.resize(frame, inference_size)

    results = model(resized_frame, verbose=False)[0]  # Run inference, get first result
    vehicle_count = 0
    ambulance_detected = False
    annotated_frame = resized_frame.copy() # Annotate on the resized frame

    for r in results.boxes:
        cls = int(r.cls[0])
        if cls in VEHICLE_CLASS_IDS:
            vehicle_count += 1
            x1, y1, x2, y2 = map(int, r.xyxy[0])
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2) # Green for vehicles
        elif cls == AMBULANCE_CLASS_ID:
            ambulance_detected = True
            x1, y1, x2, y2 = map(int, r.xyxy[0])
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 3) # Red for ambulance
            cv2.putText(annotated_frame, "AMBULANCE", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    return annotated_frame, vehicle_count, ambulance_detected

def get_signal_color_emoji(color):
    """Returns emoji for signal color."""
    if color == "Green":
        return "🟢"
    elif color == "Yellow":
        return "🟡"
    else:
        return "🔴"

# --- Streamlit App ---
def main():
    st.set_page_config(layout="wide", page_title="Smart Traffic Management")
    st.title("🚦 Smart Traffic Management Dashboard 🚑")

    model = load_yolo_model()

    # --- Sidebar for Configuration ---
    st.sidebar.header("Lane Input Configuration")
    input_sources = {}
    source_options = ["Video File", "Local Webcam", "IP Camera"]

    for i, lane_name in enumerate(LANE_NAMES):
        st.sidebar.subheader(f"Lane {i+1} ({lane_name})")
        source_type = st.sidebar.radio(f"Select input for Lane {i+1}", source_options, key=f"source_type_{i}")

        input_sources[i] = {"type": source_type, "value": None}

        if source_type == "Video File":
            video_file = st.sidebar.selectbox(f"Choose video for Lane {i+1}", list(VIDEO_PATHS.keys()), key=f"video_select_{i}")
            input_sources[i]["value"] = VIDEO_PATHS[video_file]
        elif source_type == "IP Camera":
            ip_url = st.sidebar.text_input(f"Enter IP Camera URL for Lane {i+1}", key=f"ip_url_{i}", value="http://")
            input_sources[i]["value"] = ip_url
        elif source_type == "Local Webcam":
            input_sources[i]["value"] = 0 # Default webcam index

    st.sidebar.markdown("---")
    start_button = st.sidebar.button("Start Simulation", type="primary")

    # --- Main Dashboard ---
    st.markdown("### Live Traffic Feeds and Status")
    cols = st.columns(2) # Create a 2x2 grid for 4 lanes

    # Placeholders for dynamic content
    lane_placeholders = []
    for i in range(4):
        with cols[i % 2]:
            lane_placeholders.append({
                "video": st.empty(),
                "count": st.empty(),
                "signal": st.empty(),
                "ambulance": st.empty()
            })

    if start_button:
        caps = [None] * 4
        for i in range(4):
            caps[i] = get_video_capture(input_sources[i]["type"], input_sources[i]["value"])
            if caps[i] is None:
                st.error(f"Failed to open capture for Lane {i+1}. Please check the source.")
                return

        # Initialize session state for traffic light logic
        if 'current_green_lane' not in st.session_state:
            st.session_state.current_green_lane = 0 # Start with North lane green
            st.session_state.light_timer_start = time.time()
            st.session_state.light_state = "Green" # "Green", "Yellow", "Red"
            st.session_state.ambulance_override = False
            st.session_state.ambulance_lane = -1 # No ambulance detected

        st.toast("Simulation Started!")

        frame_counter = 0
        while True:
            frame_counter += 1
            if frame_counter % FRAME_SKIP_INTERVAL != 0:
                time.sleep(0.01) # Small delay to prevent busy-waiting
                continue

            lane_data = [] # To store vehicle counts and ambulance status for each lane
            frames = [None] * 4
            ret_status = [False] * 4

            # Read frames from all captures
            for i in range(4):
                ret_status[i], frames[i] = caps[i].read()
                if not ret_status[i]:
                    st.warning(f"End of stream or error for Lane {i+1}. Restarting...")
                    caps[i] = get_video_capture(input_sources[i]["type"], input_sources[i]["value"])
                    if caps[i] is None:
                        st.error(f"Failed to re-open capture for Lane {i+1}.")
                        return
                    ret_status[i], frames[i] = caps[i].read() # Try reading again

            # Process frames and collect data
            for i in range(4):
                if ret_status[i]:
                    annotated_frame, vehicle_count, ambulance_detected = process_frame(model, frames[i])
                    lane_data.append({
                        "lane_id": i,
                        "vehicle_count": vehicle_count,
                        "ambulance_detected": ambulance_detected,
                        "frame": annotated_frame
                    })
                else:
                    lane_data.append({
                        "lane_id": i,
                        "vehicle_count": 0,
                        "ambulance_detected": False,
                        "frame": np.zeros((480, 640, 3), dtype=np.uint8) # Blank frame
                    })

            # --- Traffic Light Logic ---
            current_time = time.time()
            
            # Check for ambulance override
            any_ambulance_detected = False
            for i, data in enumerate(lane_data):
                if data["ambulance_detected"]:
                    st.session_state.ambulance_override = True
                    st.session_state.ambulance_lane = i
                    any_ambulance_detected = True
                    break
            
            if not any_ambulance_detected:
                st.session_state.ambulance_override = False
                st.session_state.ambulance_lane = -1

            if st.session_state.ambulance_override:
                # Emergency Green for ambulance lane, Red for others
                for i in range(4):
                    if i == st.session_state.ambulance_lane:
                        lane_data[i]["signal_color"] = "Green"
                    else:
                        lane_data[i]["signal_color"] = "Red"
                st.session_state.light_timer_start = current_time # Reset timer to keep green for ambulance
                st.session_state.light_state = "Green" # Keep state as Green during override
            else:
                # Normal traffic light cycle
                elapsed_time = current_time - st.session_state.light_timer_start

                if st.session_state.light_state == "Green" and elapsed_time >= GREEN_LIGHT_DURATION:
                    st.session_state.light_state = "Yellow"
                    st.session_state.light_timer_start = current_time
                elif st.session_state.light_state == "Yellow" and elapsed_time >= YELLOW_LIGHT_DURATION:
                    st.session_state.light_state = "Red"
                    st.session_state.light_timer_start = current_time
                    
                    # Determine next green lane based on vehicle count among red lanes
                    # Exclude the lane that was just green from consideration for the next green light immediately
                    potential_next_green_lanes = [d for d in lane_data if d["lane_id"] != st.session_state.current_green_lane]
                    
                    if potential_next_green_lanes:
                        # Sort by vehicle count in descending order
                        potential_next_green_lanes.sort(key=lambda x: x["vehicle_count"], reverse=True)
                        st.session_state.current_green_lane = potential_next_green_lanes[0]["lane_id"]
                    else:
                        # Fallback: if no other lanes with vehicles, just cycle to the next one
                        st.session_state.current_green_lane = (st.session_state.current_green_lane + 1) % 4

                elif st.session_state.light_state == "Red" and elapsed_time >= RED_LIGHT_DURATION:
                    st.session_state.light_state = "Green"
                    st.session_state.light_timer_start = current_time

                # Assign colors based on current state and green lane
                for i in range(4):
                    if i == st.session_state.current_green_lane:
                        lane_data[i]["signal_color"] = st.session_state.light_state
                    else:
                        lane_data[i]["signal_color"] = "Red"
            
            # --- Display on Dashboard ---
            for i, data in enumerate(lane_data):
                # Convert frame to RGB for Streamlit
                display_frame = cv2.cvtColor(data["frame"], cv2.COLOR_BGR2RGB)
                lane_placeholders[i]["video"].image(display_frame, channels="RGB", use_column_width=True)
                
                lane_placeholders[i]["count"].markdown(f"**Lane {i+1} ({LANE_NAMES[i]})**")
                lane_placeholders[i]["count"].write(f"Vehicles: {data['vehicle_count']}")
                
                if data["ambulance_detected"]:
                    lane_placeholders[i]["ambulance"].markdown(f"🚨 **AMBULANCE DETECTED!** 🚑")
                    lane_placeholders[i]["signal"].markdown(f"🚦 **Emergency Green**")
                else:
                    lane_placeholders[i]["ambulance"].empty() # Clear ambulance message
                    signal_emoji = get_signal_color_emoji(data["signal_color"])
                    lane_placeholders[i]["signal"].markdown(f"Signal: {signal_emoji} **{data['signal_color']}**")

            time.sleep(0.05) # Control frame rate

if __name__ == "__main__":
    main()
