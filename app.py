import streamlit as st
import cv2
import numpy as np
from cv2_enumerate_cameras import enumerate_cameras

# Set up the Streamlit page
st.set_page_config(page_title="Object Measurement", layout="wide")
st.title("Live Object Measurement")

# Sidebar settings
st.sidebar.header("Settings")

# Get available cameras for the dropdown
available_cameras = {f"{cam.index}: {cam.name}": cam.index for cam in enumerate_cameras()}
if not available_cameras:
    available_cameras = {"0: Default Webcam": 0}

selected_cam_name = st.sidebar.selectbox("Select Camera", list(available_cameras.keys()))
camera_index = available_cameras[selected_cam_name]

# Allow dynamic adjustment of the reference object size
reference_width = st.sidebar.number_input("Reference Width (cm)", min_value=0.1, value=8.56, step=0.1)

run = st.sidebar.checkbox("Start Video Feed")

def get_object_dimensions(frame, ref_width):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    
    edged = cv2.Canny(blurred, 50, 100)
    edged = cv2.dilate(edged, None, iterations=1)
    edged = cv2.erode(edged, None, iterations=1)

    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return frame
        
    bounding_boxes = [cv2.boundingRect(c) for c in contours]
    (contours, bounding_boxes) = zip(*sorted(zip(contours, bounding_boxes), key=lambda b: b[1][0]))

    pixels_per_cm = None

    for contour in contours:
        if cv2.contourArea(contour) < 1000:
            continue

        rect = cv2.minAreaRect(contour)
        box = cv2.boxPoints(rect)
        box = np.int32(box)

        cv2.drawContours(frame, [box], -1, (0, 255, 0), 2)

        width_px = rect[1][0]
        height_px = rect[1][1]

        if pixels_per_cm is None:
            pixels_per_cm = width_px / ref_width

        real_width = width_px / pixels_per_cm
        real_height = height_px / pixels_per_cm

        cv2.putText(frame, f"{real_width:.1f}cm x {real_height:.1f}cm", 
                    (box[0][0] - 15, box[0][1] - 15), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    return frame

# Video streaming section
frame_window = st.image([])

if run:
    cap = cv2.VideoCapture(camera_index)
    
    while run:
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to capture video.")
            break
            
        # Process frame
        processed_frame = get_object_dimensions(frame, reference_width)
        
        # Streamlit expects RGB colors, OpenCV uses BGR
        processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
        
        # Update the image placeholder
        frame_window.image(processed_frame)
        
    cap.release()
else:
    st.write("Check the 'Start Video Feed' box in the sidebar to begin.")