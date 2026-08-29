import streamlit as st
import cv2
import numpy as np

st.set_page_config(page_title="Object Measurement", layout="centered")
st.title("📏 Object Dimension Measurement")

# Sidebar settings
st.sidebar.header("Settings")
reference_width = st.sidebar.number_input("Reference Width (cm)", min_value=0.1, value=8.56, step=0.1)

def get_object_dimensions(image_bytes, ref_width):
    # Convert uploaded image bytes to OpenCV format
    file_bytes = np.asarray(bytearray(image_bytes.read()), dtype=np.uint8)
    frame = cv2.imdecode(file_bytes, 1)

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

    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

# Browser camera capture
img_file_buffer = st.camera_input("Capture an image with the reference item on the far left")

if img_file_buffer is not None:
    processed_image = get_object_dimensions(img_file_buffer, reference_width)
    st.image(processed_image, caption="Measured Objects", use_container_width=True)
