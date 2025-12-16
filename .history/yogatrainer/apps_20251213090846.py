import cv2
import mediapipe as mp
import numpy as np
import os
import streamlit as st
import cv2
import mediapipe as mp
import numpy as np

st.title("AI Yoga Trainer")
st.write("Follow the target pose. Score, comments, and suggestions will appear here.")


# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Load Pose Model
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Load reference pose keypoints (Modify this function to extract pose keypoints)
def extract_keypoints(image_path):
    if not os.path.exists(image_path):
        print(f"Error: Image {image_path} not found!")
        return None

    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Unable to read {image_path}")
        return None

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)

    if not results.pose_landmarks:
        print("Error: No pose detected in the reference image!")
        return None

    keypoints = np.array([[lm.x, lm.y, lm.z] for lm in results.pose_landmarks.landmark]).flatten()
    return keypoints

# Load reference pose (Ensure this path is correct)
REFERENCE_IMAGE_PATH = "yoga_pose/Plank.jpg"
reference_pose = extract_keypoints(REFERENCE_IMAGE_PATH)

if reference_pose is None:
    print("Error: Failed to load reference pose!")
    exit()

# Open Webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam!")
    exit()

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Error: Failed to capture frame!")
        break

    # Convert frame to RGB for Mediapipe
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(frame_rgb)

    if results.pose_landmarks:
        # Draw pose landmarks on frame
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        # Extract current keypoints
        current_pose = np.array([[lm.x, lm.y, lm.z] for lm in results.pose_landmarks.landmark]).flatten()

        # Compare with reference (Euclidean Distance)
        distance = np.linalg.norm(reference_pose - current_pose)
        status = "Correct" if distance < 0.05 else "Incorrect"

        # Display Pose Status
        cv2.putText(frame, f"Pose: {status}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0) if status == "Correct" else (0, 0, 255), 2)

    else:
        cv2.putText(frame, "No Pose Detected", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Show the webcam feed
    cv2.imshow("Yoga Pose Correction", frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
