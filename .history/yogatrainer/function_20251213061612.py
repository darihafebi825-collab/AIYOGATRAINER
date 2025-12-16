# Import necessary libraries
import numpy as np
import cv2
import mediapipe as mp
import pandas as pd
import time
import datetime
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import math
from mpl_toolkits import mplot3d
from celluloid import Camera
from scipy import spatial
import pyshine as ps

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# Calculate the angle between landmarks
def calculateAngle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    
    if angle > 180.0:
        angle = 360 - angle
    return angle

# Function to extract keypoints from human body
def extractKeypoint(path):
    print(path)
    IMAGE_FILES = [path]
    joint_list_video = pd.DataFrame([])
    count = 0

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        for idx, file in enumerate(IMAGE_FILES):
            image = cv2.imread(file)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = pose.process(image)
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            image_h, image_w, _ = image.shape

            try:
                landmarks = results.pose_landmarks.landmark
                # Extract key joint coordinates
                left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                                 landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
                left_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                              landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
                left_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                              landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
                right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                                  landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
                right_elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x,
                               landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]
                right_wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x,
                               landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]
                left_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
                            landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
                left_knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x,
                             landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y]
                left_ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x,
                              landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]
                right_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,
                             landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]
                right_knee = [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x,
                              landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y]
                right_ankle = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x,
                               landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]

                joint_list = pd.DataFrame([])
                # Create DataFrame for joints
                for i, data_point in enumerate(landmarks):
                    joints = pd.DataFrame([{
                        'frame': count,
                        'id': i,
                        'x': data_point.x,
                        'y': data_point.y,
                        'z': data_point.z,
                        'vis': data_point.visibility
                    }])
                    joint_list = pd.concat([joint_list, joints], ignore_index=True)

                keypoints = [{'X': p.x, 'Y': p.y, 'Z': p.z} for p in landmarks]

                angle_list = pd.DataFrame([])
                angles = [
                    calculateAngle(right_shoulder, right_elbow, right_wrist),
                    calculateAngle(left_shoulder, left_elbow, left_wrist),
                    calculateAngle(right_elbow, right_shoulder, right_hip),
                    calculateAngle(left_elbow, left_shoulder, left_hip),
                    calculateAngle(right_shoulder, right_hip, right_knee),
                    calculateAngle(left_shoulder, left_hip, left_knee),
                    calculateAngle(right_hip, right_knee, right_ankle),
                    calculateAngle(left_hip, left_knee, left_ankle)
                ]
                angles = [int(a) for a in angles]

            except:
                pass

            joint_list_video = pd.concat([joint_list_video, joint_list], ignore_index=True)

        cv2.destroyAllWindows()
    return landmarks, keypoints, angles, image


# Function to detect pose on an image
def detectPose(image, pose, display=True):
    output_image = image.copy()
    imageRGB = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(imageRGB)
    height, width, _ = image.shape
    landmarks = []
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(output_image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                  mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=5, circle_radius=2),
                                  mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=5, circle_radius=2))
        for landmark in results.pose_landmarks.landmark:
            landmarks.append((int(landmark.x * width), int(landmark.y * height),
                              (landmark.z * width)))
    if display:
        mp_drawing.plot_landmarks(results.pose_world_landmarks, mp_pose.POSE_CONNECTIONS)
    else:
        return output_image, landmarks


# Convert landmarks to DataFrame
def convert_data(landmarks):
    df = pd.DataFrame(columns=['x', 'y', 'z', 'vis'])
    for i in range(len(landmarks)):
        new_row = pd.DataFrame([{
            "x": landmarks[i].x,
            "y": landmarks[i].y,
            "z": landmarks[i].z,
            "vis": landmarks[i].visibility
        }])
        df = pd.concat([df, new_row], ignore_index=True)
    return df


# Average function
def Average(lst):
    return sum(lst) / len(lst)

# Other functions remain unchanged (dif_compare, diff_compare_angle, compare_pose)
# You can keep them as-is from your original code

    

