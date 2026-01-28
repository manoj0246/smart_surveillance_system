print("Importing cv2...")
import cv2
print("cv2 imported.")

print("Importing mediapipe...")
import mediapipe as mp
print("mediapipe imported.")

print("Initializing Pose model...")
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
print("Pose model initialized.")

print("Opening camera...")
cap = cv2.VideoCapture(0)
if cap.isOpened():
    print("Camera opened successfully.")
    cap.release()
else:
    print("Failed to open camera.")
