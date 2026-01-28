import cv2
import mediapipe as mp
import time
import threading
import requests
import datetime

# --- Configuration ---
# Replace these with your actual Telegram bot details
TELEGRAM_TOKEN = "8301319980:AAEBb6fQ3rr-qnQCgXKhqIjvZUtHf0OMKSo"
TELEGRAM_CHAT_ID = "6096363308"

# --- Global Variables ---
alert_sent_time = 0
ALERT_COOLDOWN = 10  # Seconds between alerts to avoid spamming
last_seen_time = time.time()
is_student_present = True

# --- Telegram Alert System ---
def send_telegram_alert(message):
    """
    Sends a message to the specified Telegram Chat ID.
    This function is designed to be run in a separate thread.
    """
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        payload = {
            "chat_id": TELEGRAM_CHAT_ID,
            "text": message
        }
        requests.post(url, json=payload)
        print(f"[System] Alert sent: {message}")
    except Exception as e:
        print(f"[Error] Failed to send alert: {e}")

def trigger_alert(reason):
    """
    Wrapper to handle threading and cooldowns for alerts.
    """
    global alert_sent_time
    current_time = time.time()
    
    # Check if enough time has passed since the last alert
    if current_time - alert_sent_time > ALERT_COOLDOWN:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        message = f"Alert: {reason} at {timestamp}"
        
        # Run network request in a separate thread to prevent video freezing
        # Threading is crucial here because network I/O is blocking.
        t = threading.Thread(target=send_telegram_alert, args=(message,))
        t.start()
        
        alert_sent_time = current_time

# --- MediaPipe Setup (The "Deep Learning" Core) ---
# MediaPipe Pose solution utilizes a two-step detector-tracker pipeline.
# 1. A detector first locates the person/pose region-of-interest (ROI) within the frame.
# 2. A tracker then predicts all 33 pose landmarks strictly within this ROI using a CNN.
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Initialize Face Detection (Better for creating bounding boxes and counting people)
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(min_detection_confidence=0.6)

# 'min_detection_confidence' and 'min_tracking_confidence' help balance between
# triggering the heavy detection model vs just tracking landmarks frame-to-frame.
# Increased confidence to avoid detecting animals/objects as humans
pose = mp_pose.Pose(
    min_detection_confidence=0.65,
    min_tracking_confidence=0.65
)

# --- Main Video Loop ---
# Use DirectShow (cv2.CAP_DSHOW) on Windows for faster/more reliable access
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Error: Could not access the webcam.")
    exit()

# Allow camera to warm up
print("Camera warming up...")
time.sleep(2)

cv2.namedWindow('Smart Examination Hall Surveillance', cv2.WINDOW_NORMAL)
print("Surveillance System Started... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture frame from camera.")
        break
    
    # print("Frame captured successfully, processing...") # Debug print

    # MediaPipe works with RGB images, OpenCV loads in BGR
    # We must convert BGR -> RGB before passing to the neural network
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Process the frame with the Pose model (CNN inference for landmarks)
    # print("Processing AI models...") # Uncomment to debug speed
    pose_results = pose.process(image_rgb)
    
    # Process for Face Detection (to count students and verify human presence)
    face_results = face_detection.process(image_rgb)
    
    current_time = time.time()
    
    # --- Logic: Student Presence Detection ---
    # We combine Pose + Face detection for robust "Human Only" verification.
    detection_confirmed = False
    student_count = 0
    
    if face_results.detections:
        student_count = len(face_results.detections)
        detection_confirmed = True
        
        # Draw face bounding boxes
        for detection in face_results.detections:
            mp_drawing.draw_detection(frame, detection)

    # Pose logic (Draws skeleton on the primary person)
    # pose_results.pose_landmarks will be None if the model cannot detect a person with sufficient confidence.
    if pose_results.pose_landmarks:
        detection_confirmed = True
        # Draw the "AI Analysis" - Skeleton connections
        mp_drawing.draw_landmarks(
            frame, 
            pose_results.pose_landmarks, 
            mp_pose.POSE_CONNECTIONS
        )
    
    if detection_confirmed:
        # Student(s) detected
        last_seen_time = current_time
        is_student_present = True
        
        status_color = (0, 255, 0)
        status_text = f"Status: Present (Count: {student_count})"
        
        # Optional: Alert if too many people (Malpractice)
        if student_count > 1:
            status_text = f"Status: Multiple Students Detected ({student_count})!"
            status_color = (0, 165, 255) # Orange warning
        
        cv2.putText(frame, status_text, (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
                    
    else:
        # Student NOT detected (landmarks missing)
        # Check how long they have been missing
        time_absent = current_time - last_seen_time
        
        if time_absent > 5:
            cv2.putText(frame, "Status: ALERT - Student Missing!", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            trigger_alert("Malpractice Detected: Student Left Seat")
        else:
            # Warning phase
            cv2.putText(frame, f"Status: Warning (Absent: {int(time_absent)}s)", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)

    # Display the result
    # print("Displaying frame...") # Debug print
    cv2.imshow('Smart Examination Hall Surveillance', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
