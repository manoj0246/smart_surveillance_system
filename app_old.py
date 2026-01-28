import cv2
import time
import threading
import requests
import datetime
import os
import numpy as np
from flask import Flask, render_template, Response, request, redirect, url_for, jsonify
from ultralytics import YOLO
from database import get_db_session, init_db, Student, Bench
from sqlalchemy.orm import joinedload
from PIL import Image

app = Flask(__name__)

# --- Configuration ---
TELEGRAM_TOKEN = "8301319980:AAEBb6fQ3rr-qnQCgXKhqIjvZUtHf0OMKSo"
TELEGRAM_CHAT_ID = "6096363308"
ALERT_COOLDOWN = 10 
last_alert_time = 0

DATASET_PATH = "dataset"
TRAINER_PATH = "trainer"
TRAINER_FILE = os.path.join(TRAINER_PATH, "trainer.yml")

# --- Load Models ---
model = YOLO('yolov8n.pt') 

# Face Recognition Setup
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
recognizer = None

# Initialize LBPH Recognizer
try:
    if hasattr(cv2, 'face'):
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        if os.path.exists(TRAINER_FILE):
            recognizer.read(TRAINER_FILE)
            print("[System] Face Recognition model loaded.")
        else:
            print("[System] No training data found. Face recognition disabled until training.")
            recognizer = None
    else:
        print("[Error] 'opencv-contrib-python' not installed. Face recognition disabled.")
except Exception as e:
    print(f"[Error] Initializing recognizer: {e}")

# --- Global Video Capture ---
cap = cv2.VideoCapture(0)
# To avoid thread contention
latest_frame = None
latest_frame_lock = threading.Lock()

# --- Helper: Train Model ---
def train_model():
    global recognizer
    print("[System] Training Face Recognition Model...")
    
    faces = []
    ids = []
    
    if not os.path.exists(DATASET_PATH):
        os.makedirs(DATASET_PATH)

    image_paths = [os.path.join(DATASET_PATH, f) for f in os.listdir(DATASET_PATH)]
    
    if not image_paths:
        print("[Warning] No images to train.")
        return

    for image_path in image_paths:
        try:
            # Using PIL to open grayscale
            pil_image = Image.open(image_path).convert('L') 
            image_np = np.array(pil_image, 'uint8')
            
            # Extract ID from filename: User.1.1.jpg (User.ID.Sample.jpg)
            filename = os.path.split(image_path)[-1]
            parts = filename.split(".")
            id_ = int(parts[1])
            
            faces.append(image_np)
            ids.append(id_)
        except Exception as e:
            print(f"[Skipping] {image_path}: {e}")

    if not hasattr(cv2, 'face'):
        return

    if faces and ids:
        new_recognizer = cv2.face.LBPHFaceRecognizer_create()
        new_recognizer.train(faces, np.array(ids))
        if not os.path.exists(TRAINER_PATH):
            os.makedirs(TRAINER_PATH)
        new_recognizer.save(TRAINER_FILE)
        
        recognizer = new_recognizer # Update global instance
        print(f"[System] Model trained with {len(np.unique(ids))} students.")
    else:
        print("[System] No valid data to train.")


# --- Alert System ---
def send_telegram_alert(message):
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message}
        requests.post(url, json=payload)
    except Exception as e:
        print(f"[Error] Failed to send alert: {e}")

def trigger_alert(label, student_name=None, roll_no=None):
    global last_alert_time
    current_time = time.time()
    if current_time - last_alert_time > ALERT_COOLDOWN:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if student_name and roll_no:
             msg = f"ALERT: {label} found! Student: {student_name} ({roll_no}) at {timestamp}"
        else:
             msg = f"ALERT: {label} found (Unknown Student) at {timestamp}"
             
        threading.Thread(target=send_telegram_alert, args=(msg,)).start()
        last_alert_time = current_time

# --- Helper to calculate IoU or distance for associating objects with faces ---
def is_close(box1, box2, threshold=200):
   # box: x1, y1, x2, y2
   # Simple center distance check
   c1_x, c1_y = (box1[0] + box1[2]) / 2, (box1[1] + box1[3]) / 2
   c2_x, c2_y = (box2[0] + box2[2]) / 2, (box2[1] + box2[3]) / 2
   dist = ((c1_x - c2_x)**2 + (c1_y - c2_y)**2)**0.5
   return dist < threshold

# --- Video Streaming Generator ---
def generate_frames():
    global latest_frame
    while True:
        success, frame = cap.read()
        if not success:
            break
        
        # Update global frame for capture API
        with latest_frame_lock:
            latest_frame = frame.copy()

        annotated_frame = frame.copy()
        
        # 1. Face Recognition
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces_rects = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        # Store identified faces: list of {'box': [x1,y1,x2,y2], 'name': str, 'roll': str}
        identified_students = []
        
        unknown_person_present = False
        
        for (x, y, w, h) in faces_rects:
            # Recognize
            name_text = "Unknown"
            roll_text = ""
            color = (0, 0, 255) # Red for unknown
            
            if recognizer:
                try:
                    id_, confidence = recognizer.predict(gray[y:y+h, x:x+w])
                    if confidence < 85: 
                        session = get_db_session()
                        student = session.query(Student).filter_by(id=id_).first()
                        session.close()
                        
                        if student:
                            name_text = student.name
                            roll_text = student.roll_number
                            color = (0, 255, 0) # Green for valid
                            
                            identified_students.append({
                                'box': [x, y, x+w, y+h],
                                'name': name_text,
                                'roll': roll_text
                            })
                        else:
                            name_text = f"Student #{id_}"
                    else:
                        unknown_person_present = True
                except:
                    unknown_person_present = True
            else:
                name_text = "Detecting..." 
            
            if name_text == "Unknown":
                unknown_person_present = True

            cv2.rectangle(annotated_frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(annotated_frame, name_text, (x+5, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # 2. Object Detection (Phones)
        results = model(frame, verbose=False)
        for r in results:
            boxes = r.boxes
            for box in boxes:
                cls_id = int(box.cls[0])
                label = model.names[cls_id]
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                
                if label == 'cell phone' and conf > 0.4:
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                    cv2.putText(annotated_frame, "PHONE DETECTED", (x1, y1-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                    
                    # Associate with student
                    culprit_name = None
                    culprit_roll = None
                    
                    # Simple heuristic: If only one student is visible, blame them.
                    # If multiple, find the closest face to the phone.
                    if len(identified_students) == 1:
                        culprit_name = identified_students[0]['name']
                        culprit_roll = identified_students[0]['roll']
                    elif len(identified_students) > 1:
                        # Find closest face
                        min_dist = float('inf')
                        for stud in identified_students:
                           # Calculate distance between phone center and face center
                           ph_cx, ph_cy = (x1+x2)/2, (y1+y2)/2
                           f_cx, f_cy = (stud['box'][0]+stud['box'][2])/2, (stud['box'][1]+stud['box'][3])/2
                           dist = ((ph_cx-f_cx)**2 + (ph_cy-f_cy)**2)**0.5
                           
                           if dist < min_dist:
                               min_dist = dist
                               culprit_name = stud['name']
                               culprit_roll = stud['roll']
                    
                    trigger_alert("Cell Phone", culprit_name, culprit_roll)

        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# --- Routes ---

@app.route('/')
def index():
    session = get_db_session()
    benches = session.query(Bench).options(joinedload(Bench.student)).all()
    students = session.query(Student).all() # For list
    session.close()
    return render_template('dashboard.html', benches=benches, students=students)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/setup', methods=['POST'])
def setup_classroom():
    rows = int(request.form.get('rows'))
    seats = int(request.form.get('seats'))
    init_db(rows, seats, reset=True)
    return redirect(url_for('index'))

@app.route('/assign', methods=['POST'])
def assign_student():
    # If standard assign method (from dropdown)
    roll_no = request.form.get('roll_no')
    bench_id = request.form.get('bench_id')
    
    session = get_db_session()
    student = session.query(Student).filter_by(roll_number=roll_no).first()
    if student and bench_id:
        student.bench_id = int(bench_id)
        session.commit()
    session.close()
    return redirect(url_for('index'))

@app.route('/capture_face', methods=['POST'])
def capture_face():
    # AJAX Endpoint to capture face for a student
    try:
        data = request.json
        name = data.get('name')
        roll_no = data.get('roll_no')
        
        if not name or not roll_no:
             return jsonify({"status": "error", "message": "Missing name or roll number"})

        session = get_db_session()
        student = session.query(Student).filter_by(roll_number=roll_no).first()
        
        if not student:
            # Register new student
            student = Student(name=name, roll_number=roll_no, is_registered=True)
            session.add(student)
        else:
            # Update existing
            student.name = name
            student.is_registered = True
        
        session.commit()
            
        student_id = student.id
        
        # Take sample
        with latest_frame_lock:
            if latest_frame is None:
                session.close()
                return jsonify({"status": "error", "message": "Camera not active"})
            frame = latest_frame.copy()
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        if len(faces) == 0:
            session.close()
            return jsonify({"status": "error", "message": "No face detected in frame"})
            
        for (x, y, w, h) in faces:
            # Save the face
            if not os.path.exists(DATASET_PATH): 
                os.makedirs(DATASET_PATH)

            # Format: User.ID.SampleNum.jpg
            existing_files = [f for f in os.listdir(DATASET_PATH) if f.startswith(f"User.{student_id}.")]
            sample_num = len(existing_files) + 1
            
            cv2.imwrite(f"{DATASET_PATH}/User.{student_id}.{sample_num}.jpg", gray[y:y+h, x:x+w])
            
            if sample_num >= 50:
                break
        
        session.close()
        return jsonify({"status": "success", "message": f"Captured sample {sample_num}", "count": sample_num})

    except Exception as e:
        print(f"Error in capture_face: {e}")
        return jsonify({"status": "error", "message": str(e)})

@app.route('/train', methods=['POST'])
def train_faces():
    train_model()
    return jsonify({"status": "success", "message": "Model trained successfully!"})

if __name__ == '__main__':
    # Initialize stuff
    init_db(rows=5, seats_per_row=4)
    # Try training once on startup
    if os.path.exists(DATASET_PATH): 
        train_model()
        
    app.run(host='0.0.0.0', port=5000, debug=False)
