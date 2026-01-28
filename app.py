print("--- EAGLE EYE SYSTEM STARTING ---")
import cv2
import time
import threading
import requests
import datetime
import os
import numpy as np
import mediapipe as mp
print("System modules loaded.", flush=True)
from flask import Flask, render_template, Response, request, redirect, url_for, jsonify
from ultralytics import YOLO

from database import get_db_session, setup_room_layout, Student, Bench, MalpracticeLog
from sqlalchemy.orm import joinedload
from PIL import Image

app = Flask(__name__)

# --- Configuration ---
# TODO: Move tokens to environment variables for production security
TELEGRAM_TOKEN = "8301319980:AAEBb6fQ3rr-qnQCgXKhqIjvZUtHf0OMKSo"
TELEGRAM_CHAT_ID = "6096363308"
ALERT_COOLDOWN = 10 
last_alert_time = 0

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset")
TRAINER_PATH = os.path.join(BASE_DIR, "trainer")
TRAINER_FILE = os.path.join(TRAINER_PATH, "trainer.yml")

# --- Control Flags ---
camera_active = True
head_turn_timers = {} # Key: student_key, Value: start_time
training_force_reload = True 

# Global Cache to prevent DB spam in video loop
student_cache = {} 

def reload_student_cache():
    global student_cache
    try:
        session = get_db_session()
        students = session.query(Student).all()
        student_cache = {s.id: {'name': s.name, 'roll': s.roll_number, 'sbranch': s.degree, 'stream': s.stream} for s in students}
        session.close()
        print(f"[System] Cached {len(student_cache)} student profiles.")
    except Exception as e:
        print(f"[Error] Failed to cache students: {e}")

# --- Load Models ---
print("[System] Loading YOLO Model...")
try:
    model = YOLO(os.path.join(BASE_DIR, 'yolov8n.pt')) 
except Exception as e:
    print(f"[Warning] YOLO failed to load: {e}")
    model = None

# MediaPipe Setup
print("[System] Loading MediaPipe...")
try:
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=10,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    print("[System] MediaPipe Loaded Successfully.")
except Exception as e:
    print(f"[ERROR] Init MediaPipe: {e}")
    face_mesh = None

# Face Recognition Setup
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
recognizer = None

# Initialize LBPH Recognizer
print("[System] Loading LBPH Recognizer...")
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
print("[System] Initializing Camera State...")
cap = None
output_frame = None
raw_frame = None
output_lock = threading.Lock()
camera_thread = None

def open_camera():
    global cap
    # Force close any existing reference
    if cap is not None:
        try:
            cap.release()
        except: pass
    cap = None
    
    print("[System] Scanning for cameras...")

    def attempt_connection(index, backend, backend_name, configure=False):
        global cap
        print(f"[Camera] Trying Index {index} ({backend_name}) [Config={configure}]...")
        try:
            if backend is not None:
                local_cap = cv2.VideoCapture(index, backend)
            else:
                local_cap = cv2.VideoCapture(index)

            if not local_cap.isOpened():
                print(f"[Camera] Failed to open {backend_name}")
                return False
            
            if configure:
                local_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                local_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                local_cap.set(cv2.CAP_PROP_FPS, 30)
            
            # Try reading with a timeout (Increased timeout for slow cameras)
            for i in range(50):
                ret, frame = local_cap.read()
                if ret and frame is not None and frame.size > 0:
                    print(f"[Camera] CONNECTION SUCCESS: {backend_name}")
                    cap = local_cap
                    return True
                time.sleep(0.1)
                
            print(f"[Camera] Timeout reading from {backend_name}")
            local_cap.release()
            return False
            
        except Exception as e:
            print(f"[Camera] Error {backend_name}: {e}")
            return False

    # Sequence of attempts
    # 1. DirectShow with Config (Best for Windows Webcams)
    if attempt_connection(0, cv2.CAP_DSHOW, "DirectShow-Config", configure=True): return

    # 2. DirectShow NO Config (Fallback if config fails)
    if attempt_connection(0, cv2.CAP_DSHOW, "DirectShow-Simple", configure=False): return
    
    # 3. Media Foundation (Newer Windows default)
    if attempt_connection(0, cv2.CAP_MSMF, "MediaFoundation", configure=False): return

    # 4. Default Backend - NO Config (Let OpenCV decide)
    if attempt_connection(0, None, "Default-Simple", configure=False): return
    
    # 5. External Camera
    if attempt_connection(1, cv2.CAP_DSHOW, "External", configure=True): return

    print("[Error] Failed to open any camera. Please check if camera is used by another app.")
    cap = None

def close_camera():
    global cap
    if cap and cap.isOpened():
        cap.release()
    cap = None

# --- Background Frame Processor ---
def camera_processing_loop():
    global output_frame, raw_frame, head_turn_timers, last_alert_time, cap
    
    print("[System] Background Camera Thread Started")
    while True:
        try:
            if not camera_active:
                with output_lock:
                    blank = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.putText(blank, "CAMERA PAUSED", (180, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 210, 255), 2)
                    output_frame = blank.copy()
                time.sleep(0.5)
                continue

            # Ensure Camera is Open
            if cap is None or not cap.isOpened():
                open_camera()
                if cap is None or not cap.isOpened():
                    with output_lock:
                        blank = np.zeros((480, 640, 3), dtype=np.uint8)
                        cv2.putText(blank, "CAMERA ERROR", (180, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                        output_frame = blank.copy()
                    time.sleep(1)
                    continue

            # Capture
            success, frame = cap.read()
            if not success:
                close_camera()
                continue
            
            # Processing
            annotated_frame = frame.copy()
            img_h, img_w, _ = frame.shape
            
            # 1. Face Recognition
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces_rects = face_cascade.detectMultiScale(gray, 1.3, 5)
            identified_students = []
            
            for (x, y, w, h) in faces_rects:
                name_text = "Unknown"
                roll_text = ""
                sbranch_text = ""
                stream_text = ""
                student_key = "Unknown"
                color = (0, 0, 255) 
                
                if recognizer:
                    try:
                        id_, confidence = recognizer.predict(gray[y:y+h, x:x+w])
                        if confidence < 85: 
                            student_info = student_cache.get(id_)
                            if student_info:
                                name_text = student_info['name']
                                sbranch_text = student_info.get('sbranch', '') or ""
                                stream_text = student_info.get('stream', '') or ""
                                roll_text = student_info['roll']
                                student_key = f"{name_text}_{roll_text}"
                                
                                # Debug print to verify data
                                # print(f"[DEBUG] Found {name_text}: Branch={sbranch_text}, Stream={stream_text}")

                                color = (0, 255, 0)
                                identified_students.append({'box': [x, y, x+w, y+h], 'name': name_text, 'roll': roll_text, 
                                                            'sbranch': sbranch_text, 'stream': stream_text, 'key': student_key})
                    except: pass

                cv2.rectangle(annotated_frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(annotated_frame, name_text, (x+5, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                if name_text != "Unknown":
                    # Display Roll Number
                    cv2.putText(annotated_frame, f"Roll: {roll_text}", (x+5, y+h+25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    
                    # Display Branch/Stream (handle defaults)
                    info_str = f"{sbranch_text} {stream_text}".strip()
                    if info_str:
                        cv2.putText(annotated_frame, info_str, (x+5, y+h+50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # 2. MediaPipe Head Pose
            try:
                if face_mesh: # Optimization: skip frames if needed
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = face_mesh.process(rgb_frame)
                    
                    if results.multi_face_landmarks:
                        for face_landmarks in results.multi_face_landmarks:
                            pitch, yaw = get_head_pose(annotated_frame, face_landmarks)
                            if pitch is not None and yaw is not None:
                                nose = face_landmarks.landmark[1]
                                nx, ny = int(nose.x * img_w), int(nose.y * img_h)
                                
                                matched_student = None
                                for stud in identified_students:
                                    bx1, by1, bx2, by2 = stud['box']
                                    if bx1 < nx < bx2 and by1 < ny < by2:
                                        matched_student = stud
                                        break
                                
                                current_key = matched_student['key'] if matched_student else "Unknown"
                                status_text = ""
                                if yaw < -15: status_text = "Left"
                                elif yaw > 15: status_text = "Right"
                                
                                current_time = time.time()
                                if status_text:
                                    if current_key not in head_turn_timers: head_turn_timers[current_key] = current_time
                                    elapsed = current_time - head_turn_timers[current_key]
                                    
                                    color_msg = (0, 165, 255)
                                    display_text = f"Status: {status_text} ({int(elapsed)}s)"
                                    if elapsed > 5:
                                        display_text = "MALPRACTICE ALERT!"
                                        color_msg = (0, 0, 255)
                                        if matched_student: trigger_alert(f"Head Turning({status_text})", matched_student['name'], matched_student['roll'])
                                        else: trigger_alert(f"Head Turning({status_text})")
                                    cv2.putText(annotated_frame, display_text, (nx, ny - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_msg, 2)
                                else:
                                    if current_key in head_turn_timers: del head_turn_timers[current_key]
            except Exception as e: print(f"[MP Error] {e}")

            # 3. YOLO Object Detection
            try:
                if model:
                    results_yolo = model(frame, verbose=False)
                    for r in results_yolo:
                        boxes = r.boxes
                        for box in boxes:
                            cls_id = int(box.cls[0])
                            label = model.names[cls_id]
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            conf = float(box.conf[0])
                            
                            if label == 'cell phone' and conf > 0.3:
                                # print(f"[DEBUG] Phone Detected! Conf: {conf:.2f}")
                                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                                cv2.putText(annotated_frame, f"PHONE {conf:.1f}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                                culprit_name, culprit_roll = None, None
                                if identified_students:
                                    # Logic to find closest face ...
                                    min_d = float('inf')
                                    ph_cx, ph_cy = (x1+x2)/2, (y1+y2)/2
                                    for stud in identified_students:
                                        fcx, fcy = (stud['box'][0]+stud['box'][2])/2, (stud['box'][1]+stud['box'][3])/2
                                        d = ((ph_cx-fcx)**2 + (ph_cy-fcy)**2)**0.5
                                        if d < min_d:
                                            min_d = d
                                            culprit_name = stud['name']
                                            culprit_roll = stud['roll']
                                trigger_alert("Cell Phone", culprit_name, culprit_roll)
            except Exception as e: print(f"[YOLO Error] {e}")

            # Update Global Frame
            with output_lock:
                output_frame = annotated_frame.copy()
                raw_frame = frame.copy()

        except Exception as e:
            print(f"[Camera Loop Error] {e}")
            time.sleep(1)

def start_camera_thread():
    global camera_thread
    if camera_thread is None or not camera_thread.is_alive():
        camera_thread = threading.Thread(target=camera_processing_loop, daemon=True)
        camera_thread.start()


# --- Helper: Train Model ---
def train_model():
    global recognizer
    print("[System] Training Face Recognition Model...")
    
    # Force reload flag (safe fallback)
    force_reload = globals().get('training_force_reload', True)
    
    faces = []
    ids = []
    
    if not os.path.exists(DATASET_PATH):
        os.makedirs(DATASET_PATH)

    image_paths = [os.path.join(DATASET_PATH, f) for f in os.listdir(DATASET_PATH)]
    
    if not image_paths:
        print("[Warning] No images to train.")
        return False, 0

    for image_path in image_paths:
        try:
            pil_image = Image.open(image_path).convert('L') 
            image_np = np.array(pil_image, 'uint8')
            filename = os.path.split(image_path)[-1]
            parts = filename.split(".")
            # Correctly handle potential underscore issues if ID is not clean
            id_ = int(parts[1])
            faces.append(image_np)
            ids.append(id_)
        except Exception as e:
            # print(f"[Skipping] {image_path}: {e}") # Silent skip to avoid clutter
            pass

    if force_reload or (faces and ids):
        if faces and ids:
            if not hasattr(cv2, 'face'):
                 print("[Error] cv2.face missing! Install opencv-contrib-python")
                 return False, 0
                 
            new_recognizer = cv2.face.LBPHFaceRecognizer_create()
            new_recognizer.train(faces, np.array(ids))
            if not os.path.exists(TRAINER_PATH):
                os.makedirs(TRAINER_PATH)
            new_recognizer.save(TRAINER_FILE)
            recognizer = new_recognizer 
            count = len(np.unique(ids))
            print(f"[System] Model trained with {count} students.")
            reload_student_cache() # Update cache after training
            return True, count
        else:
             print("[System] No valid data to train.")
             return False, 0
    
    return True, 0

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
        
        # 1. Log to Database
        try:
            session = get_db_session()
            student_id = None
            if roll_no:
                student = session.query(Student).filter_by(roll_number=roll_no).first()
                if student:
                    student_id = student.id
            
            new_log = MalpracticeLog(
                student_id=student_id,
                timestamp=timestamp,
                incident_type=label,
                description=f"Detected {label} during exam."
            )
            session.add(new_log)
            session.commit()
            session.close()
        except Exception as e:
            print(f"[Error] Failed to log malpractice: {e}")

        # 2. Send Telegram Alert
        if student_name and roll_no:
             msg = f"ALERT: {label} found! Student: {student_name} ({roll_no}) at {timestamp}"
        else:
             msg = f"ALERT: {label} found (Unknown Person) at {timestamp}"
             
        threading.Thread(target=send_telegram_alert, args=(msg,)).start()
        last_alert_time = current_time

# --- Head Pose Estimation ---
def get_head_pose(image, landmarks):
    img_h, img_w, _ = image.shape
    face_3d = []
    face_2d = []

    # 3D model points.
    model_points = np.array([
                            (0.0, 0.0, 0.0),             # Nose tip
                            (0.0, -330.0, -65.0),        # Chin
                            (-225.0, 170.0, -135.0),     # Left eye left corner
                            (225.0, 170.0, -135.0),      # Right eye right corne
                            (-150.0, -150.0, -125.0),    # Left Mouth corner
                            (150.0, -150.0, -125.0)      # Right mouth corner
                        ])

    # Corresponding 2D indices
    # Nose tip: 1, Chin: 152, Left Eye Left: 33, Right Eye Right: 263, Mouth Left: 61, Mouth Right: 291
    relevant_indices = [1, 152, 33, 263, 61, 291]
    
    points_2d = []
    for idx in relevant_indices:
        lm = landmarks.landmark[idx]
        points_2d.append([int(lm.x * img_w), int(lm.y * img_h)])
        
    if len(points_2d) != 6:
        return None, None
        
    face_2d = np.array(points_2d, dtype=np.float64)
    face_3d = model_points

    focal_length = 1 * img_w
    cam_matrix = np.array([ [focal_length, 0, img_h / 2],
                            [0, focal_length, img_w / 2],
                            [0, 0, 1]])

    dist_matrix = np.zeros((4, 1), dtype=np.float64)

    success, rot_vec, trans_vec = cv2.solvePnP(face_3d, face_2d, cam_matrix, dist_matrix)

    if not success:
        return None, None

    rmat, jac = cv2.Rodrigues(rot_vec)
    angles, mtxR, mtxQ, Qx, Qy, Qz = cv2.RQDecomp3x3(rmat)

    # angles[0] = Pitch, angles[1] = Yaw
    # OpenCV RQDecomp3x3 returns Euler angles in degrees
    pitch = angles[0]
    yaw = angles[1]
    
    # print(f"[DEBUG] Head Pose - Pitch: {pitch:.2f}, Yaw: {yaw:.2f}") # Uncomment for calibration
    
    return pitch, yaw

# --- Stream Generator ---
def generate_frames():
    global output_frame, output_lock
    
    while True:
        with output_lock:
            if output_frame is None:
                # Initial wait or no frame yet
                frame_to_encode = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(frame_to_encode, "System Loading...", (180, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            else:
                frame_to_encode = output_frame.copy()
        
        try:
            ret, buffer = cv2.imencode('.jpg', frame_to_encode)
            if not ret:
                time.sleep(0.1)
                continue
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        except Exception as e:
            pass
        
        time.sleep(0.04)

# --- Routes ---

@app.route('/')
def index():
    session = get_db_session() # Open Session
    try:
        # Eager load student to minimize lazy load issues
        benches = session.query(Bench).options(joinedload(Bench.student)).all()
        students = session.query(Student).all()
        
        # Get distinct room numbers
        rooms = [r[0] for r in session.query(Bench.room_number).distinct().all()]
        
        # Render template explicitly BEFORE closing session
        # This prevents DetachedInstanceError when Jinja loops through SQLAlchemy objects
        return render_template('dashboard.html', benches=benches, students=students, rooms=rooms, camera_active=camera_active)
        
    except Exception as e:
        print(f"[Render Error] {e}")
        return f"<h3>System Error</h3><p>{str(e)}</p>"
    finally:
        session.close() # Close session only after rendering is complete

@app.route('/logs')
def view_logs():
    session = get_db_session()
    logs = session.query(MalpracticeLog).options(joinedload(MalpracticeLog.student)).order_by(MalpracticeLog.id.desc()).all()
    session.close()
    return jsonify([{
        "id": l.id,
        "timestamp": l.timestamp,
        "type": l.incident_type,
        "student": l.student.name if l.student else "Unknown",
        "roll": l.student.roll_number if l.student else "-"
    } for l in logs])

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/toggle_camera', methods=['POST'])
def toggle_camera():
    global camera_active
    camera_active = not camera_active
    return jsonify({"status": "success", "camera_active": camera_active})

@app.route('/setup', methods=['POST'])
def setup_classroom():
    # New Form Parameters
    room_no = request.form.get('room_no', "Default")
    rows = int(request.form.get('rows'))
    benches_per_row = int(request.form.get('benches_per_row'))
    seats_per_bench = int(request.form.get('seats_per_bench'))
    
    # We now allow adding/updating individual rooms
    setup_room_layout(room_no, rows, benches_per_row, seats_per_bench)
    
    return redirect(url_for('index'))

@app.route('/assign', methods=['POST'])
def assign_student():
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
    try:
        data = request.json
        name = data.get('name')
        roll_no = data.get('roll_no')
        degree = data.get('degree')
        stream = data.get('stream')
        
        if not name or not roll_no:
             return jsonify({"status": "error", "message": "Missing name or roll number"})

        session = get_db_session()
        student = session.query(Student).filter_by(roll_number=roll_no).first()
        
        if not student:
            student = Student(name=name, roll_number=roll_no, degree=degree, stream=stream, is_registered=True)
            session.add(student)
        else:
            student.name = name
            # Update degree and stream if provided (or update regardless)
            if degree: student.degree = degree
            if stream: student.stream = stream
            student.is_registered = True
        
        session.commit()
        student_id = student.id
        
        with output_lock:
            if raw_frame is None:
                session.close()
                return jsonify({"status": "error", "message": "Camera not active"})
            frame = raw_frame.copy()
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        if len(faces) == 0:
            session.close()
            return jsonify({"status": "error", "message": "No face detected in frame"})
            
        for (x, y, w, h) in faces:
            if not os.path.exists(DATASET_PATH): 
                os.makedirs(DATASET_PATH)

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
    try:
        # Reload global recognizer
        global recognizer
        success, count = train_model()
        if success:
             return jsonify({"status": "success", "message": f"Model trained with {count} students!"})
        else:
             return jsonify({"status": "error", "message": "Training failed or no data found."})
    except Exception as e:
        print(f"Train Error: {e}")
        return jsonify({"status": "error", "message": "Training failed internal error."})

if __name__ == '__main__':
    print("[System] Starting EagleEye Pro Server...")
    start_camera_thread()
    
    # Define placeholder variable to avoid errors if logic changed
    training_force_reload = True 

    # Load cache on startup
    reload_student_cache()

    # Initialize DB with defaults if needed
    # setup_room_layout(room_no="204", rows=4, benches_per_row=4, seats_per_bench=2)  # Example Default
    
    if os.path.exists(DATASET_PATH): 
        print("[System] Checking for existing model...")
        if not os.path.exists(TRAINER_FILE):
             print("[System] No trainer file found. Please click 'Train Model' in dashboard.")
    
    try:
        print("[System] Launching Flask App on http://localhost:5050")
        # Threaded=True to handle video feed and main requests concurrently
        # Debug=True enables detailed error pages in browser if something crashes
        app.run(host='0.0.0.0', port=5050, debug=True, threaded=True, use_reloader=False)
    except Exception as e:
        print(f"[CRITICAL ERROR] Failed to start server: {e}")
