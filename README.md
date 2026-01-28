# Eagle Eye - AI Smart Surveillance System

A comprehensive AI-powered surveillance and exam proctoring system designed to monitor environments, detect malpractice, and provide real-time alerts. This system utilizes Computer Vision (OpenCV, MediaPipe, YOLOv8) and a Flask-based web dashboard.

##  Features

*   **Real-time Monitoring:** Live video feed processing for surveillance.
*   **AI-Based Detection:**
    *   Face Detection & Tracking.
    *   Person Detection (using YOLOv8).
    *   Malpractice Detection (Head gaze analysis, unauthorized devices, multiple people).
*   **Web Dashboard:** Interactive Flask interface for admins to monitor students/users.
*   **Database Integration:** Management of students, benches, and malpractice logs using SQLite & SQLAlchemy.
*   **Instant Alerts:** Integration with Telegram to send automated alerts when suspicious activity is detected.

##  Tech Stack

*   **Language:** Python 3.9+
*   **Web Framework:** Flask
*   **Computer Vision:** OpenCV, MediaPipe, Ultralytics YOLOv8
*   **Database:** SQLite, SQLAlchemy
*   **Frontend:** HTML, JavaScript (Templates)

##  Project Structure

`
smart_surveillance_system/
 app.py              # Main Flask application entry point
 database.py         # Database models and setup
 main.py            # Standalone surveillance script
 requirements.txt    # Python dependencies
 yolov8n.pt         # Pre-trained YOLO model weights
 dataset/            # Student images for recognition
 templates/          # HTML templates for the dashboard
 trainer/           # Training scripts/data
`

##  Installation

1.  **Clone the Repository**
    `ash
    git clone https://github.com/your-username/smart_surveillance_system.git
    cd smart_surveillance_system
    `

2.  **Install Dependencies**
    It is recommended to use a virtual environment.
    `ash
    pip install -r requirements.txt
    `

3.  **Database Setup**
    The system uses SQLite. The database (exam_system_v5.db) will be initialized automatically or via database.py configurations.

##  Usage

### Running the Web Dashboard
Start the Flask application to view the admin interface and live feed.
`ash
python app.py
`
*   Access the dashboard at http://127.0.0.1:5000.

### Running the Standalone Script
For simple monitoring without the web interface:
`ash
python main.py
`

##  Configuration

### Telegram Alerts
To enable Telegram notifications, update the credentials in main.py or pp.py:
`python
TELEGRAM_TOKEN = "YOUR_BOT_TOKEN"
TELEGRAM_CHAT_ID = "YOUR_CHAT_ID"
`

##  Contributing

1.  Fork the project.
2.  Create your feature branch (git checkout -b feature/AmazingFeature).
3.  Commit your changes (git commit -m 'Add some AmazingFeature').
4.  Push to the branch (git push origin feature/AmazingFeature).
5.  Open a Pull Request.
