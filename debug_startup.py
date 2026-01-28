import sys
print("Step 1: Imports Start")
try:
    import cv2
    print("Step 2: CV2 Imported", cv2.__version__)
except Exception as e:
    print("CV2 Fail:", e)

try:
    import numpy
    print("Step 3: Numpy Imported", numpy.__version__)
except Exception as e:
    print("Numpy Fail:", e)

try:
    from ultralytics import YOLO
    print("Step 4: YOLO Imported")
except Exception as e:
    print("YOLO Fail:", e)

try:
    import mediapipe as mp
    print("Step 5: MediaPipe Imported")
except Exception as e:
    print("MediaPipe Fail:", e)

try:
    import tensorflow
    print("Step 6: TensorFlow Imported", tensorflow.__version__)
except Exception as e:
    print("TensorFlow Fail:", e)

print("Step 7: All Good")
