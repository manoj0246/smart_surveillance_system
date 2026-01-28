
import mediapipe as mp
print("Imported")
try:
    mp_face_mesh = mp.solutions.face_mesh
    print("Soln accessed")
    face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1)
    print("Mesh created")
except Exception as e:
    print(f"Error: {e}")
