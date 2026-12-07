"""
Paramètres globaux de l'application robot suiveur de propriétaire.
Toutes les constantes configurables sont centralisées ici.
"""

import os

# --- Répertoires de base ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OWNER_IMAGES_DIR = os.path.join(DATA_DIR, "owner")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# --- Caméra ---
CAMERA_INDEX = 0                # Indice de la caméra USB/webcam
FRAME_WIDTH = 640               # Largeur de la capture vidéo
FRAME_HEIGHT = 480              # Hauteur de la capture vidéo
TARGET_FPS = 30                 # Fréquence d'images cible

# --- Détection YOLOv8 ---
YOLO_MODEL_NAME = "yolov8n.pt"  # Modèle léger pour Raspberry Pi
YOLO_CONFIDENCE_THRESHOLD = 0.4 # Seuil de confiance minimum
YOLO_IOU_THRESHOLD = 0.5        # Seuil IoU pour la suppression des doublons
PERSON_CLASS_ID = 0             # Identifiant de la classe "personne" dans COCO

# --- Re-identification (OSNet ONNX) ---
REID_MODEL_FILENAME = "osnet_ain_x0_25.onnx"
REID_MODEL_PATH = os.path.join(MODELS_DIR, REID_MODEL_FILENAME)
REID_INPUT_WIDTH = 128          # Largeur d'entrée du modèle OSNet
REID_INPUT_HEIGHT = 256         # Hauteur d'entrée du modèle OSNet
REID_SIMILARITY_THRESHOLD = 0.5 # Seuil de similarité cosinus pour identifier le propriétaire

# --- Normalisation ImageNet pour le modèle Re-ID ---
REID_MEAN = [0.485, 0.456, 0.406]
REID_STD = [0.229, 0.224, 0.225]

# --- Analyse de pose MediaPipe ---
POSE_MIN_DETECTION_CONFIDENCE = 0.5
POSE_MIN_TRACKING_CONFIDENCE = 0.5
POSE_HISTORY_SIZE = 5           # Nombre de frames pour calculer la direction

# --- Enregistrement du propriétaire ---
REGISTRATION_TARGET_COUNT = 80  # Nombre total d'images à capturer
REGISTRATION_VIEWPOINTS = [     # Points de vue en degrés (rotation lente du propriétaire)
    "Front", "Front-Right", "Right", "Back-Right",
    "Back", "Back-Left", "Left", "Front-Left"
]
BLUR_THRESHOLD = 80.0           # Seuil de variance Laplacien (images floues rejetées)
MIN_CROP_SIZE = 64              # Taille minimale en pixels d'un crop valide

# --- Navigation ---
NAVIGATION_CENTER_TOLERANCE = 0.20    # Tolérance centrale (fraction de la largeur du frame)
NAVIGATION_PROXIMITY_THRESHOLD = 0.60  # Seuil de proximité (fraction de la hauteur du frame)
NAVIGATION_LOST_TIMEOUT_FRAMES = 30    # Frames avant de déclarer le propriétaire perdu
NAVIGATION_STOP_DISTANCE_CM = 300      # Arrêt si le propriétaire est à moins de 300 cm

# --- Estimation de distance (modèle sténopé) ---
# distance_cm = (REAL_PERSON_HEIGHT_CM * CAMERA_FOCAL_LENGTH_PX) / bbox_height_px
REAL_PERSON_HEIGHT_CM = 170            # Hauteur moyenne d'une personne (cm)
CAMERA_FOCAL_LENGTH_PX = 600           # Longueur focale estimée (pixels) — calibrer si nécessaire

# --- Firebase ---
FIREBASE_CREDENTIALS = os.path.join(BASE_DIR, "serviceAccountKey.json")
FIREBASE_DB_URL = "https://tracking-car-76324-default-rtdb.firebaseio.com/"
FIREBASE_ROBOT_PATH = "robot"        # Chemin dans la base de données Firebase
FIREBASE_PUBLISH_INTERVAL_MS = 150   # Intervalle minimum entre les publications (ms)

# --- Interface utilisateur ---
COLOR_OWNER = (0, 220, 0)       # Vert — propriétaire identifié
COLOR_PERSON = (0, 165, 255)    # Orange — autre personne
COLOR_LOST = (0, 0, 220)        # Rouge — suivi perdu
COLOR_HUD = (255, 255, 255)     # Blanc — texte HUD
FONT = 0                        # cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.55
FONT_THICKNESS = 1
HUD_LINE_HEIGHT = 22            # Espacement vertical entre les lignes HUD
