"""
Point d'entrée principal du robot suiveur de propriétaire.
Orchestre l'ensemble du pipeline : caméra → détection → identification → navigation → Firebase.

Raccourcis clavier :
    ESPACE : Démarrer / recommencer l'enregistrement du propriétaire
    G      : Afficher la galerie d'images enregistrées
    R      : Supprimer le profil du propriétaire
    ESC    : Quitter l'application
"""

import logging
import os
import sys
import time

import cv2

# Ajout du répertoire racine au chemin Python pour les imports absolus
_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT_DIR)

from config import settings
from src.camera_service import CameraService
from src.detector import PersonDetector
from src.firebase_publisher import FirebasePublisher
from src.navigator import Navigator, NavigationCommand, CommandPacket
from src.owner_tracker import OwnerTracker
from src.pose_analyzer import PoseAnalyzer
from src.reid_engine import ReIdEngine
from src.registration import RegistrationManager
from src.ui import UIRenderer

# Configuration du journal de bord
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(name)s : %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _compute_fps(timestamps: list[float]) -> float:
    """
    Calcule la fréquence d'images à partir d'un historique d'horodatages.

    Args:
        timestamps: Liste des derniers horodatages de frame (secondes).

    Returns:
        FPS calculé (0 si moins de 2 frames).
    """
    if len(timestamps) < 2:
        return 0.0
    elapsed = timestamps[-1] - timestamps[0]
    return (len(timestamps) - 1) / elapsed if elapsed > 0 else 0.0


def _load_reid_engine() -> ReIdEngine | None:
    """
    Tente de charger le moteur Re-ID ONNX.
    Affiche un avertissement clair si le modèle est absent.

    Returns:
        Instance ReIdEngine ou None si le modèle est introuvable.
    """
    try:
        return ReIdEngine(settings.REID_MODEL_PATH)
    except FileNotFoundError:
        logger.warning(
            "Modèle Re-ID introuvable. Le suivi sera désactivé.\n"
            "Exécutez : python tools/export_reid_model.py"
        )
        return None


def _build_initial_command() -> CommandPacket:
    """Construit un paquet de commande initial neutre."""
    return CommandPacket(
        command=NavigationCommand.STOP,
        confidence=0.0,
        owner_detected=False,
        timestamp_ms=int(time.time() * 1000),
        distance_cm=0.0,
    )


def main() -> None:
    """
    Fonction principale — boucle de traitement vidéo en temps réel.

    Initialise tous les services, puis entre dans la boucle principale qui :
    1. Lit le frame courant de la caméra
    2. Traite l'enregistrement si en cours
    3. Détecte et suit les personnes avec YOLOv8n + ByteTrack
    4. Identifie le propriétaire par fusion Re-ID / couleur / hauteur
    5. Estime la distance en cm via le modèle sténopé
    6. Calcule la commande de navigation (Forward/Left/Right/Stop)
    7. Superpose le squelette MediaPipe Pose sur le propriétaire
    8. Publie sur Firebase et affiche en console à chaque changement
    9. Met à jour l'affichage
    """
    logger.info("Démarrage du robot suiveur de propriétaire.")
    logger.info(f"Répertoire racine : {_ROOT_DIR}")

    # ── Initialisation des services ──────────────────────────────────────────

    # Service caméra (auto-détection RPi / USB)
    camera = CameraService(
        camera_index=settings.CAMERA_INDEX,
        width=settings.FRAME_WIDTH,
        height=settings.FRAME_HEIGHT,
        fps=settings.TARGET_FPS,
    )

    # Détecteur YOLOv8n + ByteTrack
    logger.info("Chargement du modèle YOLOv8n...")
    detector = PersonDetector(
        model_name=settings.YOLO_MODEL_NAME,
        confidence_threshold=settings.YOLO_CONFIDENCE_THRESHOLD,
        iou_threshold=settings.YOLO_IOU_THRESHOLD,
    )

    # Moteur Re-ID ONNX (optionnel — avertissement si absent)
    reid_engine = _load_reid_engine()

    # Analyseur de pose MediaPipe
    pose_analyzer = PoseAnalyzer(
        min_detection_confidence=settings.POSE_MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=settings.POSE_MIN_TRACKING_CONFIDENCE,
        history_size=settings.POSE_HISTORY_SIZE,
    )

    # Traqueur du propriétaire (fusion multi-critères)
    owner_tracker: OwnerTracker | None = None
    if reid_engine is not None:
        owner_tracker = OwnerTracker(
            reid_engine=reid_engine,
            pose_analyzer=pose_analyzer,
            similarity_threshold=settings.REID_SIMILARITY_THRESHOLD,
            occlusion_timeout_frames=settings.NAVIGATION_LOST_TIMEOUT_FRAMES,
        )

    # Navigateur de commandes (avec estimation de distance en cm)
    navigator = Navigator(
        frame_width=settings.FRAME_WIDTH,
        frame_height=settings.FRAME_HEIGHT,
        center_tolerance=settings.NAVIGATION_CENTER_TOLERANCE,
        proximity_threshold=settings.NAVIGATION_PROXIMITY_THRESHOLD,
        stop_distance_cm=settings.NAVIGATION_STOP_DISTANCE_CM,
        focal_length_px=settings.CAMERA_FOCAL_LENGTH_PX,
        person_height_cm=settings.REAL_PERSON_HEIGHT_CM,
    )

    # Publisher Firebase (schéma ESP32 : identification / distance / status)
    firebase_publisher = FirebasePublisher(
        credentials_path=settings.FIREBASE_CREDENTIALS,
        database_url=settings.FIREBASE_DB_URL,
        robot_path=settings.FIREBASE_ROBOT_PATH,
        publish_interval_ms=settings.FIREBASE_PUBLISH_INTERVAL_MS,
    )

    # Gestionnaire d'enregistrement
    registration_manager = RegistrationManager(
        output_dir=settings.OWNER_IMAGES_DIR,
        detector=detector,
        target_count=settings.REGISTRATION_TARGET_COUNT,
        blur_threshold=settings.BLUR_THRESHOLD,
        min_crop_size=settings.MIN_CROP_SIZE,
    )

    # Interface utilisateur OpenCV
    ui = UIRenderer(
        frame_width=settings.FRAME_WIDTH,
        frame_height=settings.FRAME_HEIGHT,
    )

    # ── Chargement d'un profil existant au démarrage ─────────────────────────
    existing_images = registration_manager.get_registered_images()
    if existing_images and owner_tracker is not None:
        logger.info(f"Profil existant trouvé ({len(existing_images)} images). Chargement...")
        crops = existing_images
        heights = [float(img.shape[0]) for img in crops]
        owner_tracker.register_owner(crops, settings.FRAME_HEIGHT, heights)
        logger.info("Profil du propriétaire chargé depuis le disque.")

    # ── Boucle principale ─────────────────────────────────────────────────────
    current_command = _build_initial_command()
    frame_timestamps: list[float] = []
    gallery_visible = False

    # Suivi des changements de commande pour le log console
    _last_logged_command: NavigationCommand | None = None

    with camera:
        # Attente du premier frame
        logger.info("Attente du premier frame caméra...")
        for _ in range(50):
            if camera.get_frame() is not None:
                break
            time.sleep(0.05)

        logger.info("Boucle principale démarrée. Appuyez ESPACE pour enregistrer.")

        while True:
            frame = camera.get_frame()
            if frame is None:
                time.sleep(0.01)
                continue

            # Calcul du FPS glissant (fenêtre de 30 frames)
            now = time.time()
            frame_timestamps.append(now)
            if len(frame_timestamps) > 30:
                frame_timestamps.pop(0)
            fps = _compute_fps(frame_timestamps)

            # ── Phase d'enregistrement ────────────────────────────────────────
            if registration_manager.is_capturing():
                status = registration_manager.process_frame(frame)
                annotated = ui.draw_registration_progress(frame, status)

                # Enregistrement terminé → construction du profil Re-ID
                if registration_manager.is_complete() and owner_tracker is not None:
                    logger.info("Calcul du profil Re-ID du propriétaire...")
                    owner_tracker.register_owner(
                        crops=registration_manager.captured_crops,
                        frame_height=settings.FRAME_HEIGHT,
                        bbox_heights=registration_manager.captured_bbox_heights,
                    )
                    logger.info("Profil Re-ID construit avec succès.")

            # ── Phase de suivi ────────────────────────────────────────────────
            else:
                tracks = []
                owner_match = None

                if owner_tracker is not None and owner_tracker.is_registered:
                    # Détection et suivi des personnes
                    tracks = detector.detect_and_track(frame)

                    # Identification du propriétaire
                    owner_match = owner_tracker.identify_owner(tracks, frame)

                # Calcul de la commande de navigation (avec distance en cm)
                current_command = navigator.compute_command(owner_match)

                # ── Log console sur chaque changement d'état ──────────────────
                if current_command.command != _last_logged_command:
                    _last_logged_command = current_command.command
                    data = current_command.to_dict()
                    logger.info(
                        f"[ÉTAT ROBOT] identification={data['identification']}  "
                        f"status={data['status']}  "
                        f"distance={data['distance']} cm"
                    )

                # Publication Firebase (immédiate sur changement, heartbeat sinon)
                firebase_publisher.publish(current_command)

                # Dessin du HUD de suivi + squelette MediaPipe Pose
                annotated = ui.draw_tracking_hud(
                    frame,
                    tracks,
                    owner_match,
                    current_command,
                    fps,
                    pose_analyzer=pose_analyzer,
                )

                # Superposition de l'écran d'attente si non enregistré
                if owner_tracker is None or not owner_tracker.is_registered:
                    annotated = ui.draw_idle_screen(annotated, has_owner=False)
                else:
                    annotated = ui.draw_idle_screen(annotated, has_owner=True)

            # ── Affichage ─────────────────────────────────────────────────────
            ui.show(annotated)

            # ── Gestion des touches ───────────────────────────────────────────
            key = ui.wait_key(delay_ms=1)

            if key == 27:  # ESC — Quitter
                logger.info("Touche ESC — Fermeture de l'application.")
                break

            elif key == ord(" "):  # ESPACE — Démarrer l'enregistrement
                logger.info("Touche ESPACE — Démarrage de l'enregistrement.")
                if owner_tracker is not None:
                    owner_tracker.reset()
                registration_manager.start()
                gallery_visible = False
                ui.close_gallery()

            elif key == ord("r") or key == ord("R"):  # R — Réinitialiser
                logger.info("Touche R — Suppression du profil du propriétaire.")
                registration_manager.reset()
                if owner_tracker is not None:
                    owner_tracker.reset()
                current_command = _build_initial_command()
                _last_logged_command = None
                firebase_publisher.publish(current_command)
                gallery_visible = False
                ui.close_gallery()

            elif key == ord("g") or key == ord("G"):  # G — Galerie
                if not gallery_visible:
                    images = registration_manager.get_registered_images()
                    if images:
                        ui.show_owner_gallery(images)
                        gallery_visible = True
                        logger.info(f"Galerie affichée ({len(images)} images).")
                    else:
                        logger.warning("Aucune image enregistrée à afficher.")
                else:
                    ui.close_gallery()
                    gallery_visible = False

    # ── Nettoyage des ressources ──────────────────────────────────────────────
    logger.info("Arrêt des services...")
    firebase_publisher.stop()
    pose_analyzer.close()
    ui.destroy_all()
    logger.info("Application fermée proprement.")


if __name__ == "__main__":
    main()
