"""
Analyse de pose avec MediaPipe Pose.
Estime l'orientation corporelle et la direction de déplacement du propriétaire.
Fournit également le dessin du squelette MediaPipe sur le frame vidéo.
"""

import logging
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class BodyOrientation(Enum):
    """Orientation du corps par rapport à la caméra."""
    FACING = "Facing"          # Le propriétaire fait face à la caméra
    TURNING = "Turning"        # Le propriétaire est de profil
    AWAY = "Away"              # Le propriétaire tourne le dos


class MovementDirection(Enum):
    """Direction de déplacement estimée du propriétaire."""
    FORWARD = "Forward"        # Le propriétaire s'éloigne
    TOWARD = "Toward"          # Le propriétaire s'approche
    LEFT = "Left"              # Déplacement vers la gauche
    RIGHT = "Right"            # Déplacement vers la droite
    STOP = "Stop"              # Stationnaire


@dataclass
class PoseResult:
    """
    Résultat d'analyse de pose pour une personne.

    Attributes:
        orientation: Orientation du corps par rapport à la caméra.
        direction: Direction de déplacement estimée.
        confidence: Confiance de la détection de pose (0.0 à 1.0).
        hip_center: Coordonnées du centre des hanches (x, y) ou None.
        landmarks_raw: Landmarks bruts MediaPipe (pour le dessin du squelette).
        bbox_xyxy: Boîte englobante utilisée lors de l'analyse (pour repositionner les landmarks).
    """
    orientation: BodyOrientation = BodyOrientation.FACING
    direction: MovementDirection = MovementDirection.STOP
    confidence: float = 0.0
    hip_center: tuple[float, float] | None = None
    landmarks_raw: Any = None          # mediapipe NormalizedLandmarkList ou None
    bbox_xyxy: np.ndarray | None = None  # [x1, y1, x2, y2] du crop analysé


class PoseAnalyzer:
    """
    Analyseur de pose basé sur MediaPipe Pose.

    Extrait les landmarks du corps pour estimer l'orientation
    et la direction de déplacement du propriétaire.
    Fournit aussi draw_skeleton() pour superposer le squelette
    directement sur le frame principal.
    """

    # Indices des landmarks MediaPipe utilisés
    _IDX_LEFT_SHOULDER = 11
    _IDX_RIGHT_SHOULDER = 12
    _IDX_LEFT_HIP = 23
    _IDX_RIGHT_HIP = 24

    # Connexions du squelette MediaPipe Pose (paires d'indices)
    _POSE_CONNECTIONS = [
        # Torse
        (11, 12), (11, 23), (12, 24), (23, 24),
        # Bras gauche
        (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
        # Bras droit
        (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
        # Jambe gauche
        (23, 25), (25, 27), (27, 29), (27, 31),
        # Jambe droite
        (24, 26), (26, 28), (28, 30), (28, 32),
    ]

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        history_size: int = 5,
    ) -> None:
        """
        Initialise l'analyseur de pose MediaPipe.

        Args:
            min_detection_confidence: Seuil de confiance pour la détection initiale.
            min_tracking_confidence: Seuil de confiance pour le suivi continu.
            history_size: Nombre de frames conservés pour estimer la direction.
        """
        self._mp_pose = None
        self._mp_drawing = None
        self._mp_drawing_styles = None
        self._pose = None

        try:
            import mediapipe as mp
            self._mp_pose = mp.solutions.pose
            self._mp_drawing = mp.solutions.drawing_utils
            self._mp_drawing_styles = mp.solutions.drawing_styles
            self._pose = self._mp_pose.Pose(
                static_image_mode=False,
                model_complexity=0,
                smooth_landmarks=True,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            logger.info("PoseAnalyzer initialisé (MediaPipe Pose, complexity=0).")
        except (ImportError, AttributeError) as exc:
            logger.warning(f"MediaPipe non disponible ({exc}). Analyse de pose désactivée.")

        # Historique des positions des hanches pour calculer la vélocité
        self._hip_history: deque[tuple[float, float]] = deque(maxlen=history_size)

    def analyze(self, frame: np.ndarray, bbox_xyxy: np.ndarray) -> PoseResult:
        """
        Analyse la pose d'une personne dans un frame.

        Recadre la région de la personne avant l'analyse MediaPipe
        pour améliorer les performances sur Raspberry Pi.

        Args:
            frame: Frame complet BGR.
            bbox_xyxy: Boîte englobante [x1, y1, x2, y2] de la personne.

        Returns:
            PoseResult contenant l'orientation, la direction, et les landmarks bruts.
        """
        if self._pose is None:
            return PoseResult()

        # Extraction du crop de la personne
        x1 = max(0, int(bbox_xyxy[0]))
        y1 = max(0, int(bbox_xyxy[1]))
        x2 = min(frame.shape[1], int(bbox_xyxy[2]))
        y2 = min(frame.shape[0], int(bbox_xyxy[3]))

        if x2 - x1 < 32 or y2 - y1 < 64:
            return PoseResult(bbox_xyxy=bbox_xyxy)

        crop = frame[y1:y2, x1:x2]

        # Conversion BGR → RGB requise par MediaPipe
        rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        results = self._pose.process(rgb_crop)

        if not results.pose_landmarks:
            return PoseResult(bbox_xyxy=bbox_xyxy)

        landmarks = results.pose_landmarks.landmark
        crop_h, crop_w = crop.shape[:2]

        # Extraction des landmarks clés (coordonnées normalisées → pixels)
        def get_lm(idx):
            lm = landmarks[idx]
            return lm.x * crop_w, lm.y * crop_h, lm.z

        left_sh = get_lm(self._IDX_LEFT_SHOULDER)
        right_sh = get_lm(self._IDX_RIGHT_SHOULDER)
        left_hip = get_lm(self._IDX_LEFT_HIP)
        right_hip = get_lm(self._IDX_RIGHT_HIP)

        # Calcul de l'orientation via la profondeur Z des épaules
        shoulder_z_diff = left_sh[2] - right_sh[2]
        orientation = self._estimate_orientation(shoulder_z_diff)

        # Centre des hanches en coordonnées absolues du frame
        hip_cx = (left_hip[0] + right_hip[0]) / 2 + x1
        hip_cy = (left_hip[1] + right_hip[1]) / 2 + y1
        self._hip_history.append((hip_cx, hip_cy))

        # Estimation de la direction à partir de l'historique des hanches
        direction = self._estimate_direction()

        # Confiance basée sur la visibilité des landmarks principaux
        visibility = min(
            landmarks[self._IDX_LEFT_SHOULDER].visibility,
            landmarks[self._IDX_RIGHT_SHOULDER].visibility,
            landmarks[self._IDX_LEFT_HIP].visibility,
            landmarks[self._IDX_RIGHT_HIP].visibility,
        )

        return PoseResult(
            orientation=orientation,
            direction=direction,
            confidence=float(visibility),
            hip_center=(hip_cx, hip_cy),
            landmarks_raw=results.pose_landmarks,
            bbox_xyxy=np.array([x1, y1, x2, y2], dtype=np.float32),
        )

    def draw_skeleton(
        self,
        frame: np.ndarray,
        pose_result: PoseResult,
        color_connections: tuple = (0, 220, 50),
        color_landmarks: tuple = (255, 255, 255),
        landmark_radius: int = 3,
        line_thickness: int = 2,
    ) -> None:
        """
        Superpose le squelette MediaPipe Pose sur le frame principal.

        Repositionne les landmarks normalisés (relatifs au crop) dans
        les coordonnées absolues du frame complet, puis dessine les
        connexions et les points clés.

        Args:
            frame: Frame BGR complet (modifié en place).
            pose_result: Résultat d'analyse contenant les landmarks bruts.
            color_connections: Couleur BGR des lignes du squelette.
            color_landmarks: Couleur BGR des points du squelette.
            landmark_radius: Rayon des cercles des landmarks.
            line_thickness: Épaisseur des lignes du squelette.
        """
        if pose_result.landmarks_raw is None or pose_result.bbox_xyxy is None:
            return

        x1, y1, x2, y2 = [int(v) for v in pose_result.bbox_xyxy]
        crop_w = x2 - x1
        crop_h = y2 - y1

        if crop_w <= 0 or crop_h <= 0:
            return

        landmarks = pose_result.landmarks_raw.landmark
        num_lm = len(landmarks)

        # Pré-calcul des coordonnées absolues pour chaque landmark
        pts: list[tuple[int, int] | None] = []
        for lm in landmarks:
            if lm.visibility < 0.3:
                pts.append(None)
            else:
                ax = int(lm.x * crop_w + x1)
                ay = int(lm.y * crop_h + y1)
                # Clamp dans les limites du frame
                ax = max(0, min(frame.shape[1] - 1, ax))
                ay = max(0, min(frame.shape[0] - 1, ay))
                pts.append((ax, ay))

        # Dessin des connexions du squelette
        for start_idx, end_idx in self._POSE_CONNECTIONS:
            if start_idx >= num_lm or end_idx >= num_lm:
                continue
            pt_start = pts[start_idx]
            pt_end = pts[end_idx]
            if pt_start is not None and pt_end is not None:
                cv2.line(frame, pt_start, pt_end, color_connections, line_thickness, cv2.LINE_AA)

        # Dessin des points du squelette
        for pt in pts:
            if pt is not None:
                cv2.circle(frame, pt, landmark_radius, color_landmarks, -1, cv2.LINE_AA)
                cv2.circle(frame, pt, landmark_radius + 1, color_connections, 1, cv2.LINE_AA)

    def _estimate_orientation(self, shoulder_z_diff: float) -> BodyOrientation:
        """
        Estime l'orientation du corps depuis la différence de profondeur des épaules.

        Args:
            shoulder_z_diff: Différence de coordonnée Z entre l'épaule gauche et droite.

        Returns:
            Orientation estimée du corps.
        """
        # Seuil empirique pour distinguer face/profil/dos
        if abs(shoulder_z_diff) < 0.1:
            return BodyOrientation.FACING
        elif abs(shoulder_z_diff) < 0.25:
            return BodyOrientation.TURNING
        else:
            return BodyOrientation.AWAY

    def _estimate_direction(self) -> MovementDirection:
        """
        Estime la direction de déplacement depuis l'historique des hanches.

        Returns:
            Direction de déplacement estimée.
        """
        if len(self._hip_history) < 3:
            return MovementDirection.STOP

        # Vecteur de déplacement entre le premier et le dernier point de l'historique
        oldest = self._hip_history[0]
        newest = self._hip_history[-1]
        dx = newest[0] - oldest[0]
        dy = newest[1] - oldest[1]

        # Seuil de mouvement minimum pour éviter le bruit
        move_threshold = 5.0
        if abs(dx) < move_threshold and abs(dy) < move_threshold:
            return MovementDirection.STOP

        # Le déplacement dominant détermine la direction
        if abs(dx) > abs(dy):
            return MovementDirection.RIGHT if dx > 0 else MovementDirection.LEFT
        else:
            # Vers le bas dans l'image = s'approche, vers le haut = s'éloigne
            return MovementDirection.TOWARD if dy > 0 else MovementDirection.FORWARD

    def reset_history(self) -> None:
        """Efface l'historique de position des hanches."""
        self._hip_history.clear()

    def close(self) -> None:
        """Libère les ressources MediaPipe."""
        if self._pose is not None:
            self._pose.close()
