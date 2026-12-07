"""
Détection de personnes avec YOLOv8n et suivi ByteTrack.
Retourne des résultats de suivi structurés pour chaque frame.
"""

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TrackResult:
    """
    Résultat de détection et suivi pour une seule personne.

    Attributes:
        track_id: Identifiant de suivi stable attribué par ByteTrack.
        bbox_xyxy: Boîte englobante [x1, y1, x2, y2] en pixels.
        confidence: Score de confiance de la détection (0.0 à 1.0).
    """
    track_id: int
    bbox_xyxy: np.ndarray
    confidence: float

    @property
    def center_x(self) -> float:
        """Coordonnée X du centre de la boîte englobante."""
        return float((self.bbox_xyxy[0] + self.bbox_xyxy[2]) / 2)

    @property
    def center_y(self) -> float:
        """Coordonnée Y du centre de la boîte englobante."""
        return float((self.bbox_xyxy[1] + self.bbox_xyxy[3]) / 2)

    @property
    def width(self) -> float:
        """Largeur de la boîte englobante en pixels."""
        return float(self.bbox_xyxy[2] - self.bbox_xyxy[0])

    @property
    def height(self) -> float:
        """Hauteur de la boîte englobante en pixels."""
        return float(self.bbox_xyxy[3] - self.bbox_xyxy[1])

    def get_crop(self, frame: np.ndarray) -> np.ndarray:
        """
        Extrait le crop de la personne depuis le frame.

        Args:
            frame: Frame complet BGR.

        Returns:
            Sous-image recadrée de la personne.
        """
        x1 = max(0, int(self.bbox_xyxy[0]))
        y1 = max(0, int(self.bbox_xyxy[1]))
        x2 = min(frame.shape[1], int(self.bbox_xyxy[2]))
        y2 = min(frame.shape[0], int(self.bbox_xyxy[3]))
        return frame[y1:y2, x1:x2]


class PersonDetector:
    """
    Détecteur de personnes basé sur YOLOv8n avec suivi ByteTrack intégré.

    Seule la classe 'personne' (ID 0 dans COCO) est traitée.
    ByteTrack assigne des identifiants stables entre les frames.
    """

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        confidence_threshold: float = 0.4,
        iou_threshold: float = 0.5,
    ) -> None:
        """
        Initialise le détecteur YOLOv8n.

        Args:
            model_name: Nom ou chemin du modèle YOLO (téléchargé automatiquement).
            confidence_threshold: Seuil de confiance minimum pour les détections.
            iou_threshold: Seuil IoU pour la suppression des doublons.
        """
        from ultralytics import YOLO

        self._confidence_threshold = confidence_threshold
        self._iou_threshold = iou_threshold

        # Chargement du modèle YOLOv8n
        self._model = YOLO(model_name)
        logger.info(f"PersonDetector initialisé avec le modèle '{model_name}'.")

    def detect_and_track(self, frame: np.ndarray) -> list[TrackResult]:
        """
        Détecte et suit les personnes dans un frame.

        Utilise YOLOv8n pour la détection et ByteTrack pour le suivi stable.

        Args:
            frame: Frame BGR capturé par la caméra.

        Returns:
            Liste de TrackResult pour chaque personne détectée et suivie.
        """
        if frame is None or frame.size == 0:
            return []

        # Lancement du tracking (persist=True conserve les IDs entre les frames)
        results = self._model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],                          # Seulement la classe 'personne'
            conf=self._confidence_threshold,
            iou=self._iou_threshold,
            verbose=False,
            stream=False,
        )

        if not results or results[0].boxes is None:
            return []

        boxes = results[0].boxes

        # Vérification de la présence d'identifiants de suivi
        if boxes.id is None:
            return []

        track_ids = boxes.id.int().cpu().numpy()
        bboxes = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()

        tracks: list[TrackResult] = []
        for track_id, bbox, conf in zip(track_ids, bboxes, confidences):
            track = TrackResult(
                track_id=int(track_id),
                bbox_xyxy=bbox,
                confidence=float(conf),
            )
            tracks.append(track)

        return tracks
