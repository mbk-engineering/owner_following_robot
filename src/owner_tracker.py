"""
Traqueur du propriétaire — couche de fusion multi-critères.
Combine Re-ID, couleur vestimentaire et hauteur corporelle pour identifier
le propriétaire parmi tous les individus suivis.
"""

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from src.detector import TrackResult
from src.pose_analyzer import PoseAnalyzer, PoseResult
from src.reid_engine import ReIdEngine

logger = logging.getLogger(__name__)


@dataclass
class OwnerMatch:
    """
    Résultat de correspondance avec le propriétaire.

    Attributes:
        track: Résultat de suivi de la personne correspondante.
        similarity: Score de similarité Re-ID (0.0 à 1.0).
        pose: Analyse de pose de la personne.
        is_confirmed: True si la similarité dépasse le seuil de confiance.
    """
    track: TrackResult
    similarity: float
    pose: PoseResult
    is_confirmed: bool


class OwnerTracker:
    """
    Module central d'identification et de suivi du propriétaire.

    Fusionne les scores de ré-identification (Re-ID), la correspondance
    de couleur vestimentaire et l'estimation de la hauteur corporelle
    pour sélectionner le propriétaire parmi tous les individus détectés.

    Gère également la récupération après occlusion temporaire.
    """

    # Poids de fusion des critères de correspondance
    _WEIGHT_REID = 0.70       # Poids dominant : embedding d'apparence
    _WEIGHT_COLOR = 0.20      # Poids secondaire : couleur des vêtements
    _WEIGHT_HEIGHT = 0.10     # Poids tertiaire : ratio de hauteur corporelle

    def __init__(
        self,
        reid_engine: ReIdEngine,
        pose_analyzer: PoseAnalyzer,
        similarity_threshold: float = 0.5,
        occlusion_timeout_frames: int = 30,
    ) -> None:
        """
        Initialise le traqueur du propriétaire.

        Args:
            reid_engine: Moteur de ré-identification ONNX.
            pose_analyzer: Analyseur de pose MediaPipe.
            similarity_threshold: Seuil minimum pour confirmer l'identité.
            occlusion_timeout_frames: Frames d'attente après perte du propriétaire.
        """
        self._reid = reid_engine
        self._pose = pose_analyzer
        self._threshold = similarity_threshold
        self._occlusion_timeout = occlusion_timeout_frames

        # Embedding de référence du propriétaire
        self._owner_embedding: np.ndarray | None = None

        # Histogramme de couleur de référence du propriétaire
        self._owner_color_hist: np.ndarray | None = None

        # Hauteur corporelle de référence (fraction de la hauteur du frame)
        self._owner_height_ratio: float | None = None

        # Suivi de l'occlusion temporaire
        self._last_track_id: int | None = None
        self._frames_since_seen: int = 0

        logger.info("OwnerTracker initialisé.")

    @property
    def is_registered(self) -> bool:
        """Retourne True si un profil de propriétaire a été enregistré."""
        return self._owner_embedding is not None

    def register_owner(
        self,
        crops: list[np.ndarray],
        frame_height: int,
        bbox_heights: list[float],
    ) -> bool:
        """
        Enregistre le profil du propriétaire depuis une liste de crops.

        Calcule l'embedding moyen, l'histogramme de couleur moyen
        et la hauteur corporelle de référence.

        Args:
            crops: Liste d'images recadrées du propriétaire.
            frame_height: Hauteur totale du frame en pixels.
            bbox_heights: Hauteurs des boîtes englobantes correspondantes.

        Returns:
            True si l'enregistrement a réussi.
        """
        if not crops:
            logger.error("Aucun crop fourni pour l'enregistrement.")
            return False

        # Calcul des embeddings Re-ID pour chaque crop
        embeddings = []
        color_hists = []
        heights = []

        for crop, bbox_h in zip(crops, bbox_heights):
            emb = self._reid.extract_embedding(crop)
            if emb is not None:
                embeddings.append(emb)
                color_hists.append(self._compute_color_histogram(crop))
                heights.append(bbox_h / frame_height)

        if not embeddings:
            logger.error("Aucun embedding valide extrait lors de l'enregistrement.")
            return False

        # Embedding de référence = moyenne normalisée L2
        self._owner_embedding = ReIdEngine.average_embeddings(embeddings)

        # Histogramme de couleur moyen
        if color_hists:
            self._owner_color_hist = np.mean(np.stack(color_hists), axis=0).astype(np.float32)

        # Hauteur corporelle de référence
        if heights:
            self._owner_height_ratio = float(np.median(heights))

        self._last_track_id = None
        self._frames_since_seen = 0

        logger.info(
            f"Propriétaire enregistré depuis {len(embeddings)} embeddings valides. "
            f"Hauteur référence : {self._owner_height_ratio:.3f}"
        )
        return True

    def identify_owner(
        self,
        tracks: list[TrackResult],
        frame: np.ndarray,
    ) -> OwnerMatch | None:
        """
        Identifie le propriétaire parmi tous les individus suivis.

        Args:
            tracks: Liste des résultats de suivi ByteTrack.
            frame: Frame complet BGR du frame courant.

        Returns:
            OwnerMatch pour la meilleure correspondance, ou None si aucune.
        """
        if not self.is_registered or not tracks:
            return None

        best_match: OwnerMatch | None = None
        best_score = -1.0

        for track in tracks:
            crop = track.get_crop(frame)
            if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
                continue

            # Score Re-ID (critère principal)
            embedding = self._reid.extract_embedding(crop)
            if embedding is None:
                continue
            reid_score = ReIdEngine.compute_similarity(self._owner_embedding, embedding)

            # Score de couleur vestimentaire (critère complémentaire)
            color_score = self._compute_color_score(crop)

            # Score de hauteur corporelle (critère complémentaire)
            height_score = self._compute_height_score(
                track.height, frame.shape[0]
            )

            # Score fusionné pondéré
            fused_score = (
                self._WEIGHT_REID * reid_score
                + self._WEIGHT_COLOR * color_score
                + self._WEIGHT_HEIGHT * height_score
            )

            # Analyse de pose pour le meilleur candidat
            pose = self._pose.analyze(frame, track.bbox_xyxy)

            if fused_score > best_score:
                best_score = fused_score
                is_confirmed = reid_score >= self._threshold
                best_match = OwnerMatch(
                    track=track,
                    similarity=reid_score,
                    pose=pose,
                    is_confirmed=is_confirmed,
                )

        # Gestion de l'occlusion temporaire
        if best_match is not None and best_match.is_confirmed:
            self._last_track_id = best_match.track.track_id
            self._frames_since_seen = 0
        else:
            self._frames_since_seen += 1
            if self._frames_since_seen > self._occlusion_timeout:
                self._last_track_id = None

        return best_match if (best_match is not None and best_match.is_confirmed) else None

    def _compute_color_histogram(self, crop: np.ndarray) -> np.ndarray:
        """
        Calcule un histogramme de couleur HSV normalisé du crop.

        Args:
            crop: Image BGR recadrée de la personne.

        Returns:
            Histogramme 1D normalisé (16 bins H + 8 bins S).
        """
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # Exclure la région de la tête (top 25%) pour se concentrer sur les vêtements
        body_region = hsv[hsv.shape[0] // 4:, :]
        hist_h = cv2.calcHist([body_region], [0], None, [16], [0, 180])
        hist_s = cv2.calcHist([body_region], [1], None, [8], [0, 256])
        hist = np.concatenate([hist_h.flatten(), hist_s.flatten()])
        norm = np.linalg.norm(hist)
        return hist / norm if norm > 0 else hist

    def _compute_color_score(self, crop: np.ndarray) -> float:
        """
        Compare l'histogramme de couleur du crop avec la référence du propriétaire.

        Args:
            crop: Image BGR recadrée d'un candidat.

        Returns:
            Score de similarité de couleur (0.0 à 1.0).
        """
        if self._owner_color_hist is None:
            return 0.5  # Score neutre si pas de référence

        candidate_hist = self._compute_color_histogram(crop)
        # Utiliser la corrélation comme mesure de similarité (1.0 = identique)
        score = cv2.compareHist(
            self._owner_color_hist.reshape(-1, 1).astype(np.float32),
            candidate_hist.reshape(-1, 1).astype(np.float32),
            cv2.HISTCMP_CORREL
        )
        return max(0.0, float(score))

    def _compute_height_score(self, track_height: float, frame_height: int) -> float:
        """
        Évalue la cohérence de la hauteur corporelle avec la référence.

        Args:
            track_height: Hauteur de la boîte englobante en pixels.
            frame_height: Hauteur totale du frame en pixels.

        Returns:
            Score de similarité de hauteur (0.0 à 1.0).
        """
        if self._owner_height_ratio is None or frame_height == 0:
            return 0.5  # Score neutre si pas de référence

        current_ratio = track_height / frame_height
        # Différence relative normalisée
        diff = abs(current_ratio - self._owner_height_ratio) / max(self._owner_height_ratio, 0.01)
        return max(0.0, 1.0 - diff * 2.0)

    def reset(self) -> None:
        """Efface complètement le profil du propriétaire."""
        self._owner_embedding = None
        self._owner_color_hist = None
        self._owner_height_ratio = None
        self._last_track_id = None
        self._frames_since_seen = 0
        self._pose.reset_history()
        logger.info("Profil du propriétaire réinitialisé.")
