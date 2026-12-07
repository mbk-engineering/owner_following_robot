"""
Gestionnaire d'enregistrement du propriétaire.
Capture automatiquement ~80 images de haute qualité sous plusieurs angles.
Rejette automatiquement les images floues via la variance du Laplacien.
"""

import logging
import os
import shutil
import time
from dataclasses import dataclass
from enum import Enum, auto

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class RegistrationState(Enum):
    """États de la machine d'état d'enregistrement."""
    IDLE = auto()       # En attente du démarrage
    CAPTURING = auto()  # Capture en cours
    COMPLETE = auto()   # Enregistrement terminé


@dataclass
class RegistrationStatus:
    """
    État courant du processus d'enregistrement.

    Attributes:
        state: État actuel de la machine d'états.
        captured_count: Nombre d'images capturées avec succès.
        target_count: Nombre total d'images cibles.
        current_viewpoint: Label du point de vue courant.
        viewpoint_index: Indice du point de vue courant (0-7).
        progress_percent: Pourcentage de progression (0-100).
    """
    state: RegistrationState = RegistrationState.IDLE
    captured_count: int = 0
    target_count: int = 80
    current_viewpoint: str = "Front"
    viewpoint_index: int = 0
    progress_percent: float = 0.0


class RegistrationManager:
    """
    Gestionnaire de la phase d'enregistrement du propriétaire.

    Automatise la capture de ~80 images depuis 8 points de vue différents.
    Filtre les images floues via la variance du Laplacien.
    """

    _VIEWPOINTS = [
        "Front", "Front-Right", "Right", "Back-Right",
        "Back", "Back-Left", "Left", "Front-Left"
    ]

    def __init__(
        self,
        output_dir: str,
        detector,
        target_count: int = 80,
        blur_threshold: float = 80.0,
        min_crop_size: int = 64,
        capture_interval_ms: float = 300.0,
    ) -> None:
        """
        Initialise le gestionnaire d'enregistrement.

        Args:
            output_dir: Répertoire de stockage des images capturées.
            detector: Instance de PersonDetector pour valider les détections.
            target_count: Nombre total d'images à capturer.
            blur_threshold: Seuil de variance Laplacien pour rejeter les images floues.
            min_crop_size: Taille minimale valide d'un crop en pixels.
            capture_interval_ms: Intervalle minimum entre deux captures (ms).
        """
        self._output_dir = output_dir
        self._detector = detector
        self._target_count = target_count
        self._blur_threshold = blur_threshold
        self._min_crop_size = min_crop_size
        self._capture_interval_s = capture_interval_ms / 1000.0

        self._status = RegistrationStatus(target_count=target_count)
        self._last_capture_time: float = 0.0

        # Images et hauteurs de boîtes capturées (pour l'enregistrement Re-ID)
        self._captured_crops: list[np.ndarray] = []
        self._captured_bbox_heights: list[float] = []

        # Création du répertoire de sortie
        os.makedirs(output_dir, exist_ok=True)

    @property
    def status(self) -> RegistrationStatus:
        """Retourne l'état courant de l'enregistrement."""
        return self._status

    @property
    def captured_crops(self) -> list[np.ndarray]:
        """Retourne la liste des crops valides capturés."""
        return self._captured_crops

    @property
    def captured_bbox_heights(self) -> list[float]:
        """Retourne les hauteurs des boîtes englobantes correspondantes."""
        return self._captured_bbox_heights

    def start(self) -> None:
        """Démarre le processus d'enregistrement."""
        self._status = RegistrationStatus(
            state=RegistrationState.CAPTURING,
            target_count=self._target_count,
        )
        self._captured_crops.clear()
        self._captured_bbox_heights.clear()
        self._last_capture_time = 0.0
        logger.info("Enregistrement du propriétaire démarré.")

    def process_frame(self, frame: np.ndarray) -> RegistrationStatus:
        """
        Traite un frame pendant l'enregistrement.

        Détecte une personne, vérifie la qualité et capture si valide.

        Args:
            frame: Frame BGR courant de la caméra.

        Returns:
            RegistrationStatus mis à jour.
        """
        if self._status.state != RegistrationState.CAPTURING:
            return self._status

        # Vérification de l'intervalle minimum entre captures
        now = time.time()
        if now - self._last_capture_time < self._capture_interval_s:
            return self._status

        # Détection des personnes dans le frame
        tracks = self._detector.detect_and_track(frame)
        if not tracks:
            return self._status

        # Sélection de la personne la plus grande (la plus proche de la caméra)
        best_track = max(tracks, key=lambda t: t.height)
        crop = best_track.get_crop(frame)

        # Vérification de la taille minimale du crop
        if crop.shape[0] < self._min_crop_size or crop.shape[1] < self._min_crop_size:
            return self._status

        # Rejet des images floues via la variance du Laplacien
        if not self._is_sharp(crop):
            logger.debug("Image rejetée : trop floue.")
            return self._status

        # Sauvegarde de l'image et du crop
        self._save_capture(frame, crop, self._status.captured_count)
        self._captured_crops.append(crop.copy())
        self._captured_bbox_heights.append(best_track.height)
        self._last_capture_time = now

        # Mise à jour du statut
        self._status.captured_count += 1
        self._status.progress_percent = (
            self._status.captured_count / self._target_count * 100
        )
        # Mise à jour du point de vue courant (rotation progressive)
        viewpoint_idx = min(
            int(self._status.captured_count / (self._target_count / len(self._VIEWPOINTS))),
            len(self._VIEWPOINTS) - 1,
        )
        self._status.viewpoint_index = viewpoint_idx
        self._status.current_viewpoint = self._VIEWPOINTS[viewpoint_idx]

        # Vérification de la complétion
        if self._status.captured_count >= self._target_count:
            self._status.state = RegistrationState.COMPLETE
            logger.info(
                f"Enregistrement terminé : {self._status.captured_count} images capturées."
            )

        return self._status

    def _is_sharp(self, image: np.ndarray) -> bool:
        """
        Vérifie si une image est suffisamment nette via la variance du Laplacien.

        Args:
            image: Image BGR à évaluer.

        Returns:
            True si l'image est nette, False si floue.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        return laplacian_var > self._blur_threshold

    def _save_capture(
        self, full_frame: np.ndarray, crop: np.ndarray, index: int
    ) -> None:
        """
        Sauvegarde l'image complète et le crop recadré sur le disque.

        Args:
            full_frame: Frame complet BGR.
            crop: Crop recadré de la personne.
            index: Indice de l'image pour le nommage du fichier.
        """
        viewpoint = self._status.current_viewpoint.replace("-", "_").lower()
        filename = f"{viewpoint}_{index:04d}.jpg"
        filepath = os.path.join(self._output_dir, filename)
        cv2.imwrite(filepath, crop, [cv2.IMWRITE_JPEG_QUALITY, 92])

    def get_registered_images(self) -> list[np.ndarray]:
        """
        Charge et retourne toutes les images enregistrées depuis le disque.

        Returns:
            Liste des images chargées (BGR).
        """
        images = []
        if not os.path.isdir(self._output_dir):
            return images

        for filename in sorted(os.listdir(self._output_dir)):
            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                filepath = os.path.join(self._output_dir, filename)
                img = cv2.imread(filepath)
                if img is not None:
                    images.append(img)
        return images

    def reset(self) -> None:
        """
        Réinitialise complètement le profil du propriétaire.
        Supprime toutes les images enregistrées.
        """
        if os.path.isdir(self._output_dir):
            shutil.rmtree(self._output_dir)
            os.makedirs(self._output_dir, exist_ok=True)

        self._status = RegistrationStatus(target_count=self._target_count)
        self._captured_crops.clear()
        self._captured_bbox_heights.clear()
        logger.info("Profil du propriétaire supprimé et répertoire vidé.")

    def is_complete(self) -> bool:
        """Retourne True si l'enregistrement est terminé avec succès."""
        return self._status.state == RegistrationState.COMPLETE

    def is_capturing(self) -> bool:
        """Retourne True si l'enregistrement est en cours."""
        return self._status.state == RegistrationState.CAPTURING
