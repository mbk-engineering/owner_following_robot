"""
Générateur de commandes de navigation pour le robot suiveur.
Calcule la commande de mouvement basée sur la position et la pose du propriétaire.

Modèle de distance sténopé :
    distance_cm = (REAL_PERSON_HEIGHT_CM * CAMERA_FOCAL_LENGTH_PX) / bbox_height_px
"""

import logging
import time
from dataclasses import dataclass
from enum import Enum

from src.owner_tracker import OwnerMatch

logger = logging.getLogger(__name__)

# Constantes de distance (valeurs par défaut, surchargées par les paramètres du constructeur)
_DEFAULT_FOCAL_LENGTH_PX: float = 600.0
_DEFAULT_PERSON_HEIGHT_CM: float = 170.0
_DEFAULT_STOP_DISTANCE_CM: float = 50.0


class NavigationCommand(Enum):
    """Commandes de navigation du robot."""
    FORWARD = "Forward"    # Avancer vers le propriétaire
    STOP = "Stop"          # S'arrêter
    LEFT = "Left"          # Tourner à gauche
    RIGHT = "Right"        # Tourner à droite
    SEARCH = "Search"      # Rechercher le propriétaire perdu


@dataclass
class CommandPacket:
    """
    Paquet de commande complet à publier sur Firebase.

    Attributes:
        command: Commande de navigation calculée.
        confidence: Score de confiance de l'identification du propriétaire.
        owner_detected: Indique si le propriétaire est actuellement détecté.
        timestamp_ms: Horodatage Unix en millisecondes.
        distance_cm: Distance estimée au propriétaire en centimètres.
    """
    command: NavigationCommand
    confidence: float
    owner_detected: bool
    timestamp_ms: int
    distance_cm: float = 0.0

    def to_dict(self) -> dict:
        """
        Convertit le paquet en dictionnaire pour Firebase.

        Schéma attendu par l'ESP32 :
            {
                "identification": "Registered" | "Searching",
                "distance": <float cm>,
                "status": "Forward" | "Left" | "Right" | "Stop"
            }
        """
        identification = "Registered" if self.owner_detected else "Searching"
        return {
            "identification": identification,
            "distance": round(self.distance_cm, 1),
            "status": self.command.value,
        }


class Navigator:
    """
    Générateur de commandes de navigation.

    Détermine la commande de mouvement optimale en fonction de :
    - La distance estimée au propriétaire (en cm via le modèle sténopé)
      → si distance ≤ stop_distance_cm : STOP
    - La position horizontale du propriétaire dans le frame
      → si hors de la zone centrale : LEFT ou RIGHT
    - Sinon : FORWARD (propriétaire centré et assez loin)
    """

    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        center_tolerance: float = 0.20,
        proximity_threshold: float = 0.60,
        stop_distance_cm: float = _DEFAULT_STOP_DISTANCE_CM,
        focal_length_px: float = _DEFAULT_FOCAL_LENGTH_PX,
        person_height_cm: float = _DEFAULT_PERSON_HEIGHT_CM,
    ) -> None:
        """
        Initialise le navigateur.

        Args:
            frame_width: Largeur du frame en pixels.
            frame_height: Hauteur du frame en pixels.
            center_tolerance: Zone centrale (fraction de la largeur) sans correction latérale.
            proximity_threshold: (non utilisé directement — conservé pour compatibilité).
            stop_distance_cm: Distance (cm) en dessous de laquelle le robot s'arrête.
            focal_length_px: Longueur focale de la caméra (pixels) pour l'estimation de distance.
            person_height_cm: Hauteur réelle de référence d'une personne (cm).
        """
        self._frame_width = frame_width
        self._frame_height = frame_height
        self._center_tolerance = center_tolerance
        self._stop_distance_cm = stop_distance_cm
        self._focal_length_px = focal_length_px
        self._person_height_cm = person_height_cm

        # Limite de la zone morte centrale en pixels
        self._center_x = frame_width / 2
        self._dead_zone_px = frame_width * center_tolerance / 2

        logger.info(
            f"Navigator initialisé — frame: {frame_width}x{frame_height}, "
            f"zone morte: ±{self._dead_zone_px:.0f}px, "
            f"arrêt à ≤ {stop_distance_cm:.0f} cm"
        )

    # ------------------------------------------------------------------
    # Estimation de distance
    # ------------------------------------------------------------------

    def estimate_distance_cm(self, bbox_height_px: float) -> float:
        """
        Estime la distance au propriétaire via le modèle sténopé.

        Formula : distance = (hauteur_réelle_cm × focale_px) / hauteur_bbox_px

        Args:
            bbox_height_px: Hauteur de la boîte englobante en pixels.

        Returns:
            Distance estimée en centimètres (∞ si bbox_height_px == 0).
        """
        if bbox_height_px < 1.0:
            return 9999.0
        return (self._person_height_cm * self._focal_length_px) / bbox_height_px

    # ------------------------------------------------------------------
    # Calcul de la commande
    # ------------------------------------------------------------------

    def compute_command(self, owner_match: OwnerMatch | None) -> CommandPacket:
        """
        Calcule la commande de navigation à partir de la correspondance propriétaire.

        Logique de priorité :
        1. Propriétaire absent → STOP (identification = Searching)
        2. Distance ≤ stop_distance_cm → STOP (trop proche)
        3. Propriétaire décalé latéralement → LEFT ou RIGHT
        4. Propriétaire centré et assez loin → FORWARD

        Args:
            owner_match: Résultat d'identification du propriétaire (None si perdu).

        Returns:
            CommandPacket contenant la commande, la distance et les métadonnées.
        """
        timestamp = int(time.time() * 1000)

        # ── Cas 1 : propriétaire non détecté ─────────────────────────────
        if owner_match is None:
            return CommandPacket(
                command=NavigationCommand.STOP,
                confidence=0.0,
                owner_detected=False,
                timestamp_ms=timestamp,
                distance_cm=0.0,
            )

        track = owner_match.track

        # ── Estimation de la distance en cm ──────────────────────────────
        distance_cm = self.estimate_distance_cm(track.height)

        # ── Cas 2 : propriétaire trop proche → STOP ──────────────────────
        if distance_cm <= self._stop_distance_cm:
            cmd = NavigationCommand.STOP
            logger.debug(
                f"[NAV] STOP — distance {distance_cm:.1f} cm ≤ seuil {self._stop_distance_cm:.0f} cm"
            )
            return CommandPacket(
                command=cmd,
                confidence=owner_match.similarity,
                owner_detected=True,
                timestamp_ms=timestamp,
                distance_cm=distance_cm,
            )

        # ── Cas 3 : ajustement latéral si hors zone centrale ─────────────
        horizontal_offset = track.center_x - self._center_x

        if horizontal_offset < -self._dead_zone_px:
            cmd = NavigationCommand.LEFT
            logger.debug(
                f"[NAV] LEFT — décalage horizontal {horizontal_offset:.0f}px"
            )
        elif horizontal_offset > self._dead_zone_px:
            cmd = NavigationCommand.RIGHT
            logger.debug(
                f"[NAV] RIGHT — décalage horizontal {horizontal_offset:.0f}px"
            )
        else:
            # ── Cas 4 : propriétaire centré et assez loin → FORWARD ──────
            cmd = NavigationCommand.FORWARD
            logger.debug(
                f"[NAV] FORWARD — distance {distance_cm:.1f} cm, "
                f"offset {horizontal_offset:.0f}px"
            )

        return CommandPacket(
            command=cmd,
            confidence=owner_match.similarity,
            owner_detected=True,
            timestamp_ms=timestamp,
            distance_cm=distance_cm,
        )
