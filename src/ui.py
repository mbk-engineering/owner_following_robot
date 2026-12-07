"""
Interface utilisateur OpenCV pour le robot suiveur de propriétaire.
Affiche le HUD de suivi, la progression de l'enregistrement, la galerie d'images
et le squelette MediaPipe Pose superposé sur le propriétaire.
"""

import logging
import math

import cv2
import numpy as np

from src.detector import TrackResult
from src.navigator import CommandPacket, NavigationCommand
from src.owner_tracker import OwnerMatch
from src.pose_analyzer import PoseAnalyzer
from src.registration import RegistrationStatus, RegistrationState

logger = logging.getLogger(__name__)

# --- Palette de couleurs BGR ---
_COLOR_OWNER = (50, 220, 50)          # Vert : propriétaire identifié
_COLOR_PERSON = (30, 165, 255)        # Orange : autre personne détectée
_COLOR_LOST = (50, 50, 230)           # Rouge : suivi perdu
_COLOR_HUD_BG = (20, 20, 20)          # Fond sombre du HUD
_COLOR_WHITE = (255, 255, 255)        # Texte principal
_COLOR_YELLOW = (50, 220, 220)        # Texte d'alerte
_COLOR_CYAN = (220, 220, 50)          # Texte de distance
_COLOR_PROGRESS_BG = (60, 60, 60)     # Fond de la barre de progression
_COLOR_PROGRESS_FG = (50, 210, 100)   # Remplissage de la barre de progression

# Couleur du squelette MediaPipe superposé sur le propriétaire
_SKELETON_CONN_COLOR = (0, 230, 60)   # Vert vif — connexions du squelette
_SKELETON_LM_COLOR = (255, 255, 255)  # Blanc — points du squelette

# --- Paramètres de police ---
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SMALL = 0.45
_FONT_MEDIUM = 0.60
_FONT_LARGE = 0.80
_THICKNESS_THIN = 1
_THICKNESS_BOLD = 2

# --- Commandes → symboles ---
_COMMAND_SYMBOLS = {
    NavigationCommand.FORWARD: "▲ FORWARD",
    NavigationCommand.STOP: "■ STOP",
    NavigationCommand.LEFT: "◄ LEFT",
    NavigationCommand.RIGHT: "RIGHT ►",
    NavigationCommand.SEARCH: "? SEARCH",
}

_COMMAND_COLORS = {
    NavigationCommand.FORWARD: (50, 220, 50),
    NavigationCommand.STOP: (50, 50, 230),
    NavigationCommand.LEFT: (220, 180, 50),
    NavigationCommand.RIGHT: (220, 180, 50),
    NavigationCommand.SEARCH: (180, 50, 220),
}


class UIRenderer:
    """
    Rendu de l'interface utilisateur OpenCV.

    Fournit des méthodes pour dessiner le HUD de suivi,
    le squelette MediaPipe sur le propriétaire,
    la barre de progression d'enregistrement et la galerie d'images.
    """

    _MAIN_WINDOW = "Robot Suiveur — Vue Caméra"
    _GALLERY_WINDOW = "Galerie du Propriétaire"

    def __init__(self, frame_width: int, frame_height: int) -> None:
        """
        Initialise le renderer UI.

        Args:
            frame_width: Largeur du frame principal en pixels.
            frame_height: Hauteur du frame principal en pixels.
        """
        self._width = frame_width
        self._height = frame_height
        self._gallery_visible = False

        # Création de la fenêtre principale
        cv2.namedWindow(self._MAIN_WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(self._MAIN_WINDOW, frame_width, frame_height)

    def draw_tracking_hud(
        self,
        frame: np.ndarray,
        tracks: list[TrackResult],
        owner_match: OwnerMatch | None,
        command_packet: CommandPacket,
        fps: float,
        pose_analyzer: PoseAnalyzer | None = None,
    ) -> np.ndarray:
        """
        Dessine le HUD complet de suivi sur le frame,
        incluant le squelette MediaPipe superposé sur le propriétaire.

        Args:
            frame: Frame BGR courant (modifié en place).
            tracks: Liste de tous les individus suivis.
            owner_match: Correspondance du propriétaire (ou None).
            command_packet: Commande de navigation courante.
            fps: Fréquence d'images courante.
            pose_analyzer: Analyseur de pose pour dessiner le squelette (optionnel).

        Returns:
            Frame annoté.
        """
        output = frame.copy()
        owner_id = owner_match.track.track_id if owner_match else None

        # ── Squelette MediaPipe sur le propriétaire (avant les boîtes, pour être en dessous) ──
        if owner_match is not None and pose_analyzer is not None:
            pose_analyzer.draw_skeleton(
                output,
                owner_match.pose,
                color_connections=_SKELETON_CONN_COLOR,
                color_landmarks=_SKELETON_LM_COLOR,
                landmark_radius=4,
                line_thickness=2,
            )

        # ── Boîtes englobantes de chaque personne suivie ──────────────────
        for track in tracks:
            is_owner = (track.track_id == owner_id)
            color = _COLOR_OWNER if is_owner else _COLOR_PERSON

            x1, y1, x2, y2 = [int(v) for v in track.bbox_xyxy]

            # Boîte englobante (plus épaisse pour le propriétaire)
            thickness = _THICKNESS_BOLD + 1 if is_owner else _THICKNESS_BOLD
            cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)

            # Étiquette : ID + confiance + score Re-ID si propriétaire
            if is_owner and owner_match:
                dist_cm = command_packet.distance_cm
                label = (
                    f"OWNER  sim={owner_match.similarity:.2f}  "
                    f"ID#{track.track_id}  {dist_cm:.1f}cm"
                )
                pose_label = (
                    f"{owner_match.pose.orientation.value} | "
                    f"{owner_match.pose.direction.value}"
                )
                self._draw_label(output, label, x1, y1 - 24, color)
                self._draw_label(output, pose_label, x1, y1 - 6, _COLOR_YELLOW)
            else:
                label = f"Person ID#{track.track_id}  {track.confidence:.2f}"
                self._draw_label(output, label, x1, y1 - 8, color)

        # ── Panneau de commande en bas à gauche ───────────────────────────
        self._draw_command_panel(output, command_packet)

        # ── FPS et statut en haut à droite ────────────────────────────────
        self._draw_stats_panel(output, fps, len(tracks), owner_match is not None)

        # ── Ligne centrale (aide visuelle pour la navigation) ─────────────
        center_x = self._width // 2
        cv2.line(output, (center_x, 0), (center_x, self._height), (80, 80, 80), 1)

        return output

    def draw_registration_progress(
        self, frame: np.ndarray, status: RegistrationStatus
    ) -> np.ndarray:
        """
        Dessine l'overlay de progression d'enregistrement.

        Args:
            frame: Frame BGR courant.
            status: Statut courant de l'enregistrement.

        Returns:
            Frame annoté avec la progression.
        """
        output = frame.copy()

        # Fondu semi-transparent en haut du frame
        overlay = output.copy()
        cv2.rectangle(overlay, (0, 0), (self._width, 120), _COLOR_HUD_BG, -1)
        cv2.addWeighted(overlay, 0.75, output, 0.25, 0, output)

        # Titre
        cv2.putText(
            output, "ENREGISTREMENT DU PROPRIETAIRE",
            (10, 28), _FONT, _FONT_MEDIUM, _COLOR_YELLOW, _THICKNESS_BOLD
        )

        # Point de vue courant
        cv2.putText(
            output,
            f"Point de vue : {status.current_viewpoint}  "
            f"({status.viewpoint_index + 1}/8)",
            (10, 52), _FONT, _FONT_SMALL, _COLOR_WHITE, _THICKNESS_THIN
        )

        # Compteur d'images
        cv2.putText(
            output,
            f"Images : {status.captured_count} / {status.target_count}",
            (10, 72), _FONT, _FONT_SMALL, _COLOR_WHITE, _THICKNESS_THIN
        )

        # Barre de progression
        bar_x, bar_y = 10, 88
        bar_w, bar_h = self._width - 20, 16
        fill_w = int(bar_w * status.progress_percent / 100)

        cv2.rectangle(output, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                      _COLOR_PROGRESS_BG, -1)
        if fill_w > 0:
            cv2.rectangle(output, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h),
                          _COLOR_PROGRESS_FG, -1)
        cv2.rectangle(output, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                      _COLOR_WHITE, 1)

        # Pourcentage
        pct_text = f"{status.progress_percent:.0f}%"
        cv2.putText(output, pct_text,
                    (bar_x + bar_w // 2 - 15, bar_y + 12),
                    _FONT, _FONT_SMALL, _COLOR_WHITE, _THICKNESS_THIN)

        # Message de guidance
        if status.state == RegistrationState.CAPTURING:
            guide_msg = "Tournez lentement sur vous-meme..."
        else:
            guide_msg = "Appuyez ESPACE pour demarrer l'enregistrement."

        cv2.putText(
            output, guide_msg,
            (10, self._height - 12), _FONT, _FONT_SMALL, _COLOR_YELLOW, _THICKNESS_THIN
        )

        return output

    def draw_idle_screen(self, frame: np.ndarray, has_owner: bool) -> np.ndarray:
        """
        Affiche l'écran d'attente avec les instructions de raccourcis.

        Args:
            frame: Frame BGR courant.
            has_owner: True si un profil de propriétaire existe déjà.

        Returns:
            Frame annoté.
        """
        output = frame.copy()

        # Bande d'information en bas
        overlay = output.copy()
        cv2.rectangle(overlay, (0, self._height - 70), (self._width, self._height),
                      _COLOR_HUD_BG, -1)
        cv2.addWeighted(overlay, 0.80, output, 0.20, 0, output)

        status_text = (
            "Proprietaire enregistre — Suivi actif"
            if has_owner else
            "Aucun proprietaire — Appuyez ESPACE pour enregistrer"
        )
        cv2.putText(output, status_text,
                    (10, self._height - 50), _FONT, _FONT_SMALL,
                    _COLOR_OWNER if has_owner else _COLOR_YELLOW, _THICKNESS_THIN)

        shortcuts = "ESPACE: Enregistrer  |  G: Galerie  |  R: Reinitialiser  |  ESC: Quitter"
        cv2.putText(output, shortcuts,
                    (10, self._height - 14), _FONT, _FONT_SMALL,
                    _COLOR_WHITE, _THICKNESS_THIN)

        return output

    def show_owner_gallery(self, images: list[np.ndarray]) -> None:
        """
        Affiche une mosaïque de toutes les images enregistrées du propriétaire.

        Args:
            images: Liste d'images BGR enregistrées.
        """
        if not images:
            logger.warning("Aucune image enregistrée à afficher.")
            return

        # Configuration de la mosaïque
        thumb_w, thumb_h = 96, 128
        cols = min(10, len(images))
        rows = math.ceil(len(images) / cols)

        mosaic_w = cols * thumb_w
        mosaic_h = rows * thumb_h
        mosaic = np.zeros((mosaic_h, mosaic_w, 3), dtype=np.uint8)

        for idx, img in enumerate(images):
            row, col = divmod(idx, cols)
            thumb = cv2.resize(img, (thumb_w, thumb_h))
            y_start = row * thumb_h
            x_start = col * thumb_w
            mosaic[y_start:y_start + thumb_h, x_start:x_start + thumb_w] = thumb

        cv2.namedWindow(self._GALLERY_WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.imshow(self._GALLERY_WINDOW, mosaic)
        self._gallery_visible = True

    def close_gallery(self) -> None:
        """Ferme la fenêtre de galerie si elle est ouverte."""
        if self._gallery_visible:
            try:
                cv2.destroyWindow(self._GALLERY_WINDOW)
            except Exception:
                pass
            self._gallery_visible = False

    def show(self, frame: np.ndarray) -> None:
        """
        Affiche le frame dans la fenêtre principale.

        Args:
            frame: Frame BGR à afficher.
        """
        cv2.imshow(self._MAIN_WINDOW, frame)

    def wait_key(self, delay_ms: int = 1) -> int:
        """
        Attend un appui de touche pendant un délai donné.

        Args:
            delay_ms: Délai d'attente en millisecondes.

        Returns:
            Code de la touche pressée (-1 si aucune).
        """
        return cv2.waitKey(delay_ms) & 0xFF

    def destroy_all(self) -> None:
        """Ferme toutes les fenêtres OpenCV."""
        cv2.destroyAllWindows()

    # --- Méthodes privées d'aide au dessin ---

    def _draw_label(
        self,
        frame: np.ndarray,
        text: str,
        x: int,
        y: int,
        color: tuple,
    ) -> None:
        """Dessine un label avec fond semi-transparent."""
        (text_w, text_h), _ = cv2.getTextSize(text, _FONT, _FONT_SMALL, _THICKNESS_THIN)
        y_clamped = max(text_h + 4, y)

        # Fond du label
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (x - 2, y_clamped - text_h - 4),
            (x + text_w + 2, y_clamped + 2),
            _COLOR_HUD_BG, -1
        )
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        cv2.putText(frame, text, (x, y_clamped), _FONT, _FONT_SMALL,
                    color, _THICKNESS_THIN)

    def _draw_command_panel(
        self, frame: np.ndarray, packet: CommandPacket
    ) -> None:
        """Dessine le panneau de commande de navigation avec distance et identification."""
        panel_x, panel_y = 10, self._height - 115
        panel_w, panel_h = 230, 105

        # Fond semi-transparent
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, panel_y),
                      (panel_x + panel_w, panel_y + panel_h), _COLOR_HUD_BG, -1)
        cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

        # Symbole et couleur de la commande
        symbol = _COMMAND_SYMBOLS.get(packet.command, packet.command.value)
        cmd_color = _COMMAND_COLORS.get(packet.command, _COLOR_WHITE)

        cv2.putText(frame, "COMMANDE", (panel_x + 5, panel_y + 18),
                    _FONT, _FONT_SMALL, _COLOR_WHITE, _THICKNESS_THIN)
        cv2.putText(frame, symbol, (panel_x + 5, panel_y + 48),
                    _FONT, _FONT_LARGE, cmd_color, _THICKNESS_BOLD)

        # Identification et distance
        identification = "Registered" if packet.owner_detected else "Searching"
        id_color = _COLOR_OWNER if packet.owner_detected else _COLOR_LOST
        cv2.putText(frame, f"ID: {identification}", (panel_x + 5, panel_y + 70),
                    _FONT, _FONT_SMALL, id_color, _THICKNESS_THIN)

        if packet.owner_detected:
            dist_text = f"Distance: {packet.distance_cm:.1f} cm"
            dist_color = _COLOR_CYAN if packet.distance_cm > 100 else _COLOR_LOST
            cv2.putText(frame, dist_text, (panel_x + 5, panel_y + 90),
                        _FONT, _FONT_SMALL, dist_color, _THICKNESS_THIN)
        else:
            cv2.putText(frame, "Proprietaire perdu", (panel_x + 5, panel_y + 90),
                        _FONT, _FONT_SMALL, _COLOR_LOST, _THICKNESS_THIN)

    def _draw_stats_panel(
        self,
        frame: np.ndarray,
        fps: float,
        person_count: int,
        owner_found: bool,
    ) -> None:
        """Dessine le panneau de statistiques en haut à droite."""
        panel_x = self._width - 180
        panel_y = 8

        stats = [
            (f"FPS : {fps:.1f}", _COLOR_WHITE),
            (f"Personnes : {person_count}", _COLOR_WHITE),
            (
                "Proprietaire : OUI" if owner_found else "Proprietaire : NON",
                _COLOR_OWNER if owner_found else _COLOR_LOST,
            ),
        ]

        for i, (text, color) in enumerate(stats):
            y_pos = panel_y + i * 22
            (tw, th), _ = cv2.getTextSize(text, _FONT, _FONT_SMALL, _THICKNESS_THIN)
            overlay = frame.copy()
            cv2.rectangle(overlay, (panel_x - 4, y_pos - th - 2),
                          (self._width - 4, y_pos + 4), _COLOR_HUD_BG, -1)
            cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
            cv2.putText(frame, text, (panel_x, y_pos), _FONT, _FONT_SMALL,
                        color, _THICKNESS_THIN)
