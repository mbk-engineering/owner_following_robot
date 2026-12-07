"""
Service d'acquisition caméra avec support multi-plateforme.
Supporte la caméra Raspberry Pi (picamera2) et les caméras USB/webcam (OpenCV).
Utilise un thread dédié pour capturer les frames en arrière-plan.
"""

import threading
import logging
import sys
import numpy as np

logger = logging.getLogger(__name__)


def _is_raspberry_pi() -> bool:
    """Vérifie si le système tourne sur un Raspberry Pi."""
    try:
        with open("/proc/device-tree/model", "r") as f:
            return "raspberry pi" in f.read().lower()
    except (FileNotFoundError, PermissionError):
        return False


class CameraService:
    """
    Service d'acquisition caméra multi-plateforme.

    Utilise picamera2 sur Raspberry Pi et cv2.VideoCapture sur PC/Linux.
    La capture s'effectue dans un thread séparé pour ne pas bloquer
    la boucle principale de traitement.
    """

    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480, fps: int = 30):
        """
        Initialise le service caméra.

        Args:
            camera_index: Indice de la caméra (pour les caméras USB/webcam).
            width: Largeur de la capture en pixels.
            height: Hauteur de la capture en pixels.
            fps: Fréquence d'images cible.
        """
        self._camera_index = camera_index
        self._width = width
        self._height = height
        self._fps = fps

        # État interne du thread de capture
        self._frame: np.ndarray | None = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._capture_thread: threading.Thread | None = None

        # Référence à la caméra (picamera2 ou cv2.VideoCapture)
        self._camera = None
        self._use_picamera2 = _is_raspberry_pi()

        # Compteur FPS interne
        self._frame_count = 0

    def start(self) -> None:
        """Démarre le thread de capture en arrière-plan."""
        self._stop_event.clear()

        if self._use_picamera2:
            self._init_picamera2()
        else:
            self._init_opencv()

        # Lancement du thread de capture
        self._capture_thread = threading.Thread(
            target=self._capture_loop,
            name="CameraCaptureThread",
            daemon=True
        )
        self._capture_thread.start()
        logger.info(f"CameraService démarré ({'picamera2' if self._use_picamera2 else 'OpenCV'}) "
                    f"à {self._width}x{self._height} @ {self._fps} FPS")

    def _init_picamera2(self) -> None:
        """Initialise la caméra Raspberry Pi via picamera2."""
        try:
            from picamera2 import Picamera2  # type: ignore
            picam2 = Picamera2()
            config = picam2.create_preview_configuration(
                main={"size": (self._width, self._height), "format": "BGR888"},
                controls={"FrameRate": float(self._fps)}
            )
            picam2.configure(config)
            picam2.start()
            self._camera = picam2
            logger.info("Caméra Raspberry Pi (picamera2) initialisée.")
        except Exception as exc:
            logger.warning(f"picamera2 indisponible ({exc}), bascule vers OpenCV.")
            self._use_picamera2 = False
            self._init_opencv()

    def _init_opencv(self) -> None:
        """Initialise la caméra USB/webcam via OpenCV."""
        import cv2
        cap = cv2.VideoCapture(self._camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Impossible d'ouvrir la caméra (indice {self._camera_index}).")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        cap.set(cv2.CAP_PROP_FPS, self._fps)
        # Réduire le tampon interne pour minimiser la latence
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._camera = cap
        logger.info(f"Caméra OpenCV (indice {self._camera_index}) initialisée.")

    def _capture_loop(self) -> None:
        """
        Boucle de capture en arrière-plan.
        Met à jour le frame partagé en permanence sans copie superflue.
        """
        while not self._stop_event.is_set():
            frame = self._read_frame()
            if frame is not None:
                with self._lock:
                    # Réutilisation du buffer existant si possible (évite les allocations)
                    self._frame = frame
                    self._frame_count += 1

    def _read_frame(self) -> np.ndarray | None:
        """Lit un frame depuis la caméra active."""
        try:
            if self._use_picamera2:
                return self._camera.capture_array("main")
            else:
                import cv2
                ret, frame = self._camera.read()
                return frame if ret else None
        except Exception as exc:
            logger.error(f"Erreur de lecture caméra : {exc}")
            return None

    def get_frame(self) -> np.ndarray | None:
        """
        Retourne le frame le plus récent capturé.

        Returns:
            Frame numpy (BGR) ou None si aucun frame disponible.
        """
        with self._lock:
            if self._frame is None:
                return None
            # Copie légère uniquement pour l'utilisateur externe
            return self._frame.copy()

    def get_frame_count(self) -> int:
        """Retourne le nombre total de frames capturés."""
        return self._frame_count

    @property
    def width(self) -> int:
        """Largeur du frame en pixels."""
        return self._width

    @property
    def height(self) -> int:
        """Hauteur du frame en pixels."""
        return self._height

    def stop(self) -> None:
        """Arrête le thread de capture et libère les ressources caméra."""
        self._stop_event.set()
        if self._capture_thread is not None:
            self._capture_thread.join(timeout=2.0)

        if self._camera is not None:
            try:
                if self._use_picamera2:
                    self._camera.stop()
                else:
                    self._camera.release()
            except Exception as exc:
                logger.warning(f"Erreur lors de la libération de la caméra : {exc}")
        logger.info("CameraService arrêté.")

    def __enter__(self) -> "CameraService":
        """Gestionnaire de contexte — démarre le service."""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Gestionnaire de contexte — arrête le service proprement."""
        self.stop()
