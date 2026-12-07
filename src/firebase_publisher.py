"""
Éditeur/publication Firebase Realtime Database pour les commandes robot.
Publie les commandes de navigation de manière asynchrone.

Politique de publication :
- Toute NOUVELLE commande (changement d'état) est publiée IMMÉDIATEMENT.
- Un heartbeat est envoyé toutes les publish_interval_ms même si la commande n'a pas changé,
  pour garantir que Firebase ne reste jamais bloqué sur un état obsolète.
- Chaque publication est aussi journalisée en console (INFO) pour un suivi temps réel.
"""

import logging
import threading
import time
from typing import Any

from src.navigator import CommandPacket, NavigationCommand

logger = logging.getLogger(__name__)


class FirebasePublisher:
    """
    Publie les commandes de navigation sur Firebase Realtime Database.

    Les publications s'effectuent dans un thread dédié pour ne pas
    bloquer la boucle principale de traitement vidéo.

    Politique :
    - Changement de commande → publication immédiate + log console
    - Heartbeat toutes les publish_interval_ms (même commande) → garde Firebase frais
    """

    def __init__(
        self,
        credentials_path: str,
        database_url: str,
        robot_path: str = "robot",
        publish_interval_ms: int = 150,
    ) -> None:
        """
        Initialise le publisher Firebase.

        Args:
            credentials_path: Chemin vers le fichier serviceAccountKey.json.
            database_url: URL de la base de données Firebase.
            robot_path: Chemin racine dans la base de données pour le robot.
            publish_interval_ms: Intervalle du heartbeat périodique (ms).
        """
        import firebase_admin
        from firebase_admin import credentials, db

        self._db_module = db
        self._robot_path = robot_path
        self._heartbeat_interval_s = publish_interval_ms / 1000.0

        # Initialisation du SDK Firebase Admin
        try:
            cred = credentials.Certificate(credentials_path)
            if not firebase_admin._apps:
                firebase_admin.initialize_app(cred, {"databaseURL": database_url})
            self._ref = db.reference(robot_path)
            self._available = True
            logger.info(f"FirebasePublisher connecté à '{database_url}/{robot_path}'.")
        except Exception as exc:
            logger.warning(f"Firebase indisponible : {exc}. Mode simulation activé.")
            self._available = False
            self._ref = None

        # Dernière donnée publiée (pour détecter les changements)
        self._last_command: NavigationCommand | None = None
        self._last_published_data: dict[str, Any] | None = None

        # File de publication asynchrone
        self._pending_data: dict[str, Any] | None = None
        self._pending_is_change: bool = False   # True = changement → priorité haute
        self._data_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._last_heartbeat_time: float = 0.0

        # Thread de publication en arrière-plan
        self._publish_thread = threading.Thread(
            target=self._publish_loop,
            name="FirebasePublishThread",
            daemon=True,
        )
        self._publish_thread.start()

    def publish(self, packet: CommandPacket) -> None:
        """
        Met en file d'attente une commande à publier sur Firebase.

        Politique :
        - Si la commande a changé → mise en file IMMÉDIATE avec priorité haute.
        - Sinon → la prochaine itération du heartbeat se chargera de rafraîchir.

        Args:
            packet: Paquet de commande à publier.
        """
        data = packet.to_dict()
        command_changed = packet.command != self._last_command

        if command_changed:
            self._last_command = packet.command
            # Log console immédiat sur chaque changement d'état
            logger.info(
                f"[NAVIGATION] identification={data['identification']}  "
                f"status={data['status']}  "
                f"distance={data['distance']} cm"
            )

        with self._data_lock:
            # Toujours mettre à jour la donnée en attente
            self._pending_data = data
            # Marquer comme changement si c'en est un (déclenche publication rapide)
            if command_changed:
                self._pending_is_change = True

    def _publish_loop(self) -> None:
        """Boucle de publication en arrière-plan."""
        while not self._stop_event.is_set():
            data_to_publish = None
            is_forced = False

            with self._data_lock:
                now = time.time()
                heartbeat_due = (now - self._last_heartbeat_time) >= self._heartbeat_interval_s

                if self._pending_is_change and self._pending_data is not None:
                    # Changement d'état → publier immédiatement
                    data_to_publish = self._pending_data
                    self._pending_is_change = False
                    is_forced = True
                elif heartbeat_due and self._pending_data is not None:
                    # Heartbeat périodique → rafraîchir Firebase même sans changement
                    data_to_publish = self._pending_data

                if data_to_publish is not None:
                    self._last_heartbeat_time = now

            if data_to_publish is not None:
                self._do_publish(data_to_publish)

            # Petite pause pour éviter de saturer le CPU
            time.sleep(0.02)  # 20 ms — réactivité suffisante pour les changements

    def _do_publish(self, data: dict[str, Any]) -> None:
        """
        Effectue la publication Firebase effective.

        Args:
            data: Données à publier sur Firebase.
        """
        if not self._available or self._ref is None:
            logger.debug(
                f"[Simulation Firebase]  identification={data.get('identification', '?')}  "
                f"status={data.get('status', '?')}  "
                f"distance={data.get('distance', 0)} cm"
            )
            return

        try:
            self._ref.set(data)
        except Exception as exc:
            logger.warning(f"Erreur de publication Firebase : {exc}")

    def stop(self) -> None:
        """Arrête le thread de publication proprement."""
        self._stop_event.set()
        self._publish_thread.join(timeout=2.0)
        logger.info("FirebasePublisher arrêté.")
