"""
Moteur de ré-identification de personnes basé sur OSNet via ONNX Runtime.
Extrait des vecteurs d'embedding pour comparer les apparences des personnes.
"""

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Dimensions d'entrée standard pour OSNet
_REID_INPUT_WIDTH = 128
_REID_INPUT_HEIGHT = 256

# Normalisation ImageNet
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ReIdEngine:
    """
    Moteur de ré-identification basé sur OSNet (osnet_ain_x0_25) exporté en ONNX.

    Charge le modèle ONNX une seule fois, puis extrait des embeddings
    normalisés L2 pour comparer l'apparence des personnes.
    """

    def __init__(self, model_path: str) -> None:
        """
        Initialise le moteur ONNX de ré-identification.

        Args:
            model_path: Chemin vers le fichier ONNX du modèle OSNet.

        Raises:
            FileNotFoundError: Si le fichier ONNX n'existe pas.
            RuntimeError: Si le chargement du modèle échoue.
        """
        import onnxruntime as ort

        if not __import__("os").path.isfile(model_path):
            raise FileNotFoundError(
                f"Modèle Re-ID introuvable : '{model_path}'\n"
                "Exécutez d'abord : python tools/export_reid_model.py"
            )

        # Options d'inférence optimisées pour CPU
        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session_options.intra_op_num_threads = 2   # Limiter les threads sur RPi

        self._session = ort.InferenceSession(
            model_path,
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name

        logger.info(f"ReIdEngine chargé depuis '{model_path}'.")

    def extract_embedding(self, crop: np.ndarray) -> np.ndarray | None:
        """
        Extrait un vecteur d'embedding normalisé depuis un crop de personne.

        Args:
            crop: Image BGR recadrée de la personne (taille quelconque).

        Returns:
            Vecteur d'embedding numpy 1D normalisé L2, ou None si invalide.
        """
        if crop is None or crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
            return None

        # Redimensionnement et conversion BGR → RGB
        resized = cv2.resize(crop, (_REID_INPUT_WIDTH, _REID_INPUT_HEIGHT))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        # Normalisation : [0,255] → [0,1] → normalisation ImageNet
        normalized = (rgb.astype(np.float32) / 255.0 - _MEAN) / _STD

        # Format NCHW pour ONNX Runtime : (H, W, C) → (1, C, H, W)
        input_tensor = normalized.transpose(2, 0, 1)[np.newaxis, :]

        # Inférence
        outputs = self._session.run(None, {self._input_name: input_tensor})
        embedding = outputs[0].flatten().astype(np.float32)

        # Normalisation L2 pour la similarité cosinus
        norm = np.linalg.norm(embedding)
        if norm < 1e-6:
            return None
        return embedding / norm

    @staticmethod
    def compute_similarity(embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
        """
        Calcule la similarité cosinus entre deux embeddings normalisés.

        Args:
            embedding_a: Premier vecteur d'embedding (normalisé L2).
            embedding_b: Deuxième vecteur d'embedding (normalisé L2).

        Returns:
            Score de similarité entre -1.0 et 1.0 (1.0 = identique).
        """
        # Produit scalaire suffisant car les vecteurs sont déjà normalisés L2
        return float(np.dot(embedding_a, embedding_b))

    @staticmethod
    def average_embeddings(embeddings: list[np.ndarray]) -> np.ndarray | None:
        """
        Calcule l'embedding moyen d'une liste d'embeddings normalisés.

        Args:
            embeddings: Liste de vecteurs d'embedding normalisés L2.

        Returns:
            Embedding moyen normalisé L2, ou None si la liste est vide.
        """
        valid = [e for e in embeddings if e is not None]
        if not valid:
            return None
        mean_emb = np.mean(np.stack(valid, axis=0), axis=0).astype(np.float32)
        norm = np.linalg.norm(mean_emb)
        if norm < 1e-6:
            return None
        return mean_emb / norm
