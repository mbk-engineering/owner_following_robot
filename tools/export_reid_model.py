"""
Script d'export unique du modèle OSNet vers le format ONNX.
À exécuter une seule fois sur une machine avec torchreid et torch installés.
Le fichier ONNX généré est utilisé à l'exécution par le ReIdEngine via ONNX Runtime.

Usage:
    python tools/export_reid_model.py
"""

import os
import sys

# Ajout du répertoire racine au chemin Python
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_SCRIPT_DIR)
sys.path.insert(0, _ROOT_DIR)

from config.settings import MODELS_DIR, REID_MODEL_PATH, REID_INPUT_WIDTH, REID_INPUT_HEIGHT


def export_osnet_to_onnx(output_path: str) -> None:
    """
    Exporte le modèle OSNet AIN x0.25 de torchreid vers ONNX.

    Télécharge automatiquement les poids pré-entraînés si absents.

    Args:
        output_path: Chemin de destination du fichier ONNX.
    """
    try:
        import torch
        import torchreid
    except ImportError as exc:
        print(f"[ERREUR] Dépendances manquantes : {exc}")
        print("Installez avec : pip install torch torchreid")
        sys.exit(1)

    print("[INFO] Construction du modèle OSNet AIN x0.25...")
    model = torchreid.models.build_model(
        name="osnet_ain_x0_25",
        num_classes=1000,     # Valeur arbitraire — la tête de classification est ignorée
        pretrained=True,
    )
    model.eval()
    model.cpu()

    # Désactivation de la sortie de classification pour l'export embedding-only
    # En mode eval, torchreid retourne les embeddings directement
    print(f"[INFO] Export vers ONNX : {output_path}")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Entrée factice aux dimensions d'inférence standard
    dummy_input = torch.randn(1, 3, REID_INPUT_HEIGHT, REID_INPUT_WIDTH)

    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            input_names=["input"],
            output_names=["embedding"],
            dynamic_axes={
                "input": {0: "batch_size"},
                "embedding": {0: "batch_size"},
            },
            opset_version=12,
            do_constant_folding=True,
        )

    # Vérification du fichier exporté
    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"[OK] Modèle ONNX exporté : {output_path}  ({file_size_mb:.1f} MB)")
    print("[INFO] Ce fichier sera utilisé par ReIdEngine via ONNX Runtime.")


if __name__ == "__main__":
    print("=" * 60)
    print("  Export OSNet AIN x0.25 -> ONNX Runtime")
    print("=" * 60)

    if os.path.isfile(REID_MODEL_PATH):
        print(f"[INFO] Modèle déjà existant : {REID_MODEL_PATH}")
        response = input("Voulez-vous le régénérer ? (o/N) : ").strip().lower()
        if response != "o":
            print("[INFO] Export annulé.")
            sys.exit(0)

    export_osnet_to_onnx(REID_MODEL_PATH)
