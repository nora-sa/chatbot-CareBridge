from pathlib import Path

import faiss
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
EMBEDDINGS_PATH = DATA_DIR / "medicament_rcp_embeddings.npy"
METADATA_PATH = DATA_DIR / "medicament_rcp_chunks_metadata.jsonl"
INDEX_PATH = DATA_DIR / "medicament_rcp_faiss.index"


def main():
    if not EMBEDDINGS_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Embeddings ou métadonnées RCP absents. "
            "Lancez create_medicament_rcp_embeddings.py."
        )

    embeddings = np.load(EMBEDDINGS_PATH).astype("float32")
    with METADATA_PATH.open("r", encoding="utf-8") as file:
        metadata_count = sum(1 for line in file if line.strip())
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("Les embeddings RCP doivent être une matrice non vide.")
    if embeddings.shape[0] != metadata_count:
        raise ValueError(
            "Le nombre d'embeddings ne correspond pas au nombre de passages."
        )

    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(INDEX_PATH))
    print(f"Vecteurs indexés : {index.ntotal}")
    print(f"Index RCP : {INDEX_PATH}")


if __name__ == "__main__":
    main()
