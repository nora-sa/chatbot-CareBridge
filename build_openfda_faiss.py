from pathlib import Path

import faiss
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
EMBEDDINGS_PATH = DATA_DIR / "openfda_drug_label_embeddings.npy"
METADATA_PATH = DATA_DIR / "openfda_drug_label_chunks_metadata.jsonl"
INDEX_PATH = DATA_DIR / "openfda_drug_label_faiss.index"


def main():
    if not EMBEDDINGS_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Embeddings ou métadonnées openFDA absents. "
            "Lancez create_openfda_embeddings.py."
        )

    embeddings = np.load(EMBEDDINGS_PATH).astype("float32")
    with METADATA_PATH.open("r", encoding="utf-8") as file:
        metadata_count = sum(1 for line in file if line.strip())
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError(
            "Les embeddings openFDA doivent être une matrice non vide."
        )
    if embeddings.shape[0] != metadata_count:
        raise ValueError(
            "Le nombre d'embeddings openFDA ne correspond pas aux passages."
        )

    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(INDEX_PATH))
    print(f"Vecteurs openFDA indexés : {index.ntotal}")
    print(f"Index : {INDEX_PATH}")


if __name__ == "__main__":
    main()
