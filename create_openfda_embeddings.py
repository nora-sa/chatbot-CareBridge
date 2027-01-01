import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
INPUT_PATH = DATA_DIR / "openfda_drug_label_chunks.jsonl"
OUTPUT_EMBEDDINGS = DATA_DIR / "openfda_drug_label_embeddings.npy"
OUTPUT_METADATA = DATA_DIR / "openfda_drug_label_chunks_metadata.jsonl"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Passages openFDA absents : {INPUT_PATH}. "
            "Lancez chunk_openfda_drug_labels.py."
        )

    with INPUT_PATH.open("r", encoding="utf-8") as file:
        chunks = [json.loads(line) for line in file if line.strip()]
    if not chunks:
        raise ValueError("Aucun passage openFDA trouvé.")

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(
        [chunk["content"] for chunk in chunks],
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
        raise ValueError(
            "Les embeddings openFDA ne correspondent pas aux passages."
        )

    np.save(OUTPUT_EMBEDDINGS, embeddings.astype("float32"))
    with OUTPUT_METADATA.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(f"Vecteurs openFDA : {embeddings.shape}")
    print(f"Embeddings : {OUTPUT_EMBEDDINGS}")
    print(f"Métadonnées : {OUTPUT_METADATA}")


if __name__ == "__main__":
    main()
