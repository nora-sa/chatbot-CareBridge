
import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

# Chemins
BASE_DIR = Path(__file__).parent
INPUT_PATH = BASE_DIR / "data" / "medqa_chunks.jsonl"
OUTPUT_EMBEDDINGS = BASE_DIR / "data" / "medqa_embeddings.npy"
OUTPUT_METADATA = BASE_DIR / "data" / "medqa_chunks_metadata.jsonl"

print("===== CREATION DES EMBEDDINGS =====")

# 1. Charger les chunks
chunks = []

with open(INPUT_PATH, "r", encoding="utf-8") as file:
    for line in file:
        chunks.append(json.loads(line))

if not chunks:
    raise ValueError("Aucun chunk trouve !")

print("Nombre de chunks :", len(chunks))

# 2. Extraire les textes
texts = [chunk["content"] for chunk in chunks]

# 3. Charger le modele multilingue
model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

print("\nChargement du modele :", model_name)

model = SentenceTransformer(model_name)

# 4. Transformer les textes en vecteurs
print("\nGeneration des embeddings...")

embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

# 5. Sauvegarder les vecteurs
np.save(OUTPUT_EMBEDDINGS, embeddings)

# 6. Sauvegarder les informations associees
with open(OUTPUT_METADATA, "w", encoding="utf-8") as file:
    for chunk in chunks:
        file.write(
            json.dumps(chunk, ensure_ascii=False) + "\n"
        )

# 7. Afficher les resultats
print("\nDimensions des embeddings :", embeddings.shape)
print("Nombre de vecteurs :", len(embeddings))
print("Taille d'un vecteur :", embeddings.shape[1])

print("\nFichier cree :", OUTPUT_EMBEDDINGS)
print("Metadonnees sauvegardees :", OUTPUT_METADATA)

print("\n===== EMBEDDINGS TERMINES =====")
