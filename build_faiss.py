
from pathlib import Path

import faiss
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

print("===== CREATION INDEX FAISS =====")

# 1. Charger les embeddings
embeddings = np.load(DATA_DIR / "medqa_embeddings.npy")

print("Dimensions des embeddings :", embeddings.shape)

# 2. Convertir en float32
embeddings = embeddings.astype("float32")

# 3. Créer l'index FAISS
dimension = embeddings.shape[1]

faiss.normalize_L2(embeddings)
index = faiss.IndexFlatIP(dimension)

# 4. Ajouter les embeddings
index.add(embeddings)

print("Nombre de vecteurs indexés :", index.ntotal)

# 5. Sauvegarder l'index
faiss.write_index(index, str(DATA_DIR / "medqa_faiss.index"))

print("Index FAISS sauvegardé avec succès !")

# 6. Vérification
print("Index entraîné :", index.is_trained)
print("Nombre total :", index.ntotal)
