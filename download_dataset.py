
from datasets import load_dataset
import os

print("Chargement de MedQAData-FR...")

dataset = load_dataset(
    "Williamsanderson/MedQAData-FR",
    "all",
    split="train"
)

print("Dataset chargé :", len(dataset), "exemples")

# Sélectionner 2000 exemples
small_dataset = dataset.select(range(2000))

# Créer le dossier data
os.makedirs("data", exist_ok=True)

# Sauvegarder en CSV
small_dataset.to_csv("data/medqa_fr_2000.csv", index=False)

print("Téléchargement terminé !")
print("Nombre d'exemples :", len(small_dataset))
print("Colonnes :", small_dataset.column_names)
