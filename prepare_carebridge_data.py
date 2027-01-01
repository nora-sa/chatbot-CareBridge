
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"

files = {
    "patients": "patients.csv",
    "medecins": "medecins.csv",
    "rendez_vous": "rendez_vous.csv",
    "dossiers_medicaux": "dossiers_medicaux.csv"
}

cleaned_data = {}

print("\n===== NETTOYAGE DES DONNEES CAREBRIDGE =====")

for name, filename in files.items():

    print(f"\nTraitement : {filename}")

    # Chargement
    df = pd.read_csv(DATA_DIR / filename)

    # Suppression des espaces inutiles
    for column in df.select_dtypes(include="object").columns:
        df[column] = df[column].str.strip()

    # Suppression des doublons exacts
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)

    print("Doublons supprimes :", removed)

    # Vérification des valeurs manquantes
    missing = df.isnull().sum().sum()
    print("Valeurs manquantes :", missing)

    cleaned_data[name] = df

# Conversion des dates
cleaned_data["rendez_vous"]["date"] = pd.to_datetime(
    cleaned_data["rendez_vous"]["date"],
    errors="coerce"
)

cleaned_data["dossiers_medicaux"]["date_consultation"] = pd.to_datetime(
    cleaned_data["dossiers_medicaux"]["date_consultation"],
    errors="coerce"
)

# Vérification des statuts
appointments = cleaned_data["rendez_vous"]

valid_statuses = ["Planifie", "Termine", "Annule"]

invalid_statuses = appointments[
    ~appointments["statut"].isin(valid_statuses)
]

print("\nStatuts invalides :", len(invalid_statuses))

# Détection des incohérences de dates
today = pd.Timestamp.today().normalize()

inconsistent = appointments[
    (appointments["date"] < today) &
    (appointments["statut"] == "Planifie")
]

print("Rendez-vous passes encore planifies :", len(inconsistent))

# Sauvegarde des fichiers nettoyes
for name, df in cleaned_data.items():

    output_file = DATA_DIR / f"{name}_clean.csv"

    df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"Fichier sauvegarde : {output_file.name}")

print("\n===== NETTOYAGE TERMINE =====")
print("Les fichiers originaux sont conserves.")
