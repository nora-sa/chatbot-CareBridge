
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"

files = [
    "patients.csv",
    "medecins.csv",
    "rendez_vous.csv",
    "dossiers_medicaux.csv"
]

for filename in files:
    print("\n" + "=" * 50)
    print(f"EXPLORATION : {filename}")
    print("=" * 50)

    filepath = DATA_DIR / filename
    df = pd.read_csv(filepath)

    print("\nDimensions :", df.shape)
    print("\nColonnes :")
    print(df.columns.tolist())

    print("\nAperçu des données :")
    print(df.head())

    print("\nValeurs manquantes :")
    print(df.isnull().sum())

    print("\nNombre de doublons :", df.duplicated().sum())

print("\nExploration terminee !")
