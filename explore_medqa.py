
import pandas as pd
from pathlib import Path

DATA_PATH = Path(__file__).parent / "data" / "medqa_fr_2000.csv"

print("===== EXPLORATION MEDQADATA-FR =====")

df = pd.read_csv(DATA_PATH)

print("\n1. Dimensions du dataset :")
print(df.shape)

print("\n2. Noms des colonnes :")
print(df.columns.tolist())

print("\n3. Aperçu des 5 premières lignes :")
print(df.head().to_string())

print("\n4. Types des colonnes :")
print(df.dtypes)

print("\n5. Valeurs manquantes :")
print(df.isnull().sum())

print("\n6. Nombre de doublons :")
print(df.duplicated().sum())

print("\n===== EXPLORATION TERMINEE =====")
