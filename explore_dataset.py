
import pandas as pd

# Charger le dataset
df = pd.read_csv("data/medqa_fr_2000.csv")

# 1. Dimensions du dataset
print("\n===== DIMENSIONS =====")
print("Nombre de lignes :", df.shape[0])
print("Nombre de colonnes :", df.shape[1])

# 2. Noms des colonnes
print("\n===== COLONNES =====")
print(df.columns.tolist())

# 3. Informations générales
print("\n===== INFORMATIONS =====")
df.info()

# 4. Valeurs manquantes
print("\n===== VALEURS MANQUANTES =====")
print(df.isnull().sum())

# 5. Doublons
print("\n===== DOUBLONS =====")
print("Nombre de doublons :", df.duplicated().sum())

# 6. Quelques exemples
print("\n===== 5 PREMIERS EXEMPLES =====")
print(df.head())

# 7. Statistiques générales
print("\n===== STATISTIQUES =====")
print(df.describe(include="all"))
