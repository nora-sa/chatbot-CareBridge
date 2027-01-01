
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"

patients = pd.read_csv(DATA_DIR / "patients.csv")
doctors = pd.read_csv(DATA_DIR / "medecins.csv")
appointments = pd.read_csv(DATA_DIR / "rendez_vous.csv")
records = pd.read_csv(DATA_DIR / "dossiers_medicaux.csv")

print("\n===== VALIDATION DES RELATIONS =====")

# Identifiants existants
patient_ids = set(patients["patient_id"])
doctor_ids = set(doctors["medecin_id"])

# Rendez-vous
invalid_appointments = appointments[
    (~appointments["patient_id"].isin(patient_ids)) |
    (~appointments["medecin_id"].isin(doctor_ids))
]

print("\nRendez-vous invalides :", len(invalid_appointments))

# Dossiers médicaux
invalid_records = records[
    (~records["patient_id"].isin(patient_ids)) |
    (~records["medecin_id"].isin(doctor_ids))
]

print("Dossiers médicaux invalides :", len(invalid_records))

# Résultat
if len(invalid_appointments) == 0 and len(invalid_records) == 0:
    print("\nToutes les relations sont valides !")
else:
    print("\nAttention : certaines relations sont invalides.")

print("\nValidation terminee.")
