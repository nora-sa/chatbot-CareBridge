
import csv
import random
from pathlib import Path
from datetime import date, timedelta

random.seed(42)

# Dossier de destination
DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

def save_csv(filename, data):
    if not data:
        return

    filepath = DATA_DIR / filename

    with open(filepath, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)

    print(f"Fichier créé : {filepath}")


# 1. Patients
first_names = ["Ahmed", "Amira", "Sami", "Mariem", "Youssef",
               "Nour", "Salma", "Karim", "Ines", "Mouna"]

last_names = ["Ben Ali", "Trabelsi", "Mansouri", "Saidi",
              "Jebali", "Gharbi", "Khaldi", "Haddad"]

patients = []

for i in range(1, 101):
    patients.append({
        "patient_id": i,
        "nom": random.choice(first_names),
        "prenom": random.choice(last_names),
        "age": random.randint(18, 85),
        "sexe": random.choice(["Homme", "Femme"]),
        "email": f"patient{i}@example.com"
    })

save_csv("patients.csv", patients)


# 2. Medecins
specialties = [
    "Cardiologie",
    "Dermatologie",
    "Pediatrie",
    "Neurologie",
    "Medecine generale"
]

doctors = []

for i in range(1, 11):
    doctors.append({
        "medecin_id": i,
        "nom": random.choice(last_names),
        "prenom": random.choice(first_names),
        "specialite": random.choice(specialties)
    })

save_csv("medecins.csv", doctors)


# 3. Rendez-vous
appointments = []
statuses = ["Planifie", "Termine", "Annule"]

for i in range(1, 251):
    appointment_date = date.today() - timedelta(
        days=random.randint(0, 180)
    )

    appointments.append({
        "rendez_vous_id": i,
        "patient_id": random.randint(1, 100),
        "medecin_id": random.randint(1, 10),
        "date": appointment_date.isoformat(),
        "heure": f"{random.randint(8, 17):02d}:00",
        "statut": random.choice(statuses)
    })

save_csv("rendez_vous.csv", appointments)


# 4. Dossiers medicaux
diagnoses = [
    "Grippe",
    "Hypertension",
    "Diabete",
    "Migraine",
    "Allergie",
    "Infection respiratoire",
    "Consultation generale"
]

medical_records = []

for i in range(1, 151):
    medical_records.append({
        "dossier_id": i,
        "patient_id": random.randint(1, 100),
        "medecin_id": random.randint(1, 10),
        "diagnostic": random.choice(diagnoses),
        "date_consultation": (
            date.today() - timedelta(days=random.randint(0, 180))
        ).isoformat()
    })

save_csv("dossiers_medicaux.csv", medical_records)

print("\nGeneration terminee avec succes !")
print("4 fichiers CSV ont ete crees dans le dossier data.")
