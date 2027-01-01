import argparse
import csv
import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

from medicine_catalog import unique_active_substance_names


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PRODUCTS_URL = (
    "https://base-donnees-publique.medicaments.gouv.fr/"
    "download/file/CIS_bdpm.txt"
)
COMPOSITIONS_URL = (
    "https://base-donnees-publique.medicaments.gouv.fr/"
    "download/file/CIS_COMPO_bdpm.txt"
)
SOURCE_URL = "https://base-donnees-publique.medicaments.gouv.fr/telechargement"
PRODUCTS_PATH = DATA_DIR / "CIS_bdpm.txt"
COMPOSITIONS_PATH = DATA_DIR / "CIS_COMPO_bdpm.txt"
OUTPUT_PATH = DATA_DIR / "medicaments_fr.jsonl"
METADATA_PATH = DATA_DIR / "medicaments_fr_metadata.json"


def download_file(url, destination):
    with urlopen(url, timeout=60) as response:
        content = response.read()
    temporary_path = destination.with_suffix(destination.suffix + ".tmp")
    temporary_path.write_bytes(content)
    temporary_path.replace(destination)


def get_source_update_dates():
    with urlopen(SOURCE_URL, timeout=60) as response:
        page = response.read().decode("utf-8")

    update_dates = {}
    for filename in (PRODUCTS_PATH.name, COMPOSITIONS_PATH.name):
        href = f"/download/file/{filename}"
        link_pattern = re.compile(
            rf'<a\b[^>]*href=["\']{re.escape(href)}["\'][^>]*>(.*?)</a>',
            re.IGNORECASE | re.DOTALL,
        )
        match = link_pattern.search(page)
        if not match:
            raise RuntimeError(
                f"Date de mise à jour introuvable pour {filename} "
                "sur la page officielle de téléchargement."
            )
        link_text = re.sub(r"<[^>]+>", " ", match.group(1))
        link_text = html.unescape(link_text)
        date_match = re.search(
            r"Date de mise à jour\s*:\s*(\d{2}/\d{2}/\d{4})",
            link_text,
            re.IGNORECASE,
        )
        if not date_match:
            raise RuntimeError(
                f"Date de mise à jour introuvable pour {filename} "
                "sur la page officielle de téléchargement."
            )
        update_dates[filename] = date_match.group(1)
    return update_dates


def read_table(path, expected_columns):
    rows = []
    with path.open("r", encoding="cp1252", newline="") as file:
        for line_number, row in enumerate(csv.reader(file, delimiter="\t"), start=1):
            if len(row) != expected_columns:
                raise ValueError(
                    f"{path.name}, ligne {line_number} : "
                    f"{expected_columns} colonnes attendues, {len(row)} reçues."
                )
            rows.append([value.strip() for value in row])
    return rows


def build_medicine_records(product_rows, composition_rows, retrieved_at):
    substances_by_cis = {}
    for row in composition_rows:
        cis, _, substance_code, substance_name, dosage, reference_dose, kind, _ = row
        if kind != "SA":
            continue
        substances_by_cis.setdefault(cis, []).append({
            "code": substance_code,
            "name": substance_name,
            "dosage": dosage,
            "reference_dose": reference_dose,
        })

    records = []
    for row in product_rows:
        (
            cis,
            name,
            pharmaceutical_form,
            administration_routes,
            authorization_status,
            authorization_procedure,
            commercialization_status,
            authorization_date,
            database_status,
            european_authorization_number,
            authorization_holder,
            enhanced_monitoring,
        ) = row
        active_substances = substances_by_cis.get(cis, [])
        substance_names = unique_active_substance_names(active_substances)

        details = [
            f"Médicament : {name}",
            f"Forme : {pharmaceutical_form}" if pharmaceutical_form else "",
            f"Voie(s) : {administration_routes}" if administration_routes else "",
            (
                "Substance(s) active(s) : " + ", ".join(substance_names)
                if substance_names else ""
            ),
            f"Statut : {authorization_status}" if authorization_status else "",
            (
                f"Commercialisation : {commercialization_status}"
                if commercialization_status else ""
            ),
        ]
        records.append({
            "cis": cis,
            "name": name,
            "active_substances": substance_names,
            "content": "\n".join(detail for detail in details if detail),
            "metadata": {
                "name": name,
                "pharmaceutical_form": pharmaceutical_form,
                "administration_routes": administration_routes,
                "authorization_status": authorization_status,
                "authorization_procedure": authorization_procedure,
                "commercialization_status": commercialization_status,
                "authorization_date": authorization_date,
                "database_status": database_status,
                "european_authorization_number": european_authorization_number,
                "authorization_holder": authorization_holder,
                "enhanced_monitoring": enhanced_monitoring,
                "active_substances": active_substances,
                "source_name": "Base de données publique des médicaments (BDPM)",
                "source_url": SOURCE_URL,
                "retrieved_at": retrieved_at,
            },
        })
    return records


def write_records(records, retrieved_at, source_update_dates):
    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    metadata = {
        "source_name": "Base de données publique des médicaments (BDPM)",
        "source_url": SOURCE_URL,
        "files": {
            "specialties": PRODUCTS_URL,
            "compositions": COMPOSITIONS_URL,
        },
        "retrieved_at": retrieved_at,
        "source_update_dates": source_update_dates,
        "record_count": len(records),
        "license": "Licence Ouverte",
        "limitations": (
            "Les fichiers téléchargés décrivent les spécialités et leurs "
            "compositions ; ils ne fournissent pas les indications "
            "thérapeutiques ni une recommandation de traitement."
        ),
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Importe le catalogue officiel français des médicaments."
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Télécharge les dernières tables de la BDPM avant l'import.",
    )
    args = parser.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if args.refresh:
        download_file(PRODUCTS_URL, PRODUCTS_PATH)
        download_file(COMPOSITIONS_URL, COMPOSITIONS_PATH)
        source_update_dates = get_source_update_dates()
    elif METADATA_PATH.exists():
        existing_metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        source_update_dates = existing_metadata.get("source_update_dates", {})
    else:
        source_update_dates = {}

    for path in (PRODUCTS_PATH, COMPOSITIONS_PATH):
        if not path.exists():
            raise FileNotFoundError(
                f"{path.name} absent. Relancez avec l'option --refresh."
            )

    retrieved_at = datetime.now(timezone.utc).isoformat()
    products = read_table(PRODUCTS_PATH, expected_columns=12)
    compositions = read_table(COMPOSITIONS_PATH, expected_columns=8)
    records = build_medicine_records(products, compositions, retrieved_at)
    if not records:
        raise ValueError("Aucune spécialité médicale n'a été importée.")

    write_records(records, retrieved_at, source_update_dates)
    print(f"{len(records)} spécialités importées dans {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
