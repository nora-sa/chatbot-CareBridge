import argparse
import base64
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from import_medicament_rcp import (
    CATALOG_PATH,
    select_all_commercialized_single_ingredient_products,
)
from medicine_catalog import normalize_tokens


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_PATH = DATA_DIR / "openfda_drug_label_documents.jsonl"
METADATA_PATH = DATA_DIR / "openfda_drug_label_metadata.json"
PROGRESS_PATH = DATA_DIR / "openfda_import_progress.jsonl"
API_URL = "https://api.fda.gov/drug/label.json"
API_DOCUMENTATION_URL = "https://open.fda.gov/apis/drug/label/"
LABEL_FIELDS = {
    "indications_and_usage": "Indications and uses",
    "contraindications": "Contraindications",
    "adverse_reactions": "Adverse reactions",
    "drug_interactions": "Drug interactions",
    "warnings_and_cautions": "Warnings and precautions",
    "warnings": "Warnings",
    "do_not_use": "Do not use",
    "ask_doctor": "Ask a doctor",
    "ask_doctor_or_pharmacist": "Ask a doctor or pharmacist",
    "pregnancy_or_breast_feeding": "Pregnancy and breast-feeding",
    "purpose": "Purpose",
    "clinical_pharmacology": "Clinical pharmacology",
}
OPENFDA_INGREDIENT_ALIASES = {
    "paracetamol": ("acetaminophen",),
    "ibuprofene": ("ibuprofen",),
    "acide acetylsalicylique": ("aspirin", "acetylsalicylic acid"),
    "acetylsalicylique": ("aspirin", "acetylsalicylic acid"),
    "amoxicilline": ("amoxicillin",),
    "omeprazole": ("omeprazole",),
    "cetirizine": ("cetirizine",),
    "metformine": ("metformin",),
}
OPENFDA_LIMIT_WITHOUT_KEY = 1000
OPENFDA_LIMIT_WITH_KEY = 120000


def _text_values(value):
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, list):
        values = value
    else:
        return []
    return [
        re.sub(r"\s+", " ", item).strip()
        for item in values
        if isinstance(item, str) and item.strip()
    ]


def _source_url(set_id):
    query = urlencode({"search": f"set_id:{set_id}", "limit": 1})
    return f"{API_URL}?{query}"


def build_openfda_document(label, matched_substance, retrieved_at):
    sections = {}
    for field, title in LABEL_FIELDS.items():
        text = " ".join(_text_values(label.get(field)))
        if text:
            sections[field] = {"title": title, "content": text}
    if not sections:
        return None

    openfda = label.get("openfda", {})
    generic_names = _text_values(openfda.get("generic_name"))
    substance_names = _text_values(openfda.get("substance_name"))
    active_substances = substance_names or generic_names
    brand_names = _text_values(openfda.get("brand_name"))
    set_id = label.get("set_id")
    record_id = label.get("id")
    if not set_id or not record_id:
        return None

    name = (
        brand_names[0]
        if brand_names
        else generic_names[0]
        if generic_names
        else matched_substance
    )
    section_content = [
        f"{section['title']}:\n{section['content']}"
        for section in sections.values()
    ]
    content = "\n\n".join([
        f"US drug label: {name}",
        "Matched BDPM active substance: " + matched_substance,
        "US active ingredient(s): " + ", ".join(active_substances),
        *section_content,
    ])
    return {
        "document_id": f"openfda_{set_id}_{record_id}",
        "name": name,
        "content": content,
        "sections": sections,
        "metadata": {
            "name": name,
            "brand_names": brand_names,
            "generic_names": generic_names,
            "active_substances": active_substances,
            "matched_bdpm_substance": matched_substance,
            "matched_bdpm_substance_tokens": normalize_tokens(
                matched_substance
            ),
            "available_sections": list(sections),
            "source_type": "openfda_drug_label",
            "source_name": "openFDA - US drug label",
            "source_jurisdiction": "United States",
            "source_disclaimer": (
                "Manufacturer-submitted label data reformatted by openFDA; "
                "not verified by FDA and may differ from currently marketed "
                "or approved labeling."
            ),
            "source_url": _source_url(set_id),
            "set_id": set_id,
            "record_id": record_id,
            "effective_time": label.get("effective_time"),
            "retrieved_at": retrieved_at,
            "clinical_validation": "unverified",
        },
    }


def build_ingredient_query(substance):
    normalized_name = " ".join(normalize_tokens(substance))
    variants = [normalized_name]
    variants.extend(OPENFDA_INGREDIENT_ALIASES.get(normalized_name, ()))
    unique_variants = list(dict.fromkeys(
        variant for variant in variants if variant
    ))
    clauses = []
    for variant in unique_variants:
        escaped = variant.replace("\\", "\\\\").replace('"', '\\"')
        clauses.extend([
            f'openfda.generic_name:"{escaped}"',
            f'openfda.substance_name:"{escaped}"',
        ])
    return "(" + " OR ".join(clauses) + ")"


def fetch_labels(substance, api_key, limit):
    parameters = {
        "search": build_ingredient_query(substance),
        "sort": "effective_time:desc",
        "limit": limit,
    }
    url = f"{API_URL}?{urlencode(parameters)}"
    request = Request(
        url,
        headers={"User-Agent": "CareBridge/1.0 (openFDA label importer)"},
    )
    if api_key:
        credentials = base64.b64encode(
            f"{api_key}:".encode("utf-8")
        ).decode("ascii")
        request.add_header("Authorization", f"Basic {credentials}")
    try:
        with urlopen(request, timeout=45) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        if error.code == 404:
            return []
        raise
    return payload.get("results", [])


def load_catalog_substances():
    if not CATALOG_PATH.exists():
        raise FileNotFoundError(
            f"Catalogue absent : {CATALOG_PATH}. "
            "Lancez d'abord import_medicaments_bdpm.py."
        )
    with CATALOG_PATH.open("r", encoding="utf-8") as file:
        catalog = [json.loads(line) for line in file if line.strip()]
    products = select_all_commercialized_single_ingredient_products(catalog)
    substances = {}
    for product in products:
        name = product["active_substances"][0]
        key = " ".join(normalize_tokens(name))
        if key:
            substances.setdefault(key, name)
    return sorted(substances.values(), key=lambda name: normalize_tokens(name))


def load_import_state(api_key_configured, today):
    completed = {}
    request_count_today = 0
    seen_set_ids = set()

    if OUTPUT_PATH.exists():
        with OUTPUT_PATH.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    document = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"JSON invalide dans {OUTPUT_PATH.name}, "
                        f"ligne {line_number}."
                    ) from error
                metadata = document.get("metadata", {})
                substance = metadata.get("matched_bdpm_substance")
                if substance:
                    completed[" ".join(normalize_tokens(substance))] = "found"
                if metadata.get("set_id"):
                    seen_set_ids.add(metadata["set_id"])

    if PROGRESS_PATH.exists():
        with PROGRESS_PATH.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"JSON invalide dans {PROGRESS_PATH.name}, "
                        f"ligne {line_number}."
                    ) from error
                if (
                    event.get("status") == "requested"
                    and event.get("request_date") == today
                    and event.get("auth_mode")
                    == ("key" if api_key_configured else "anonymous")
                ):
                    request_count_today += 1
                if event.get("status") in {
                    "found", "no_results", "no_sections",
                }:
                    key = " ".join(
                        normalize_tokens(event.get("substance", ""))
                    )
                    if key:
                        completed[key] = event["status"]

    return completed, request_count_today, seen_set_ids


def _append_progress(file, event):
    file.write(json.dumps(event, ensure_ascii=False) + "\n")
    file.flush()


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Importe séparément des étiquetages openFDA et reprend les lots "
            "sans dépasser les quotas publiés."
        )
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--substance",
        action="append",
        help="Substance à rechercher; répéter l'option si nécessaire.",
    )
    selection.add_argument(
        "--all-bdpm",
        action="store_true",
        help="Traite toutes les substances commercialisées monocomposantes.",
    )
    parser.add_argument(
        "--limit-per-substance",
        type=int,
        default=5,
        help="Nombre maximal d'étiquettes récentes à récupérer par substance.",
    )
    parser.add_argument(
        "--max-requests",
        type=int,
        help="Nombre maximal de requêtes pour cette exécution.",
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=0.4,
        help="Pause entre les requêtes openFDA (défaut : 0,4 seconde).",
    )
    args = parser.parse_args()
    if args.limit_per_substance < 1 or args.limit_per_substance > 1000:
        raise ValueError("--limit-per-substance doit être compris entre 1 et 1000.")
    if args.max_requests is not None and args.max_requests < 1:
        raise ValueError("--max-requests doit être supérieur à zéro.")
    if args.delay_seconds < 0:
        raise ValueError("--delay-seconds ne peut pas être négatif.")

    selected = (
        load_catalog_substances()
        if args.all_bdpm
        else list(dict.fromkeys(args.substance))
    )
    if not selected:
        raise ValueError("Aucune substance à importer.")

    api_key = os.getenv("OPENFDA_API_KEY")
    api_key_configured = bool(api_key)
    daily_limit = (
        OPENFDA_LIMIT_WITH_KEY
        if api_key_configured
        else OPENFDA_LIMIT_WITHOUT_KEY
    )
    run_limit = min(
        args.max_requests or daily_limit,
        daily_limit,
    )
    today = datetime.now(timezone.utc).date().isoformat()
    completed, request_count_today, seen_set_ids = load_import_state(
        api_key_configured,
        today,
    )
    if request_count_today >= daily_limit:
        print(
            f"Quota journalier atteint ({daily_limit} requêtes). "
            "Le prochain lot pourra reprendre après le renouvellement."
        )
        return

    pending = [
        substance
        for substance in selected
        if " ".join(normalize_tokens(substance))
        not in completed
    ]
    remaining_quota = daily_limit - request_count_today
    run_limit = min(run_limit, remaining_quota)
    pending = pending[:run_limit]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    retrieved_at = datetime.now(timezone.utc).isoformat()
    imported_this_run = 0
    requests_this_run = 0
    auth_mode = "key" if api_key_configured else "anonymous"
    with (
        OUTPUT_PATH.open("a", encoding="utf-8") as output_file,
        PROGRESS_PATH.open("a", encoding="utf-8") as progress_file,
    ):
        for substance in pending:
            _append_progress(progress_file, {
                "substance": substance,
                "status": "requested",
                "request_date": today,
                "auth_mode": auth_mode,
            })
            requests_this_run += 1
            labels = fetch_labels(
                substance,
                api_key,
                args.limit_per_substance,
            )
            new_documents = []
            for label in labels:
                document = build_openfda_document(
                    label,
                    substance,
                    retrieved_at,
                )
                if (
                    document
                    and document["metadata"]["set_id"] not in seen_set_ids
                ):
                    new_documents.append(document)
                    seen_set_ids.add(document["metadata"]["set_id"])

            for document in new_documents:
                output_file.write(
                    json.dumps(document, ensure_ascii=False) + "\n"
                )
            output_file.flush()
            status = (
                "found"
                if new_documents
                else "no_results"
                if not labels
                else "no_sections"
            )
            completed[" ".join(normalize_tokens(substance))] = status
            _append_progress(progress_file, {
                "substance": substance,
                "status": status,
                "record_count": len(new_documents),
                "completed_at": datetime.now(timezone.utc).isoformat(),
            })
            imported_this_run += len(new_documents)
            if requests_this_run % 50 == 0:
                print(
                    f"Requêtes dans ce lot : {requests_this_run}; "
                    f"étiquettes ajoutées : {imported_this_run}."
                )
            if args.delay_seconds:
                time.sleep(args.delay_seconds)

    remaining_count = sum(
        " ".join(normalize_tokens(substance)) not in completed
        for substance in selected
    )
    metadata = {
        "source_name": "openFDA drug product labeling API",
        "source_url": API_DOCUMENTATION_URL,
        "source_jurisdiction": "United States",
        "retrieved_at": retrieved_at,
        "target_substance_count": len(selected),
        "processed_substance_count": len(selected) - remaining_count,
        "remaining_substance_count": remaining_count,
        "document_count": len(seen_set_ids),
        "imported_this_run": imported_this_run,
        "requests_this_run": requests_this_run,
        "requests_today": request_count_today + requests_this_run,
        "daily_request_limit": daily_limit,
        "api_key_configured": api_key_configured,
        "complete": remaining_count == 0,
        "unmatched_substances": sorted(
            substance
            for substance in selected
            if completed.get(" ".join(normalize_tokens(substance)))
            == "no_results"
        ),
        "excluded_section": (
            "dosage_and_administration n'est pas importé pour éviter "
            "les recommandations posologiques personnalisées."
        ),
        "disclaimer": (
            "openFDA précise que les étiquettes sont soumises par les "
            "fabricants, reformattées par l'API, non vérifiées par la FDA "
            "et susceptibles de différer des produits actuellement "
            "commercialisés ou de l'étiquetage approuvé."
        ),
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Etiquettes openFDA ajoutées : {imported_this_run}; "
        f"requêtes : {requests_this_run}; substances restantes : "
        f"{remaining_count}."
    )
    print(f"Documents : {OUTPUT_PATH}")
    print(f"Métadonnées : {METADATA_PATH}")


if __name__ == "__main__":
    main()
