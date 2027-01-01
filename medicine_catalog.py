import json
import re
import unicodedata
from pathlib import Path


ALIASES = {
    "acetaminophene": "paracetamol",
    "acetaminophen": "paracetamol",
    "aspirine": "acetylsalicylique",
    "ibuprofen": "ibuprofene",
    "panadol": "paracetamol",
}
ARABIC_MEDICINE_ALIASES = {
    "باراسيتامول": "paracetamol",
    "ايبوبروفين": "ibuprofene",
    "إيبوبروفين": "ibuprofene",
    "أسبرين": "acetylsalicylique",
    "اسبرين": "acetylsalicylique",
    "أموكسيسيلين": "amoxicilline",
    "اموكسيسيلين": "amoxicilline",
    "أوميبرازول": "omeprazole",
    "اوميبرازول": "omeprazole",
    "سيتريزين": "cetirizine",
    "ميتفورمين": "metformine",
}

STOP_WORDS = {
    "a", "ai", "alors", "ans", "au", "aucun", "aux", "avec", "bien",
    "c", "ce", "cette", "charge", "chez", "comment", "comparaison",
    "compare", "contre", "de", "des", "difference", "dois", "du", "effet",
    "d", "effets", "en", "est", "et", "faire", "femme", "homme",
    "hypertension",
    "indication", "indications", "interaction", "interactions", "j", "la",
    "l", "le", "les", "m", "ma", "medicament", "medicaments", "moi",
    "mon", "n", "ou", "par", "patient", "pour", "prise", "qu", "que",
    "quel", "quelle", "quels", "quelles", "quoi", "risque", "risques",
    "role", "s", "secondaire", "secondaires", "sert", "sont", "t",
    "traitement", "un", "une", "utilite",
    "a3radh", "a3redh", "bech", "chneya", "chnoua", "chnouma",
    "dawa", "dwe", "el", "fi", "famma", "kifech", "mta3", "ya3mel",
    "yaamel", "yesta3mel", "yesta3ml",
}


def normalize_tokens(text):
    normalized = unicodedata.normalize("NFKD", text.casefold())
    without_accents = "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    )
    return re.findall(r"[a-z0-9]+", without_accents)


def expand_medicine_aliases(tokens):
    expanded = []
    for token in tokens:
        canonical = ALIASES.get(token, token)
        if canonical not in expanded:
            expanded.append(canonical)
    return expanded


def unique_active_substance_names(active_substances):
    unique = []
    seen = set()
    if not isinstance(active_substances, list):
        return unique
    for substance in active_substances:
        name = (
            substance.get("name", "")
            if isinstance(substance, dict)
            else substance
        )
        if not isinstance(name, str):
            continue
        tokens = tuple(normalize_tokens(name))
        if tokens and tokens not in seen:
            seen.add(tokens)
            unique.append(name.strip())
    return unique


def load_medicine_catalog(path):
    catalog_path = Path(path)
    if not catalog_path.exists():
        raise FileNotFoundError(
            f"Catalogue absent : {catalog_path}. "
            "Lancez import_medicaments_bdpm.py."
        )

    catalog = []
    with catalog_path.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                catalog.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"JSON invalide dans {catalog_path.name}, "
                    f"ligne {line_number}."
                ) from error
    for medicine in catalog:
        searchable_text = " ".join(
            [
                medicine.get("name", ""),
                *medicine.get("active_substances", []),
            ]
        )
        medicine["_search_tokens"] = set(normalize_tokens(searchable_text))
    return catalog


def search_medicine_catalog(question, catalog, limit=3):
    raw_tokens = normalize_tokens(question)
    arabic_alias_tokens = [
        canonical
        for alias, canonical in ARABIC_MEDICINE_ALIASES.items()
        if alias in question
    ]
    raw_tokens.extend(arabic_alias_tokens)
    alias_requested = (
        any(token in ALIASES for token in raw_tokens)
        or bool(arabic_alias_tokens)
    )
    query_tokens = [
        token
        for token in expand_medicine_aliases(raw_tokens)
        if token not in STOP_WORDS and not token.isdigit()
    ]
    if not query_tokens:
        return []

    query_terms = set(query_tokens)
    matches = []
    for medicine in catalog:
        medicine_terms = medicine.get("_search_tokens")
        if medicine_terms is None:
            searchable_text = " ".join(
                [
                    medicine.get("name", ""),
                    *medicine.get("active_substances", []),
                ]
            )
            medicine_terms = set(normalize_tokens(searchable_text))
        overlap = query_terms & medicine_terms
        if not overlap:
            continue

        score = len(overlap) / len(query_terms)
        metadata = medicine.get("metadata", {})
        content = medicine.get("content")
        if content is None:
            content = " ".join(
                [
                    medicine.get("name", ""),
                    *medicine.get("active_substances", []),
                ]
            )
        active_substances = unique_active_substance_names(
            metadata.get("active_substances", [])
        )
        if alias_requested and len(active_substances) != 1:
            continue
        matches.append({
            "chunk_id": medicine["cis"],
            "content": content,
            "score": score,
            "metadata": {
                **metadata,
                "source_type": "medication_catalog",
                "single_active_substance": len(active_substances) == 1,
            },
        })

    matches.sort(
        key=lambda result: (
            result["score"],
            result["metadata"].get("single_active_substance", False),
            result["metadata"].get("commercialization_status") == "Commercialisée",
        ),
        reverse=True,
    )
    return matches[:limit]


def asks_for_medicine_guidance(question):
    question_terms = set(normalize_tokens(question))
    guidance_terms = {
        "comparer", "comparaison", "contre", "contreindication",
        "contreindications", "difference", "dosage", "dose", "effet",
        "effets", "indication", "indications", "interaction", "interactions",
        "posologie", "precaution", "precautions", "risque", "risques",
        "sert", "soigner", "traiter", "traitement", "utilisation", "utilise",
        "utiliser",
        "a3radh", "a3redh", "chnoua", "chneya", "chnouma", "ya3mel",
        "yaamel", "yesta3mel", "yesta3ml",
    }
    arabic_guidance = (
        "اعراض" in question
        or "أعراض" in question
        or "الآثار الجانبية" in question
        or "أضرار" in question
        or "يستعمل" in question
        or "استعمال" in question
        or "تفاعلات" in question
        or "موانع" in question
        or "جرعة" in question
    )
    return bool(question_terms & guidance_terms) or arabic_guidance


def asks_about_unnamed_medicine(question):
    question_terms = set(normalize_tokens(question))
    return bool(
        question_terms & {"dawa", "dwe", "medicament", "medicaments"}
        or any(term in question for term in ("الدواء", "دواء", "الدواء هذا"))
    )


def asks_for_dose_question(question):
    question_terms = set(normalize_tokens(question))
    if {"dose", "dosage", "posologie", "mg", "ml"} & question_terms:
        return True
    if (
        "combien" in question_terms
        and bool(
            {"prendre", "comprime", "comprimes", "gelule", "gelules", "fois"}
            & question_terms
        )
    ):
        return True
    return (
        bool({"ch7al", "9adech"} & question_terms)
        or "جرعة" in question
        or "قداش" in question
        or "كمية" in question and "دواء" in question
    )


def is_bare_health_statement(question):
    question_tokens = normalize_tokens(question)
    if "?" not in question and "؟" not in question:
        if (
            question.lstrip().startswith(("عندي", "أعاني", "نحس"))
            or question_tokens[:1] == ["3andi"]
        ) and not asks_for_medicine_guidance(question):
            return True
    return (
        "?" not in question
        and "؟" not in question
        and any(
            tuple(question_tokens[:len(prefix)]) == prefix
            for prefix in (("j", "ai"), ("je", "souffre"), ("je", "suis"))
        )
        and not {
            "comment", "pourquoi", "quel", "quelle", "quels", "quelles",
            "quoi", "traitement", "medicament", "prendre", "faire", "dois",
            "peut", "peux", "expliquer",
        }.intersection(question_tokens)
    )
