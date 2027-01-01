import json
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

from medicine_catalog import (
    STOP_WORDS,
    expand_medicine_aliases,
    load_medicine_catalog,
    normalize_tokens,
    search_medicine_catalog,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

_model = None
_index = None
_chunks = None
_medicines = None
_rcp_index = None
_rcp_chunks = None
_openfda_index = None
_openfda_chunks = None


def _read_chunks(path, description):
    if not path.exists():
        raise RuntimeError(f"{description} absents.")
    with path.open("r", encoding="utf-8") as file:
        chunks = [json.loads(line) for line in file if line.strip()]
    if not chunks:
        raise RuntimeError(f"Aucun passage trouvé dans {path.name}.")
    return chunks


def _load_resources():
    global _model, _index, _chunks, _medicines, _rcp_index, _rcp_chunks
    global _openfda_index, _openfda_chunks
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    if _index is None:
        index_path = DATA_DIR / "medqa_faiss.index"
        if not index_path.exists():
            raise RuntimeError("L'index FAISS est absent. Lancez build_faiss.py.")
        _index = faiss.read_index(str(index_path))
    if _chunks is None:
        _chunks = _read_chunks(
            DATA_DIR / "medqa_chunks.jsonl",
            "Les passages médicaux",
        )
    if _medicines is None:
        _medicines = load_medicine_catalog(DATA_DIR / "medicaments_fr.jsonl")
    if _index.ntotal != len(_chunks):
        raise RuntimeError("L'index FAISS ne correspond pas aux passages médicaux.")

    rcp_index_path = DATA_DIR / "medicament_rcp_faiss.index"
    rcp_chunks_path = DATA_DIR / "medicament_rcp_chunks_metadata.jsonl"
    if _rcp_index is None and rcp_index_path.exists():
        if not rcp_chunks_path.exists():
            raise RuntimeError(
                "Métadonnées RCP absentes alors que l'index RCP existe."
            )
        _rcp_index = faiss.read_index(str(rcp_index_path))
        _rcp_chunks = _read_chunks(
            rcp_chunks_path,
            "Les passages du RCP",
        )
        if _rcp_index.ntotal != len(_rcp_chunks):
            raise RuntimeError(
                "L'index FAISS RCP ne correspond pas aux passages médicaux."
            )
    elif _rcp_index is None and rcp_chunks_path.exists():
        raise RuntimeError(
            "Passages RCP présents mais index FAISS absent. "
            "Lancez build_medicament_rcp_faiss.py."
        )

    openfda_index_path = DATA_DIR / "openfda_drug_label_faiss.index"
    openfda_chunks_path = DATA_DIR / "openfda_drug_label_chunks_metadata.jsonl"
    if _openfda_index is None and openfda_index_path.exists():
        if not openfda_chunks_path.exists():
            raise RuntimeError(
                "Métadonnées openFDA absentes alors que l'index existe."
            )
        _openfda_index = faiss.read_index(str(openfda_index_path))
        _openfda_chunks = _read_chunks(
            openfda_chunks_path,
            "Les passages openFDA",
        )
        if _openfda_index.ntotal != len(_openfda_chunks):
            raise RuntimeError(
                "L'index FAISS openFDA ne correspond pas aux passages."
            )
    elif _openfda_index is None and openfda_chunks_path.exists():
        raise RuntimeError(
            "Passages openFDA présents mais index FAISS absent. "
            "Lancez build_openfda_faiss.py."
        )


def _search_index(index, chunks, embedding, count, minimum_score, source_type):
    if index is None or index.ntotal == 0:
        return []
    scores, indices = index.search(
        embedding,
        min(count, index.ntotal),
    )
    results = []
    for score, index_position in zip(scores[0], indices[0]):
        if index_position < 0:
            continue
        similarity = float(score)
        if similarity < minimum_score:
            continue
        chunk = chunks[index_position]
        results.append({
            "chunk_id": chunk["chunk_id"],
            "content": chunk["content"],
            "score": similarity,
            "metadata": {
                **chunk.get("metadata", {}),
                "source_type": source_type,
            },
        })
    return results


def _active_substance_groups(metadata):
    groups = []
    for substance in metadata.get("active_substances", []):
        name = substance.get("name", "") if isinstance(substance, dict) else substance
        tokens = set(normalize_tokens(name)) - STOP_WORDS
        if tokens:
            group = frozenset(tokens)
            if group not in groups:
                groups.append(group)
    return groups


def _requested_rcp_sections(question):
    terms = set(normalize_tokens(question))
    original = question.casefold()
    if (
        "contre" in terms and "indications" in terms
    ) or any(term in original for term in ("موانع", "مضاد للاستعمال")):
        return {"4.3"}
    if (
        {"interaction", "interactions", "interagit"} & terms
        or any(term in original for term in ("تفاعلات", "يتفاعل"))
    ):
        return {"4.5"}
    if {
        "effet", "effets", "secondaire", "secondaires",
        "indesirable", "indesirables",
        "a3radh", "a3redh",
    } & terms or any(
        term in original
        for term in (
            "أعراض جانبية", "اعراض جانبية", "تأثيرات جانبية",
            "الآثار الجانبية", "الاعراض الجانبية", "أضرار",
        )
    ):
        return {"4.8"}
    if {
        "precaution", "precautions", "avertissement", "avertissements",
        "enceinte", "grossesse",
    } & terms or any(
        term in original
        for term in ("احتياطات", "تحذيرات", "الحمل", "حامل")
    ):
        return {"4.4", "4.3"}
    if {
        "indication", "indications", "sert", "utilisation", "utilise",
        "utiliser", "soigner", "traiter", "ya3mel", "yaamel",
        "yesta3mel", "yesta3ml", "chneya", "chnoua", "chnouma",
        "used", "use", "treat", "treats", "purpose", "helps",
    } & terms or any(
        term in original
        for term in ("يستعمل", "استعمال", "شنوة يعمل", "شنو يعمل")
    ):
        return {"4.1"}
    if {
        "classe", "class", "therapeutique", "pharmacologique",
        "classification", "groupe",
    } & terms or any(
        term in original
        for term in ("التصنيف", "المجموعة العلاجية", "الصنف")
    ):
        return {"5.1"}
    return set()


def _search_rcp(
    index,
    embedding,
    chunks,
    medicine_terms,
    requested_ingredients,
    preferred_sections,
    top_k,
    minimum_score,
):
    if index is None or index.ntotal == 0 or not chunks:
        return []

    scores, positions = index.search(embedding, index.ntotal)
    ranked = []
    active_query_terms = set().union(*requested_ingredients) if requested_ingredients else set()
    non_brand_terms = {
        "mg", "ml", "g", "ui", "comprime", "gelule", "capsule",
        "effervescent", "pellicule", "solution", "sirop",
    }
    requested_brand_terms = medicine_terms - active_query_terms - non_brand_terms
    for score, position in zip(scores[0], positions[0]):
        if position < 0:
            continue
        score = float(score)
        chunk = chunks[position]
        metadata = chunk.get("metadata", {})
        if (
            preferred_sections
            and metadata.get("rcp_section") not in preferred_sections
        ):
            continue
        active_groups = _active_substance_groups(metadata)
        identity_match = any(
            requested.intersection(active)
            for requested in requested_ingredients
            for active in active_groups
        )
        content_terms = set(normalize_tokens(chunk["content"]))
        if not identity_match and not medicine_terms.intersection(content_terms):
            continue
        if requested_ingredients and not identity_match:
            continue
        if requested_brand_terms and not requested_brand_terms.intersection(
            normalize_tokens(metadata.get("name", ""))
        ):
            continue
        if not preferred_sections and score < minimum_score:
            continue
        ranked.append((score, position))

    matching = []
    seen_chunks = set()
    seen_cis = set()
    for requested in requested_ingredients:
        for score, position in ranked:
            chunk = chunks[position]
            cis = chunk.get("metadata", {}).get("cis")
            active_groups = _active_substance_groups(
                chunk.get("metadata", {})
            )
            if (
                chunk["chunk_id"] in seen_chunks
                or cis in seen_cis
                or not any(requested.intersection(active) for active in active_groups)
            ):
                continue
            matching.append((score, position))
            seen_chunks.add(chunk["chunk_id"])
            seen_cis.add(cis)
            break

    for score, position in ranked:
        if len(matching) >= top_k:
            break
        chunk = chunks[position]
        cis = chunk.get("metadata", {}).get("cis")
        if chunk["chunk_id"] in seen_chunks or cis in seen_cis:
            continue
        matching.append((score, position))
        seen_chunks.add(chunk["chunk_id"])
        seen_cis.add(cis)

    return [{
        "chunk_id": chunks[position]["chunk_id"],
        "content": chunks[position]["content"],
        "score": float(score),
        "metadata": {
            **chunks[position].get("metadata", {}),
            "source_type": "medication_rcp",
        },
    } for score, position in matching[:top_k]]


def _search_openfda(
    index,
    embedding,
    chunks,
    medicine_terms,
    requested_ingredients,
    preferred_sections,
    top_k,
    minimum_score,
):
    if index is None or index.ntotal == 0 or not chunks:
        return []

    scores, positions = index.search(embedding, index.ntotal)
    requested_tokens = (
        set().union(*requested_ingredients)
        if requested_ingredients
        else set()
    )
    non_brand_terms = {
        "mg", "ml", "g", "ui", "comprime", "gelule", "capsule",
        "effervescent", "pellicule", "solution", "sirop",
    }
    requested_brand_terms = medicine_terms - requested_tokens - non_brand_terms
    section_map = {
        "4.1": {"indications_and_usage", "purpose"},
        "4.3": {"contraindications", "do_not_use"},
        "4.4": {
            "warnings", "warnings_and_cautions", "ask_doctor",
            "ask_doctor_or_pharmacist",
        },
        "4.5": {"drug_interactions"},
        "4.8": {"adverse_reactions"},
        "5.1": {"clinical_pharmacology"},
    }
    allowed_sections = set().union(*(
        section_map.get(section, set())
        for section in preferred_sections
    )) if preferred_sections else set()

    ranked = []
    for score, position in zip(scores[0], positions[0]):
        if position < 0:
            continue
        score = float(score)
        chunk = chunks[position]
        metadata = chunk.get("metadata", {})
        matched_tokens = set(
            metadata.get("matched_bdpm_substance_tokens", [])
        )
        if not matched_tokens:
            active_groups = _active_substance_groups(metadata)
            matched_tokens = (
                set().union(*active_groups)
                if active_groups
                else set()
            )
        if requested_ingredients and not any(
            requested.intersection(matched_tokens)
            for requested in requested_ingredients
        ):
            continue
        if (
            allowed_sections
            and metadata.get("label_section") not in allowed_sections
        ):
            continue
        brand_names = set()
        for name in metadata.get("brand_names", []):
            brand_names.update(normalize_tokens(name))
        if requested_brand_terms and not requested_brand_terms.intersection(
            brand_names
        ):
            continue
        if not allowed_sections and score < max(minimum_score, 0.35):
            continue
        ranked.append((score, position))

    matching = []
    seen = set()
    for score, position in ranked:
        metadata = chunks[position].get("metadata", {})
        set_id = metadata.get("set_id")
        identity = set_id or chunks[position]["chunk_id"]
        if identity in seen:
            continue
        matching.append((score, position))
        seen.add(identity)
        if len(matching) >= top_k:
            break

    return [{
        "chunk_id": chunks[position]["chunk_id"],
        "content": chunks[position]["content"],
        "score": float(score),
        "metadata": {
            **chunks[position].get("metadata", {}),
            "source_type": "openfda_drug_label",
        },
    } for score, position in matching]


def search_medical_information(question, top_k=4, minimum_score=0.55):
    question = question.strip()
    if not question or top_k <= 0:
        return []

    _load_resources()
    medicine_results = search_medicine_catalog(
        question,
        _medicines,
        limit=max(top_k * 4, 12),
    )
    medicine_terms = {
        token
        for token in expand_medicine_aliases(normalize_tokens(question))
        if token not in STOP_WORDS and not token.isdigit()
    }
    requested_ingredients = []
    if medicine_results:
        for medicine in medicine_results:
            groups = _active_substance_groups(medicine["metadata"])
            for group in groups:
                medicine_terms.update(group)
                if group not in requested_ingredients:
                    requested_ingredients.append(group)

    question_embedding = _model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    if medicine_results:
        preferred_sections = _requested_rcp_sections(question)
        matching_rcp = _search_rcp(
            _rcp_index,
            question_embedding,
            _rcp_chunks or [],
            medicine_terms,
            requested_ingredients,
            preferred_sections,
            top_k,
            minimum_score,
        )
        if matching_rcp:
            return matching_rcp[:top_k]
        matching_openfda = _search_openfda(
            _openfda_index,
            question_embedding,
            _openfda_chunks or [],
            medicine_terms,
            requested_ingredients,
            preferred_sections,
            top_k,
            minimum_score,
        )
        if matching_openfda:
            return matching_openfda[:top_k]
        return medicine_results[:top_k]

    results = _search_index(
        _index,
        _chunks,
        question_embedding,
        count=top_k,
        minimum_score=minimum_score,
        source_type="medqa",
    )
    return results


if __name__ == "__main__":
    question = input("\nPosez votre question médicale : ")
    for result in search_medical_information(question):
        print("\nChunk ID :", result["chunk_id"])
        print("Score :", round(result["score"], 4))
        print("Contenu :", result["content"])
        print("-" * 60)
