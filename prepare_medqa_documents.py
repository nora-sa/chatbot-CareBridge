import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_PATH = DATA_DIR / "medqa_fr_clean.csv"
OUTPUT_PATH = DATA_DIR / "medqa_documents.jsonl"
QUALITY_REPORT_PATH = DATA_DIR / "medqa_quality_report.json"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MIN_QUESTION_ANSWER_SIMILARITY = 0.30


def build_documents(dataframe, relevance_scores, minimum_similarity):
    documents = []
    for index, (_, row) in enumerate(dataframe.iterrows()):
        relevance = float(relevance_scores[index])
        if relevance < minimum_similarity:
            continue

        content = "\n\n".join([
            f"Contexte médical :\n{row['context_question']}",
            f"Question :\n{row['question']}",
            f"Réponse source (non validée cliniquement) :\n{row['answer']}",
        ])
        documents.append({
            "content": content,
            "metadata": {
                "document_id": int(index + 1),
                "language": str(row["language"]),
                "speciality": str(row["speciality"]),
                "urgency": str(row["urgency"]),
                "article_title": str(row["article_title"]),
                "question": str(row["question"]),
                "question_answer_similarity": relevance,
                "clinical_validation": "unverified",
                "source_name": "MedQAData-FR (non validé cliniquement)",
            },
        })
    return documents


def write_quality_report(
    dataframe,
    relevance_scores,
    document_count,
    minimum_similarity,
):
    scores = np.asarray(relevance_scores, dtype=np.float32)
    report = {
        "source_file": DATA_PATH.name,
        "source_rows": int(len(dataframe)),
        "indexed_documents": document_count,
        "excluded_for_low_question_answer_similarity": int(
            np.sum(scores < minimum_similarity)
        ),
        "minimum_question_answer_similarity": minimum_similarity,
        "similarity_quantiles": {
            "p10": float(np.quantile(scores, 0.10)),
            "median": float(np.median(scores)),
            "p90": float(np.quantile(scores, 0.90)),
        },
        "limitations": (
            "La similarité est un filtre de pertinence automatique, pas une "
            "validation médicale. Les données sources doivent être relues "
            "par un professionnel avant tout usage clinique."
        ),
    }
    QUALITY_REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Prépare les documents MedQA après un filtre de pertinence."
    )
    parser.add_argument(
        "--min-relevance",
        type=float,
        default=MIN_QUESTION_ANSWER_SIMILARITY,
        help="Seuil de similarité question-réponse (défaut : 0.30).",
    )
    args = parser.parse_args()
    if not 0 <= args.min_relevance <= 1:
        raise ValueError("--min-relevance doit être compris entre 0 et 1.")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset nettoyé absent : {DATA_PATH}")

    dataframe = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    questions = dataframe["question"].fillna("").astype(str).tolist()
    answers = dataframe["answer"].fillna("").astype(str).tolist()

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(
        questions + answers,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    relevance_scores = np.sum(
        embeddings[:len(questions)] * embeddings[len(questions):],
        axis=1,
    )
    documents = build_documents(
        dataframe,
        relevance_scores,
        args.min_relevance,
    )
    if not documents:
        raise ValueError(
            "Aucun document ne satisfait le seuil de pertinence demandé."
        )

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        for document in documents:
            file.write(json.dumps(document, ensure_ascii=False) + "\n")
    write_quality_report(
        dataframe,
        relevance_scores,
        len(documents),
        args.min_relevance,
    )
    print(f"Documents conservés : {len(documents)} / {len(dataframe)}")
    print(
        "Documents sous le seuil : "
        f"{len(dataframe) - len(documents)}"
    )
    print(f"Documents RAG : {OUTPUT_PATH}")
    print(f"Rapport qualité : {QUALITY_REPORT_PATH}")


if __name__ == "__main__":
    main()
