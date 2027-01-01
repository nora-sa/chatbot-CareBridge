import json
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "medqa_fr_clean.csv"
REPORT_PATH = BASE_DIR / "data" / "medqa_quality_report.json"
AUDIT_PATH = BASE_DIR / "data" / "medqa_quality_audit.json"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset absent : {DATA_PATH}")
    dataframe = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    answer_lengths = dataframe["answer"].fillna("").astype(str).str.len()
    answer_words = (
        dataframe["answer"].fillna("").astype(str).str.split().str.len()
    )
    repeated_question_mask = dataframe["question"].duplicated(keep=False)
    repeated_questions = dataframe.loc[repeated_question_mask, "question"]
    report = {
        "rows": int(len(dataframe)),
        "columns": dataframe.columns.tolist(),
        "missing_values": {
            column: int(count)
            for column, count in dataframe.isna().sum().items()
        },
        "exact_duplicate_rows": int(dataframe.duplicated().sum()),
        "distinct_repeated_questions": int(repeated_questions.nunique()),
        "rows_with_repeated_question": int(repeated_question_mask.sum()),
        "distinct_specialties": int(dataframe["speciality"].nunique()),
        "specialty_counts": {
            str(name): int(count)
            for name, count in dataframe["speciality"].value_counts(
                dropna=False
            ).items()
        },
        "language_counts": {
            str(name): int(count)
            for name, count in dataframe["language"].value_counts().items()
        },
        "urgency_counts": {
            str(name): int(count)
            for name, count in dataframe["urgency"].value_counts().items()
        },
        "answer_character_count": {
            "median": int(answer_lengths.median()),
            "p90": int(answer_lengths.quantile(0.90)),
            "maximum": int(answer_lengths.max()),
        },
        "answer_word_count": {
            "median": int(answer_words.median()),
            "p90": int(answer_words.quantile(0.90)),
            "maximum": int(answer_words.max()),
        },
        "medical_validation": (
            "Les contrôles automatiques ne valident pas la justesse médicale. "
            "Une relecture professionnelle est nécessaire."
        ),
        "empty_text_fields": {
            column: int(
                dataframe[column].fillna("").astype(str).str.strip().eq("").sum()
            )
            for column in ("context_question", "question", "answer")
        },
        "replacement_character_count": int(
            dataframe.select_dtypes(include=["object", "string"])
            .fillna("")
            .astype(str)
            .apply(lambda column: column.str.count("\ufffd").sum())
            .sum()
        ),
        "original_dataset_retained": (
            DATA_PATH.with_name("medqa_fr_2000.csv").exists()
        ),
    }

    if REPORT_PATH.exists():
        preparation_report = json.loads(
            REPORT_PATH.read_text(encoding="utf-8")
        )
        report["rag_relevance_filter"] = preparation_report
    AUDIT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("===== QUALITÉ DE MEDQA-FR =====")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(
        "\nLes questions répétées ne sont pas supprimées automatiquement : "
        "elles peuvent correspondre à des contextes cliniques distincts."
    )
    print(f"\nAudit qualité sauvegardé : {AUDIT_PATH.name}")

    bpco = dataframe[
        dataframe["question"].astype(str).str.contains(
            r"BPCO|bronchopneumopathie",
            case=False,
            na=False,
        )
    ]
    print(f"\nQuestions contenant BPCO : {len(bpco)}")
    for _, row in bpco.head(5).iterrows():
        print(
            json.dumps(
                {
                    "question": row["question"],
                    "speciality": row["speciality"],
                    "answer_excerpt": str(row["answer"])[:300],
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
