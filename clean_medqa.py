import re
import unicodedata
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "medqa_fr_2000.csv"
OUTPUT_PATH = BASE_DIR / "data" / "medqa_fr_clean.csv"
REQUIRED_COLUMNS = {
    "context_question",
    "question",
    "answer",
    "language",
    "urgency",
    "speciality",
    "article_title",
    "entities",
}


def normalize_text(value):
    if not isinstance(value, str):
        return value
    normalized = unicodedata.normalize("NFC", value)
    return re.sub(r"\s+", " ", normalized).strip()


def clean_dataset(dataframe):
    missing_columns = REQUIRED_COLUMNS - set(dataframe.columns)
    if missing_columns:
        raise ValueError(
            "Colonnes obligatoires absentes : "
            + ", ".join(sorted(missing_columns))
        )

    cleaned = dataframe.copy()
    for column in cleaned.columns:
        if (
            pd.api.types.is_object_dtype(cleaned[column].dtype)
            or pd.api.types.is_string_dtype(cleaned[column].dtype)
        ):
            cleaned[column] = cleaned[column].map(normalize_text)

    before_dropna = len(cleaned)
    cleaned = cleaned.dropna(subset=["question", "answer"])
    removed_missing = before_dropna - len(cleaned)
    nonempty_mask = (
        cleaned["question"].astype(str).str.len().gt(0)
        & cleaned["answer"].astype(str).str.len().gt(0)
    )
    removed_missing += int((~nonempty_mask).sum())
    cleaned = cleaned.loc[nonempty_mask]

    before_deduplication = len(cleaned)
    cleaned = cleaned.drop_duplicates(keep="first")
    removed_duplicates = before_deduplication - len(cleaned)
    return cleaned, removed_missing, removed_duplicates


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset source absent : {DATA_PATH}")

    dataframe = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    cleaned, removed_missing, removed_duplicates = clean_dataset(dataframe)
    cleaned.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    repeated_questions = int(
        cleaned["question"].duplicated(keep=False).sum()
    )
    print(f"Lignes conservées : {len(cleaned)}")
    print(f"Lignes sans question/réponse supprimées : {removed_missing}")
    print(f"Doublons contextuels supprimés : {removed_duplicates}")
    print(
        "Lignes dont la question existe dans plusieurs contextes "
        f"(conservées) : {repeated_questions}"
    )
    print(f"Dataset nettoyé : {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
