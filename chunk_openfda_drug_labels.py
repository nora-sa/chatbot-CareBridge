import json
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
INPUT_PATH = DATA_DIR / "openfda_drug_label_documents.jsonl"
OUTPUT_PATH = DATA_DIR / "openfda_drug_label_chunks.jsonl"


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Documents openFDA absents : {INPUT_PATH}. "
            "Lancez import_openfda_labels.py."
        )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    with INPUT_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                document = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"JSON invalide dans {INPUT_PATH.name}, "
                    f"ligne {line_number}."
                ) from error
            sections = document.get("sections", {})
            if not sections:
                raise ValueError(
                    f"Sections openFDA absentes pour "
                    f"{document.get('document_id', line_number)}."
                )
            for section_name, section in sections.items():
                section_content = (
                    f"{section['title']}:\n{section['content']}"
                )
                text_chunks = text_splitter.split_text(section_content)
                for index, content in enumerate(text_chunks, start=1):
                    chunks.append({
                        "chunk_id": (
                            f"{document['document_id']}_"
                            f"{section_name}_{index}"
                        ),
                        "content": content,
                        "metadata": {
                            **document["metadata"],
                            "label_section": section_name,
                            "label_section_title": section["title"],
                            "chunk_index": index,
                            "total_chunks": len(text_chunks),
                        },
                    })

    if not chunks:
        raise ValueError("Aucun passage openFDA à découper.")

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(f"Passages openFDA créés : {len(chunks)}")
    print(f"Fichier : {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
