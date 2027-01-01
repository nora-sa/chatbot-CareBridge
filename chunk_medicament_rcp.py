import json
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
INPUT_PATH = DATA_DIR / "medicament_rcp_documents.jsonl"
OUTPUT_PATH = DATA_DIR / "medicament_rcp_chunks.jsonl"


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Documents RCP absents : {INPUT_PATH}. "
            "Lancez import_medicament_rcp.py."
        )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    with INPUT_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            document = json.loads(line)
            sections = document.get("sections", {})
            if not sections:
                raise ValueError(
                    f"Sections RCP structurées absentes pour {document['cis']}."
                )
            for section_number, section in sections.items():
                section_content = (
                    f"RCP {section_number} — {section['title']} :\n"
                    f"{section['content']}"
                )
                text_chunks = text_splitter.split_text(section_content)
                for index, content in enumerate(text_chunks, start=1):
                    chunks.append({
                        "chunk_id": (
                            f"{document['cis']}_"
                            f"{section_number.replace('.', '')}_{index}"
                        ),
                        "content": content,
                        "metadata": {
                            **document["metadata"],
                            "rcp_section": section_number,
                            "rcp_section_title": section["title"],
                            "chunk_index": index,
                            "total_chunks": len(text_chunks),
                        },
                    })

    if not chunks:
        raise ValueError("Aucun passage RCP à découper.")

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(f"Passages RCP créés : {len(chunks)}")
    print(f"Fichier : {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
