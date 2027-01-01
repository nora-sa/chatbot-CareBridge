
import json
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Chemins
BASE_DIR = Path(__file__).parent
INPUT_PATH = BASE_DIR / "data" / "medqa_documents.jsonl"
OUTPUT_PATH = BASE_DIR / "data" / "medqa_chunks.jsonl"

print("===== CHUNKING MEDQADATA-FR =====")

# 1. Configurer le découpage
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150,
    separators=["\n\n", "\n", ". ", " ", ""]
)

chunks = []

# 2. Lire les documents
with open(INPUT_PATH, "r", encoding="utf-8") as file:

    for line in file:
        document = json.loads(line)

        content = document["content"]
        metadata = document["metadata"]

        # 3. Découper le contenu
        text_chunks = text_splitter.split_text(content)

        # 4. Ajouter chaque chunk
        for i, chunk_text in enumerate(text_chunks):

            chunk = {
                "chunk_id": f"{metadata['document_id']}_{i+1}",
                "content": chunk_text,
                "metadata": {
                    **metadata,
                    "chunk_index": i + 1,
                    "total_chunks": len(text_chunks)
                }
            }

            chunks.append(chunk)

# 5. Enregistrer les chunks
with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

    for chunk in chunks:
        file.write(
            json.dumps(chunk, ensure_ascii=False) + "\n"
        )

# 6. Afficher les résultats
print("\nNombre de chunks créés :", len(chunks))

print("\nExemple du premier chunk :")
print(json.dumps(chunks[0], ensure_ascii=False, indent=4))

print("\nFichier enregistré :", OUTPUT_PATH)

print("\n===== CHUNKING TERMINE =====")
