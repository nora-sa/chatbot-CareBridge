
import json

print("===== VERIFICATION BPCO DANS LE DATASET =====")

count = 0

with open("data/medqa_chunks.jsonl", "r", encoding="utf-8") as file:

    for line in file:
        chunk = json.loads(line)

        content = chunk["content"]

        if "BPCO" in content.upper() or "BRONCHOPNEUMOPATHIE" in content.upper():

            count += 1

            print("\nChunk ID :", chunk["chunk_id"])
            print("Contenu :", content[:800])
            print("-" * 60)

print("\nNombre de chunks contenant BPCO :", count)
