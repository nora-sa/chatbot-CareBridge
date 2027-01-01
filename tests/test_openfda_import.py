import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from import_openfda_labels import (
    build_ingredient_query,
    build_openfda_document,
)
from rag import (
    _format_source_context,
    _format_sources,
    generate_chat_response,
)
from semantic_search import _search_openfda, search_medical_information


class OpenFdaImportTests(unittest.TestCase):
    def test_paracetamol_query_uses_us_acetaminophen_synonym(self):
        query = build_ingredient_query("PARACETAMOL")

        self.assertIn('openfda.generic_name:"acetaminophen"', query)
        self.assertIn('openfda.substance_name:"acetaminophen"', query)

    def test_document_keeps_provenance_and_excludes_dosage(self):
        label = {
            "set_id": "set-1",
            "id": "record-1",
            "effective_time": "20260102",
            "indications_and_usage": ["Uses for minor pain."],
            "adverse_reactions": ["May cause a rash."],
            "dosage_and_administration": ["Take two tablets every six hours."],
            "openfda": {
                "brand_name": ["Example Relief"],
                "generic_name": ["ACETAMINOPHEN"],
                "substance_name": ["ACETAMINOPHEN"],
            },
        }

        document = build_openfda_document(
            label,
            "PARACETAMOL",
            "2027-01-01T00:00:00+00:00",
        )

        self.assertEqual(
            document["metadata"]["source_type"],
            "openfda_drug_label",
        )
        self.assertEqual(
            document["metadata"]["source_jurisdiction"],
            "United States",
        )
        self.assertEqual(
            document["metadata"]["matched_bdpm_substance_tokens"],
            ["paracetamol"],
        )
        self.assertNotIn("dosage_and_administration", document["sections"])
        self.assertNotIn("six hours", document["content"])
        self.assertNotIn("api_key", document["metadata"]["source_url"])

    def test_search_requires_matching_ingredient_and_requested_label_section(self):
        class FakeIndex:
            ntotal = 2

            def search(self, embedding, count):
                return [[0.9, 0.8]], [[0, 1]]

        chunks = [
            {
                "chunk_id": "matching",
                "content": "Acetaminophen may cause a rash.",
                "metadata": {
                    "set_id": "set-1",
                    "matched_bdpm_substance_tokens": ["paracetamol"],
                    "brand_names": ["Example Relief"],
                    "label_section": "adverse_reactions",
                },
            },
            {
                "chunk_id": "other-ingredient",
                "content": "Ibuprofen may cause stomach pain.",
                "metadata": {
                    "set_id": "set-2",
                    "matched_bdpm_substance_tokens": ["ibuprofene"],
                    "brand_names": ["Other Relief"],
                    "label_section": "adverse_reactions",
                },
            },
        ]

        results = _search_openfda(
            FakeIndex(),
            [[0.0]],
            chunks,
            medicine_terms={"paracetamol"},
            requested_ingredients=[frozenset({"paracetamol"})],
            preferred_sections={"4.8"},
            top_k=2,
            minimum_score=0.55,
        )

        self.assertEqual([result["chunk_id"] for result in results], ["matching"])
        self.assertEqual(
            results[0]["metadata"]["source_type"],
            "openfda_drug_label",
        )

    def test_medical_search_uses_openfda_when_no_french_rcp_matches(self):
        class FakeModel:
            def encode(self, questions, **kwargs):
                return np.array([[1.0, 0.0]], dtype="float32")

        catalog_result = {
            "chunk_id": "123",
            "content": "PARACETAMOL",
            "metadata": {
                "active_substances": [{"name": "PARACETAMOL"}],
            },
        }
        openfda_result = {
            "chunk_id": "set-1",
            "content": "US label adverse reactions.",
            "score": 0.8,
            "metadata": {"source_type": "openfda_drug_label"},
        }
        with (
            patch("semantic_search._load_resources"),
            patch("semantic_search._model", FakeModel()),
            patch(
                "semantic_search.search_medicine_catalog",
                return_value=[catalog_result],
            ),
            patch("semantic_search._search_rcp", return_value=[]),
            patch(
                "semantic_search._search_openfda",
                return_value=[openfda_result],
            ) as search_openfda,
        ):
            results = search_medical_information(
                "Quels sont les effets secondaires du paracétamol ?"
            )

        self.assertEqual(results, [openfda_result])
        self.assertEqual(
            search_openfda.call_args.args[4],
            [frozenset({"paracetamol"})],
        )

    def test_sources_expose_openfda_jurisdiction_and_disclaimer(self):
        result = {
            "content": "Warnings from an FDA-submitted label.",
            "metadata": {
                "name": "Example Relief",
                "source_type": "openfda_drug_label",
                "source_name": "openFDA - US drug label",
                "source_url": "https://api.fda.gov/drug/label.json?search=set_id%3A1",
                "source_jurisdiction": "United States",
                "source_disclaimer": "Not verified by FDA.",
                "label_section": "warnings",
                "label_section_title": "Warnings",
                "effective_time": "20260102",
                "clinical_validation": "unverified",
            },
        }

        context = _format_source_context(result, 0)
        source = _format_sources([result])[0]

        self.assertIn("United States", context)
        self.assertIn("Not verified by FDA", context)
        self.assertEqual(source["jurisdiction"], "United States")
        self.assertEqual(source["section"], "warnings")
        self.assertEqual(source["disclaimer"], "Not verified by FDA.")
        self.assertEqual(source["updated_at"], "2026-01-02")

    def test_rag_keeps_openfda_label_provenance_in_prompt_and_sources(self):
        result = {
            "chunk_id": "set-1",
            "content": "The label lists adverse reactions.",
            "metadata": {
                "name": "Example Relief",
                "source_type": "openfda_drug_label",
                "source_name": "openFDA - US drug label",
                "source_url": "https://api.fda.gov/drug/label.json?search=set_id%3A1",
                "source_jurisdiction": "United States",
                "source_disclaimer": "Not verified by FDA.",
                "label_section": "adverse_reactions",
                "label_section_title": "Adverse reactions",
                "clinical_validation": "unverified",
            },
        }

        with (
            patch("rag.search_medical_information", return_value=[result]),
            patch("rag.client") as client,
        ):
            client.chat.completions.create.return_value.choices = [
                SimpleNamespace(
                    message=SimpleNamespace(content="Réponse concise.")
                )
            ]
            response = generate_chat_response(
                "Quels sont les effets secondaires du paracétamol ?"
            )

        prompt = client.chat.completions.create.call_args.kwargs[
            "messages"
        ][0]["content"]
        self.assertIn("États-Unis", prompt)
        self.assertEqual(response["answer"], "Réponse concise.")
        self.assertEqual(
            response["sources"][0]["source_type"],
            "openfda_drug_label",
        )
        self.assertEqual(
            response["sources"][0]["jurisdiction"],
            "United States",
        )


if __name__ == "__main__":
    unittest.main()
