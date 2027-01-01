import unittest
from email.message import Message
from urllib.error import HTTPError
from unittest.mock import patch

import pandas as pd

from clean_medqa import clean_dataset
from import_medicament_rcp import (
    _fetch_url_bytes,
    extract_rcp_sections,
    extract_rcp_pdf_url,
    select_all_commercialized_single_ingredient_products,
    select_products,
)
from prepare_medqa_documents import build_documents
from semantic_search import _requested_rcp_sections, _search_rcp


class MedicalQualityTests(unittest.TestCase):
    def test_cleaning_preserves_same_question_in_different_contexts(self):
        dataframe = pd.DataFrame([
            {
                "context_question": " Contexte A ",
                "question": " Question répétée ",
                "answer": "Réponse A",
                "language": "fr",
                "urgency": "normal",
                "speciality": "Cardiologie",
                "article_title": "Article A",
                "entities": "entité A",
            },
            {
                "context_question": "Contexte B",
                "question": "Question répétée",
                "answer": "Réponse B",
                "language": "fr",
                "urgency": "normal",
                "speciality": "Pneumologie",
                "article_title": "Article B",
                "entities": "entité B",
            },
            {
                "context_question": "Contexte A",
                "question": "Question répétée",
                "answer": "Réponse A",
                "language": "fr",
                "urgency": "normal",
                "speciality": "Cardiologie",
                "article_title": "Article A",
                "entities": "entité A",
            },
        ])

        cleaned, removed_missing, removed_duplicates = clean_dataset(dataframe)

        self.assertEqual(len(cleaned), 2)
        self.assertEqual(removed_missing, 0)
        self.assertEqual(removed_duplicates, 1)
        self.assertEqual(cleaned["context_question"].tolist(), [
            "Contexte A",
            "Contexte B",
        ])

    def test_rag_document_filter_does_not_change_source_answer(self):
        dataframe = pd.DataFrame([{
            "context_question": "Contexte",
            "question": "Question utile",
            "answer": "Réponse détaillée et conservée.",
            "language": "fr",
            "urgency": "normal",
            "speciality": "Médecine",
            "article_title": "Article",
            "entities": "",
        }])

        documents = build_documents(
            dataframe,
            relevance_scores=[0.31],
            minimum_similarity=0.30,
        )
        excluded = build_documents(
            dataframe,
            relevance_scores=[0.29],
            minimum_similarity=0.30,
        )

        self.assertEqual(len(documents), 1)
        self.assertEqual(len(excluded), 0)
        self.assertIn("Réponse détaillée et conservée.", documents[0]["content"])
        self.assertEqual(
            documents[0]["metadata"]["clinical_validation"],
            "unverified",
        )


class OfficialRcpImportTests(unittest.TestCase):
    def test_rate_limit_retry_honors_retry_after_header(self):
        url = "https://example.test/rcp"
        rate_limit = HTTPError(
            url,
            429,
            "Too Many Requests",
            {"Retry-After": "2"},
            None,
        )

        class FakeResponse:
            headers = Message()

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return None

            def read(self):
                return b"official content"

        with (
            patch(
                "import_medicament_rcp.urlopen",
                side_effect=[rate_limit, FakeResponse()],
            ),
            patch("import_medicament_rcp.time.sleep") as sleep,
        ):
            content, charset = _fetch_url_bytes(url)

        self.assertEqual(content, b"official content")
        self.assertEqual(charset, "utf-8")
        sleep.assert_called_once_with(2.0)

    def test_long_rate_limit_wait_preserves_resumable_import(self):
        url = "https://example.test/rcp"
        rate_limit = HTTPError(
            url,
            429,
            "Too Many Requests",
            {"Retry-After": "600"},
            None,
        )

        with patch(
            "import_medicament_rcp.urlopen",
            side_effect=rate_limit,
        ):
            with self.assertRaisesRegex(RuntimeError, "600 secondes"):
                _fetch_url_bytes(url)

    def test_extracts_rcp_sections_from_pdf_style_headings(self):
        text = """
        RÉSUMÉ DES CARACTÉRISTIQUES DU PRODUIT
        4.1 Indications thérapeutiques
        Indication officielle.
        4.2 Posologie et mode d'administration
        Posologie à exclure.
        4.3 Contre-indications
        Contre-indication officielle.
        """

        sections = extract_rcp_sections(text)

        self.assertEqual(set(sections), {"4.1", "4.3"})
        self.assertNotIn("Posologie à exclure", str(sections))

    def test_finds_official_product_information_pdf_link(self):
        page_html = """
        <a href="https://www.ema.europa.eu/documents/product-information/example-product-information_fr.pdf">Vers le RCP et la notice</a>
        """

        url = extract_rcp_pdf_url(
            page_html,
            "https://base-donnees-publique.medicaments.gouv.fr/medicament/1/extrait",
        )

        self.assertEqual(
            url,
            "https://www.ema.europa.eu/documents/product-information/"
            "example-product-information_fr.pdf",
        )

    def test_extracts_only_targeted_rcp_sections(self):
        page = """
        <h2>Résumé des Caractéristiques du Produit</h2>
        <h3>4.1. Indications thérapeutiques</h3>
        <p>Indication officielle.</p>
        <h3>4.2. Posologie et mode d'administration</h3>
        <p>Information posologique à ne pas indexer.</p>
        <h3>4.3. Contre-indications</h3>
        <p>Contre-indication officielle.</p>
        <h3>4.4. Mises en garde spéciales et précautions d'emploi</h3>
        <p>Précaution officielle.</p>
        <h3>4.5. Interactions avec d'autres médicaments</h3>
        <p>Interaction officielle.</p>
        <h3>4.8. Effets indésirables</h3>
        <p>Effet indésirable officiel.</p>
        <h3>5.1. Propriétés pharmacodynamiques</h3>
        <p>Groupe pharmacothérapeutique officiel.</p>
        """

        sections = extract_rcp_sections(page)

        self.assertEqual(
            set(sections),
            {"4.1", "4.3", "4.4", "4.5", "4.8", "5.1"},
        )
        self.assertIn("Indication officielle", sections["4.1"])
        self.assertIn("Groupe pharmacothérapeutique", sections["5.1"])
        self.assertNotIn("Information posologique", str(sections))

    def test_search_respects_requested_section_and_active_ingredient(self):
        class FakeIndex:
            ntotal = 3

            def search(self, embedding, count):
                return [[0.9, 0.8, 0.7]], [[0, 1, 2]]

        chunks = [
            {
                "chunk_id": "1_48",
                "content": "RCP 4.8 Effets indésirables ibuprofène",
                "metadata": {
                    "cis": "1",
                    "rcp_section": "4.8",
                    "active_substances": ["IBUPROFÈNE"],
                },
            },
            {
                "chunk_id": "1_43",
                "content": "RCP 4.3 Contre-indications",
                "metadata": {
                    "cis": "1",
                    "rcp_section": "4.3",
                    "active_substances": ["IBUPROFÈNE"],
                },
            },
            {
                "chunk_id": "2_43",
                "content": "RCP 4.3 Contre-indications",
                "metadata": {
                    "cis": "2",
                    "rcp_section": "4.3",
                    "active_substances": ["PARACÉTAMOL"],
                },
            },
        ]

        results = _search_rcp(
            FakeIndex(),
            [[0.0]],
            chunks,
            medicine_terms={"ibuprofene"},
            requested_ingredients=[frozenset({"ibuprofene"})],
            preferred_sections={"4.3"},
            top_k=2,
            minimum_score=0.55,
        )

        self.assertEqual([result["chunk_id"] for result in results], ["1_43"])
        self.assertEqual(
            _requested_rcp_sections(
                "Quelles sont les contre-indications de l'ibuprofène ?"
            ),
            {"4.3"},
        )

    def test_comparison_retrieval_covers_each_active_ingredient(self):
        class FakeIndex:
            ntotal = 2

            def search(self, embedding, count):
                return [[0.8, 0.7]], [[0, 1]]

        chunks = [
            {
                "chunk_id": "ibuprofen",
                "content": "RCP 4.1 Indications de l'ibuprofène",
                "metadata": {
                    "cis": "1",
                    "rcp_section": "4.1",
                    "active_substances": ["IBUPROFÈNE"],
                },
            },
            {
                "chunk_id": "paracetamol",
                "content": "RCP 4.1 Indications du paracétamol",
                "metadata": {
                    "cis": "2",
                    "rcp_section": "4.1",
                    "active_substances": ["PARACÉTAMOL"],
                },
            },
        ]

        results = _search_rcp(
            FakeIndex(),
            [[0.0]],
            chunks,
            medicine_terms={"ibuprofene", "paracetamol"},
            requested_ingredients=[
                frozenset({"ibuprofene"}),
                frozenset({"paracetamol"}),
            ],
            preferred_sections=set(),
            top_k=2,
            minimum_score=0.55,
        )

        self.assertEqual(
            {result["chunk_id"] for result in results},
            {"ibuprofen", "paracetamol"},
        )

    def test_exact_ingredient_and_rcp_section_can_retrieve_long_official_text(self):
        class FakeIndex:
            ntotal = 1

            def search(self, embedding, count):
                return [[0.2]], [[0]]

        chunks = [{
            "chunk_id": "ibuprofen_43",
            "content": "Contre-indications ibuprofène",
            "metadata": {
                "cis": "1",
                "rcp_section": "4.3",
                "active_substances": ["IBUPROFÈNE"],
            },
        }]

        results = _search_rcp(
            FakeIndex(),
            [[0.0]],
            chunks,
            medicine_terms={"ibuprofene"},
            requested_ingredients=[frozenset({"ibuprofene"})],
            preferred_sections={"4.3"},
            top_k=2,
            minimum_score=0.55,
        )

        self.assertEqual([result["chunk_id"] for result in results], ["ibuprofen_43"])

    def test_named_brand_does_not_return_another_brand_of_same_ingredient(self):
        class FakeIndex:
            ntotal = 2

            def search(self, embedding, count):
                return [[0.9, 0.8]], [[0, 1]]

        chunks = [
            {
                "chunk_id": "claradol",
                "content": "Contre-indications du paracétamol.",
                "metadata": {
                    "cis": "1",
                    "name": "CLARADOL 500 mg",
                    "rcp_section": "4.3",
                    "active_substances": ["PARACÉTAMOL"],
                },
            },
            {
                "chunk_id": "dafalgan",
                "content": "Contre-indications du paracétamol.",
                "metadata": {
                    "cis": "2",
                    "name": "DAFALGAN 1000 mg",
                    "rcp_section": "4.3",
                    "active_substances": ["PARACÉTAMOL"],
                },
            },
        ]

        results = _search_rcp(
            FakeIndex(),
            [[0.0]],
            chunks,
            medicine_terms={"dafalgan", "mg", "paracetamol"},
            requested_ingredients=[frozenset({"paracetamol"})],
            preferred_sections={"4.3"},
            top_k=2,
            minimum_score=0.55,
        )

        self.assertEqual([result["chunk_id"] for result in results], ["dafalgan"])

    def test_product_selection_uses_commercial_single_ingredient_products(self):
        catalog = [
            {
                "cis": "1",
                "name": "Produit composé",
                "active_substances": ["IBUPROFENE", "CODEINE"],
                "metadata": {"commercialization_status": "Commercialisée"},
            },
            {
                "cis": "2",
                "name": "Produit arrêté",
                "active_substances": ["IBUPROFENE"],
                "metadata": {"commercialization_status": "Non commercialisée"},
            },
            {
                "cis": "3",
                "name": "Produit simple",
                "active_substances": ["IBUPROFÈNE"],
                "metadata": {"commercialization_status": "Commercialisée"},
            },
        ]

        products = select_products(catalog, "ibuprofene", limit=3)

        self.assertEqual([product["cis"] for product in products], ["3"])

    def test_full_selection_includes_all_commercial_single_ingredient_products(self):
        catalog = [
            {
                "cis": "3",
                "name": "Produit simple",
                "active_substances": ["IBUPROFÈNE"],
                "metadata": {"commercialization_status": "Commercialisée"},
            },
            {
                "cis": "2",
                "name": "Produit arrêté",
                "active_substances": ["IBUPROFÈNE"],
                "metadata": {"commercialization_status": "Non commercialisée"},
            },
            {
                "cis": "1",
                "name": "Produit composé",
                "active_substances": ["IBUPROFÈNE", "CODEINE"],
                "metadata": {"commercialization_status": "Commercialisée"},
            },
            {
                "cis": "4",
                "name": "Autre marque",
                "active_substances": ["IBUPROFÈNE"],
                "metadata": {"commercialization_status": "Commercialisée"},
            },
            {
                "cis": "5",
                "name": "Substance répétée dans la composition",
                "active_substances": ["IBUPROFÈNE", "IBUPROFENE"],
                "metadata": {"commercialization_status": "Commercialisée"},
            },
        ]

        products = select_all_commercialized_single_ingredient_products(
            catalog
        )

        self.assertEqual(
            [product["cis"] for product in products],
            ["3", "4", "5"],
        )


if __name__ == "__main__":
    unittest.main()
