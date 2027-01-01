import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import semantic_search
from language_support import detect_language
from medicine_catalog import (
    asks_for_medicine_guidance,
    is_bare_health_statement,
    load_medicine_catalog,
    search_medicine_catalog,
)
from rag import (
    _format_source_context,
    generate_answer,
    generate_chat_response,
    is_potential_emergency,
)


class MedicineCatalogTests(unittest.TestCase):
    def setUp(self):
        self.catalog = [
            {
                "cis": "123",
                "name": "PARACETAMOL 500 mg",
                "active_substances": ["PARACETAMOL"],
                "content": "Médicament : PARACETAMOL 500 mg\nSubstance active : PARACETAMOL",
                "metadata": {
                    "name": "PARACETAMOL 500 mg",
                    "commercialization_status": "Commercialisée",
                    "active_substances": [{"name": "PARACETAMOL"}],
                },
            },
            {
                "cis": "456",
                "name": "IBUPROFENE 200 mg",
                "active_substances": ["IBUPROFENE"],
                "content": "Médicament : IBUPROFENE 200 mg",
                "metadata": {
                    "name": "IBUPROFENE 200 mg",
                    "commercialization_status": "Commercialisée",
                    "active_substances": [{"name": "IBUPROFENE"}],
                },
            },
            {
                "cis": "789",
                "name": "PARACETAMOL/CODEINE 500 mg/30 mg",
                "active_substances": ["PARACETAMOL", "CODEINE"],
                "content": "Médicament : PARACETAMOL/CODEINE",
                "metadata": {
                    "name": "PARACETAMOL/CODEINE",
                    "commercialization_status": "Commercialisée",
                    "active_substances": [
                        {"name": "PARACETAMOL"},
                        {"name": "CODEINE"},
                    ],
                },
            },
        ]

    def test_brand_alias_matches_active_ingredient(self):
        results = search_medicine_catalog(
            "Quel est le rôle du Panadol ?", self.catalog
        )

        self.assertEqual(
            [result["chunk_id"] for result in results],
            ["123"],
        )
        self.assertEqual(
            results[0]["metadata"]["source_type"],
            "medication_catalog",
        )
        self.assertTrue(results[0]["metadata"]["single_active_substance"])

    def test_duplicate_composition_rows_do_not_make_single_ingredient_a_combo(self):
        catalog = [{
            "cis": "789",
            "name": "PARACETAMOL",
            "active_substances": ["PARACETAMOL", "PARACÉTAMOL"],
            "metadata": {
                "active_substances": [
                    {"name": "PARACETAMOL"},
                    {"name": "PARACÉTAMOL"},
                ],
            },
        }]

        results = search_medicine_catalog("paracetamol", catalog)

        self.assertEqual([result["chunk_id"] for result in results], ["789"])
        self.assertTrue(results[0]["metadata"]["single_active_substance"])

    def test_unrelated_medicine_is_not_returned(self):
        results = search_medicine_catalog("Panadol", self.catalog)

        self.assertEqual(
            results[0]["chunk_id"],
            "123",
        )

    def test_arabic_medicine_name_matches_official_catalogue_record(self):
        results = search_medicine_catalog(
            "شنو يعمل الباراسيتامول؟", self.catalog
        )

        self.assertEqual([result["chunk_id"] for result in results], ["123"])

    def test_real_bdpm_catalogue_loads(self):
        catalogue_path = (
            Path(__file__).resolve().parents[1]
            / "data"
            / "medicaments_fr.jsonl"
        )

        catalogue = load_medicine_catalog(catalogue_path)

        self.assertEqual(len(catalogue), 15845)
        self.assertEqual(catalogue[0]["cis"], "61266250")

    def test_disease_question_does_not_match_drug_names(self):
        results = search_medicine_catalog(
            "prise en charge hypertension", self.catalog
        )

        self.assertEqual(results, [])

    def test_french_elision_does_not_match_every_product(self):
        results = search_medicine_catalog(
            "Quels sont les effets secondaires d'ibuprofène ?",
            self.catalog,
        )

        self.assertEqual([result["chunk_id"] for result in results], ["456"])

    def test_bare_health_statement_requests_clarification(self):
        answer = generate_answer("j'ai une hypertension")

        self.assertIn("Que souhaitez-vous savoir précisément", answer)
        self.assertFalse(is_bare_health_statement("j'ai une hypertension, que faire ?"))

    def test_bare_health_statement_is_detected_in_tunisian_arabizi_and_arabic(self):
        self.assertTrue(is_bare_health_statement("3andi diabète"))
        self.assertTrue(is_bare_health_statement("عندي السكري"))

    def test_automatic_language_detection_recognizes_tunisian_inputs(self):
        self.assertEqual(detect_language("Aslema!"), "tn")
        self.assertEqual(detect_language("Chnouma a3radh el diabète ?"), "tn")
        self.assertEqual(detect_language("5dhit dawa w n7ess b 9al9"), "tn")
        self.assertEqual(detect_language("شنوة أعراض السكري؟"), "tn")
        self.assertEqual(detect_language("Quels sont les symptômes ?"), "fr")

    def test_emergency_detection_recognizes_tunisian_inputs(self):
        self.assertTrue(
            is_potential_emergency("Ma najemch netnaffas, 3andi s3ouba.")
        )
        self.assertTrue(
            is_potential_emergency("عندي صعوبة في التنفس")
        )
        self.assertTrue(
            is_potential_emergency("ما نجمش نتنفس")
        )
        self.assertFalse(
            is_potential_emergency("Quels sont les signes d'un AVC ?")
        )

    def test_arabic_tunisian_breathing_emergency_is_routed_before_retrieval(self):
        with patch("rag.search_medical_information") as search:
            response = generate_chat_response("ما نجمش نتنفس")

        self.assertEqual(response["language"], "tn")
        self.assertIn("حالة استعجالية", response["answer"])
        self.assertEqual(response["sources"], [])
        search.assert_not_called()

    def test_tunisian_response_includes_language_and_sources(self):
        with patch(
            "rag.search_medical_information",
            return_value=[{
                "metadata": {
                    "source_type": "medication_catalog",
                    "source_name": "BDPM",
                    "source_url": "https://example.test/medicine",
                    "name": "PARACETAMOL 500 mg",
                    "active_substances": [{"name": "PARACETAMOL"}],
                },
                "content": "Médicament identifié.",
            }],
        ):
            response = generate_chat_response(
                "Chnoua ya3mel paracetamol ?", "auto"
            )

        self.assertEqual(response["language"], "tn")
        self.assertIn("Ma l9itech", response["answer"])
        self.assertEqual(response["sources"][0]["source_name"], "BDPM")

    def test_generated_answer_prompt_matches_detected_tunisian_script(self):
        result = {
            "metadata": {
                "source_type": "medqa",
                "source_name": "MedQAData-FR (non validé cliniquement)",
                "clinical_validation": "unverified",
            },
            "content": "Informations générales non validées cliniquement.",
        }
        with (
            patch("rag.search_medical_information", return_value=[result]),
            patch("rag.client") as client,
        ):
            client.chat.completions.create.return_value.choices[0].message.content = (
                "El corpus ma fihch ma3louma kefya."
            )
            response = generate_chat_response(
                "Chnouma a3radh el diabète ?"
            )

        self.assertEqual(response["language"], "tn")
        self.assertEqual(response["answer"], "El corpus ma fihch ma3louma kefya.")
        prompt = client.chat.completions.create.call_args.kwargs["messages"][0]["content"]
        self.assertIn("derja tounsiya naturelle, en Arabizi latin", prompt)

    def test_auto_arabic_greeting_responds_in_tunisian_arabic(self):
        response = generate_chat_response("سلام")

        self.assertEqual(response["language"], "tn")
        self.assertIn("عسلامة", response["answer"])

    def test_common_french_greeting_typos_bypass_medical_search(self):
        for greeting in ("cc", "cc bonjonr", "bonjonr"):
            with self.subTest(greeting=greeting):
                with patch("rag.search_medical_information") as search:
                    response = generate_chat_response(greeting)

                self.assertEqual(response["language"], "fr")
                self.assertIn("Bonjour !", response["answer"])
                self.assertEqual(response["sources"], [])
                search.assert_not_called()

    def test_explicit_tunisian_greeting_returns_tunisian_response(self):
        for greeting in ("salut en Tunisie", "salut en tunisien", "aslema"):
            with self.subTest(greeting=greeting):
                with patch("rag.search_medical_information") as search:
                    response = generate_chat_response(greeting)

                self.assertEqual(response["language"], "tn")
                self.assertIn("CareBridge", response["answer"])
                self.assertEqual(response["sources"], [])
                search.assert_not_called()

    def test_unnamed_medicine_question_requests_the_product_name(self):
        with patch("rag.search_medical_information", return_value=[{
            "metadata": {"source_type": "medqa"},
            "content": "Un passage général.",
        }]):
            response = generate_chat_response(
                "El dawa hedha 3andou effets secondaires ?", "auto"
            )

        self.assertEqual(response["language"], "tn")
        self.assertIn("Chnoua esm el dawa", response["answer"])
        self.assertEqual(response["sources"], [])

    def test_questions_about_interactions_are_medicine_guidance(self):
        self.assertTrue(
            asks_for_medicine_guidance(
                "Quelles interactions avec le paracétamol ?"
            )
        )

    def test_urgent_symptom_is_routed_before_retrieval(self):
        with patch("rag.search_medical_information") as search:
            answer = generate_answer("J'ai du mal à respirer")

        self.assertIn("appelez le 15 ou le 112", answer)
        search.assert_not_called()

    def test_possible_overdose_is_routed_as_an_emergency(self):
        with patch("rag.search_medical_information") as search:
            answer = generate_answer("J'ai pris trop de comprimés")

        self.assertIn("appelez le 15 ou le 112", answer)
        search.assert_not_called()

    def test_personal_dosage_question_is_never_sent_to_the_llm(self):
        rcp_result = {
            "metadata": {
                "source_type": "medication_rcp",
                "rcp_section": "4.1",
            },
        }
        with patch(
            "rag.search_medical_information",
            return_value=[rcp_result],
        ), patch("rag.client") as client:
            answer = generate_answer(
                "Quelle posologie pour l'ibuprofène ?"
            )

        self.assertIn("Je ne peux pas déterminer", answer)
        client.chat.completions.create.assert_not_called()

    def test_rag_source_context_keeps_product_and_section_provenance(self):
        context = _format_source_context(
            {
                "metadata": {
                    "source_name": "BDPM — RCP",
                    "name": "ADVIL 200 mg",
                    "active_substances": ["IBUPROFÈNE"],
                    "rcp_section": "4.8",
                    "rcp_section_title": "Effets indésirables",
                    "source_url": "https://example.test/rcp",
                },
                "content": "Passage officiel.",
            },
            0,
        )

        self.assertIn("ADVIL 200 mg", context)
        self.assertIn("rubrique 4.8 Effets indésirables", context)
        self.assertIn("https://example.test/rcp", context)

    def test_medicine_guidance_abstains_without_rcp_evidence(self):
        catalog_result = {
            "metadata": {
                "source_type": "medication_catalog",
            },
        }
        with patch(
            "rag.search_medical_information",
            return_value=[catalog_result],
        ):
            answer = generate_answer(
                "Quelles sont les contre-indications de l'ibuprofène ?"
            )

        self.assertIn("Je n'ai pas trouvé de rubrique officielle", answer)

    def test_catalog_search_tokens_are_cached(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "medicaments.jsonl"
            path.write_text(
                json.dumps(self.catalog[0], ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            catalog = load_medicine_catalog(path)

        self.assertIn("paracetamol", catalog[0]["_search_tokens"])
        self.assertEqual(
            search_medicine_catalog("paracetamol", catalog)[0]["chunk_id"],
            "123",
        )

    def test_catalog_loader_reports_invalid_json_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.jsonl"
            path.write_text('P{"cis":"1"}\n', encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "ligne 1"):
                load_medicine_catalog(path)

    def test_search_embeds_original_arabic_question(self):
        class FakeModel:
            def __init__(self):
                self.texts = None

            def encode(self, texts, **kwargs):
                self.texts = texts
                return np.asarray([[1.0, 0.0]], dtype=np.float32)

        class FakeIndex:
            ntotal = 1

            def search(self, embedding, count):
                return np.asarray([[0.8]], dtype=np.float32), np.asarray([[0]])

        model = FakeModel()
        chunk = {
            "chunk_id": "diabetes_1",
            "content": "Informations générales sur le diabète.",
            "metadata": {"source_name": "MedQA"},
        }
        with (
            patch.object(semantic_search, "_load_resources"),
            patch.object(semantic_search, "_model", model),
            patch.object(semantic_search, "_index", FakeIndex()),
            patch.object(semantic_search, "_chunks", [chunk]),
            patch.object(semantic_search, "_medicines", []),
            patch.object(semantic_search, "_rcp_index", None),
            patch.object(semantic_search, "_rcp_chunks", None),
        ):
            results = semantic_search.search_medical_information(
                "شنو أعراض السكري؟"
            )

        self.assertEqual(model.texts, ["شنو أعراض السكري؟"])
        self.assertEqual(results[0]["chunk_id"], "diabetes_1")


if __name__ == "__main__":
    unittest.main()
