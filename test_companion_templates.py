"""
ASTERIA — Phase 2 Step 2: Shared Companion Template Catalog Tests.
Tests immutable 5-template catalog, required fields, personality seeds,
public GET /api/v1/companions/templates endpoint, no auth required,
read-only enforcement, and zero filesystem path exposure.
"""

from dataclasses import FrozenInstanceError
import json
import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "backend") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "backend"))

from backend import main as backend_main
from services import companion_templates


class TestCompanionTemplateCatalog(unittest.TestCase):
    """Tests for Phase 2 Step 2 shared predefined companion templates."""

    EXPECTED_IDS = (
        "male_friend",
        "female_friend",
        "kid_friend",
        "dog_friend",
        "cat_friend",
    )

    REQUIRED_FIELDS = (
        "template_id",
        "label",
        "category",
        "image_url",
        "default_personality",
        "description",
        "supported_animation_states",
    )

    def test_exactly_five_unique_templates_with_stable_ids(self):
        templates = companion_templates.get_companion_templates()
        self.assertEqual(len(templates), 5)
        ids = [t["template_id"] for t in templates]
        self.assertEqual(tuple(ids), self.EXPECTED_IDS)
        self.assertEqual(len(set(ids)), 5)
        self.assertEqual(companion_templates.COMPANION_TEMPLATE_IDS, self.EXPECTED_IDS)

    def test_all_required_fields_and_personality_seeds(self):
        templates = companion_templates.get_companion_templates()
        for tpl in templates:
            for field in self.REQUIRED_FIELDS:
                self.assertIn(field, tpl)
                self.assertTrue(tpl[field], f"Field '{field}' is empty for {tpl['template_id']}")
            self.assertEqual(tpl["image_url"], f"/companions/{tpl['template_id']}.png")
            for state in ("idle", "speaking", "happy", "sad", "surprised"):
                self.assertIn(state, tpl["supported_animation_states"])

        by_id = {t["template_id"]: t for t in templates}
        self.assertEqual(by_id["male_friend"]["label"], "Male Friend")
        self.assertIn("friendly", by_id["male_friend"]["default_personality"].lower())
        self.assertIn("funny", by_id["male_friend"]["default_personality"].lower())
        self.assertIn("supportive", by_id["male_friend"]["default_personality"].lower())

        self.assertEqual(by_id["female_friend"]["label"], "Female Friend")
        self.assertIn("caring", by_id["female_friend"]["default_personality"].lower())
        self.assertIn("cheerful", by_id["female_friend"]["default_personality"].lower())
        self.assertIn("empathetic", by_id["female_friend"]["default_personality"].lower())

        self.assertEqual(by_id["kid_friend"]["label"], "Kid Friend")
        self.assertIn("playful", by_id["kid_friend"]["default_personality"].lower())
        self.assertIn("curious", by_id["kid_friend"]["default_personality"].lower())
        self.assertIn("energetic", by_id["kid_friend"]["default_personality"].lower())

        self.assertEqual(by_id["dog_friend"]["label"], "Dog Friend")
        self.assertIn("loyal", by_id["dog_friend"]["default_personality"].lower())
        self.assertIn("excited", by_id["dog_friend"]["default_personality"].lower())
        self.assertIn("lovable", by_id["dog_friend"]["default_personality"].lower())

        self.assertEqual(by_id["cat_friend"]["label"], "Cat Friend")
        self.assertIn("calm", by_id["cat_friend"]["default_personality"].lower())
        self.assertIn("clever", by_id["cat_friend"]["default_personality"].lower())
        self.assertIn("mischievous", by_id["cat_friend"]["default_personality"].lower())

    def test_catalog_is_immutable(self):
        first = companion_templates.get_companion_templates()
        first[0]["label"] = "MUTATED"
        first[0]["supported_animation_states"].append("hacked")

        second = companion_templates.get_companion_templates()
        self.assertEqual(second[0]["label"], "Male Friend")
        self.assertNotIn("hacked", second[0]["supported_animation_states"])

        with self.assertRaises(FrozenInstanceError):
            companion_templates._COMPANION_TEMPLATES[0].label = "Changed"  # type: ignore[misc]

    def test_public_endpoint_returns_templates_without_auth_or_fs_paths(self):
        client = TestClient(backend_main.app)
        res = client.get("/api/v1/companions/templates")
        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        self.assertTrue(body.get("success"))
        self.assertEqual(len(body.get("templates", [])), 5)

        raw_json = json.dumps(body)
        self.assertNotIn("C:\\", raw_json)
        self.assertNotIn("backend", raw_json.lower())
        self.assertNotIn("storage", raw_json.lower())

        for tpl in body["templates"]:
            self.assertTrue(tpl["image_url"].startswith("/companions/"))
            self.assertTrue(tpl["image_url"].endswith(".png"))

        # Clients must not be able to mutate catalog
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            mut_res = client.request(method, "/api/v1/companions/templates")
            self.assertEqual(mut_res.status_code, 405)


if __name__ == "__main__":
    unittest.main(verbosity=2)
