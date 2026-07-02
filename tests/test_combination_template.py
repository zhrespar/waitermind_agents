"""Restoran bağımsız menü kategori ve uyarlamalı senaryo testleri."""

from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.combination_template import (
    categorize_menu_items,
    get_menu_capability_report,
    resolve_combination_template,
)
from core.menu_analysis import analyze_menu
from core.menu_categories import classify_item_to_slot, user_allows_alcohol
from core.pipeline import recommend
from experiments.data_config import load_datasets, ensure_project_root


def _item(iid: int, itype: str, name: str = "Test", tags: str = "") -> dict:
    return {
        "id": iid,
        "name": name,
        "item_type": itype,
        "category": itype,
        "price": 100,
        "calories": 400,
        "protein": 20,
        "carbs": 40,
        "fat": 10,
        "stock_quantity": 10,
        "stock_status": "active",
        "allergens": "",
        "tags": tags,
    }


class MenuCategoryRegistryTests(unittest.TestCase):
    def test_appetizer_slot(self):
        item = _item(1, "appetizer", "Meze Tabağı")
        self.assertEqual(classify_item_to_slot(item), "appetizer")

    def test_alcohol_separated_from_drink(self):
        menu = [
            _item(1, "drink", "Kola"),
            _item(2, "drink", "Şarap", tags="wine-alcohol"),
        ]
        buckets = categorize_menu_items(menu)
        self.assertEqual(len(buckets["drink"]), 1)
        self.assertEqual(len(buckets["alcoholic_drink"]), 1)

    def test_alcohol_blocked_without_consent(self):
        menu = [_item(1, "main"), _item(2, "alcoholic_drink", "Bira", tags="beer")]
        user = {"alcohol_preference": "no"}
        buckets = categorize_menu_items(menu, user=user)
        self.assertEqual(buckets["alcoholic_drink"], [])
        self.assertFalse(user_allows_alcohol(user))

    def test_adaptive_meal_multi_restaurant(self):
        """Atıştırmalık + ana yemek + içecek — tatlı yok (kafe tarzı)."""
        menu = [
            _item(1, "appetizer", "Patates"),
            _item(2, "main", "Burger"),
            _item(3, "drink", "Ayran"),
        ]
        template = resolve_combination_template(menu)
        self.assertIsNotNone(template)
        assert template is not None
        self.assertIn(template.scenario, ("main_appetizer_drink", "adaptive_meal"))
        self.assertEqual(set(template.gene_slots), {"appetizer", "main", "drink"})


class CombinationTemplateTests(unittest.TestCase):
    def test_full_meal_scenario(self):
        menu = [_item(1, "main"), _item(2, "drink"), _item(3, "dessert")]
        template = resolve_combination_template(menu)
        self.assertIsNotNone(template)
        assert template is not None
        self.assertEqual(template.scenario, "full_meal")
        self.assertEqual(template.chromosome_length, 3)

    def test_main_drink_scenario(self):
        menu = [_item(1, "main"), _item(2, "drink"), _item(3, "main", "Main2")]
        template = resolve_combination_template(menu)
        self.assertIsNotNone(template)
        assert template is not None
        self.assertEqual(template.scenario, "main_drink")
        self.assertEqual(template.chromosome_length, 2)

    def test_capability_report(self):
        menu = [_item(1, "main"), _item(2, "drink")]
        report = get_menu_capability_report(menu)
        self.assertTrue(report["supports_combination"])
        self.assertIn("main", report["active_slots"])
        self.assertIn("dessert", report["inactive_slots"])


class PipelineIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ensure_project_root()
        cls.menu, cls.users, _, _ = load_datasets("synthetic")

    def test_combination_recommendation(self):
        user = self.users[0]
        result = recommend(user, self.menu)
        self.assertTrue(result.valid)
        self.assertEqual(result.mode, "combination")
        self.assertEqual(result.combination_scenario, "full_meal")

    def test_single_item_mode(self):
        user = dict(self.users[0])
        user["recommendation_mode"] = "single"
        drinks = [i for i in self.menu if i.get("item_type") in ("drink", "coffee")]
        result = recommend(user, drinks)
        self.assertTrue(result.valid)
        self.assertEqual(result.mode, "single")


if __name__ == "__main__":
    unittest.main()
