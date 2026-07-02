"""
WaiterMind Agent — İnteraktif Sunum Demosu (Flask).

Proje amacını, pipeline akışını, fuzzy skorlamayı ve deney sonuçlarını
detaylı biçimde gösterir. Çekirdek algoritma kodu değiştirilmez.

Kullanım:
    .venv/bin/python demo/app.py
    → http://127.0.0.1:5050
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

from flask import Flask, render_template, request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.combination_template import get_menu_capability_report
from core.json_safe import sanitize_for_json, sanitize_record, sanitize_scalar
from core.menu_analysis import (
    analyze_menu,
    select_combination_algorithms,
    select_recommendation_mode,
)
from core.pipeline import filter_menu, recommend, recommend_with_comparison
from core.recommendation_config import RECOMMENDATION_WEIGHTS
from experiments.data_config import ensure_project_root, load_datasets, resolve_path

ensure_project_root()

app = Flask(
    __name__,
    template_folder=os.path.join(os.path.dirname(__file__), "templates"),
    static_folder=os.path.join(os.path.dirname(__file__), "static"),
)


def safe_jsonify(payload: Any, status: int = 200):
    """NaN/Inf içermeyen, tarayıcıda parse edilebilir JSON döndür."""
    body = json.dumps(sanitize_for_json(payload), ensure_ascii=False, allow_nan=False)
    return app.response_class(body, status=status, mimetype="application/json")

# ---------------------------------------------------------------------------
# Restoran & misafir presetleri
# ---------------------------------------------------------------------------

DEMO_ALCOHOL_ITEMS: List[Dict[str, Any]] = [
    {
        "id": 9001, "name": "Ev Yapımı Kırmızı Şarap", "category": "wine",
        "item_type": "alcoholic_drink", "price": 185, "calories": 125,
        "protein": 0, "carbs": 4, "fat": 0, "stock_quantity": 24,
        "stock_status": "active", "allergens": "sulfite", "tags": "wine-alcohol",
        "preparation_time_min": 2,
    },
    {
        "id": 9002, "name": "Craft Bira", "category": "beer",
        "item_type": "alcoholic_drink", "price": 95, "calories": 180,
        "protein": 2, "carbs": 15, "fat": 0, "stock_quantity": 40,
        "stock_status": "active", "allergens": "gluten", "tags": "beer-alcohol",
        "preparation_time_min": 2,
    },
]

DEMO_APPETIZER_ITEMS: List[Dict[str, Any]] = [
    {
        "id": 8001, "name": "Trüflü Patates Kızartması", "category": "appetizer",
        "item_type": "appetizer", "price": 120, "calories": 320,
        "protein": 4, "carbs": 38, "fat": 18, "stock_quantity": 30,
        "stock_status": "active", "allergens": "", "tags": "appetizer-snack",
        "preparation_time_min": 8,
    },
    {
        "id": 8002, "name": "Çıtır Kalamar", "category": "seafood",
        "item_type": "appetizer", "price": 165, "calories": 280,
        "protein": 18, "carbs": 22, "fat": 12, "stock_quantity": 18,
        "stock_status": "active", "allergens": "gluten-seafood", "tags": "appetizer-seafood",
        "preparation_time_min": 12,
    },
]

RESTAURANT_PRESETS: Dict[str, Dict[str, Any]] = {
    "fine_dining": {
        "name": "Maison Lumière",
        "tagline": "Fine Dining",
        "type": "fine_dining",
        "description": "Atıştırmalık, ana yemek, içecek ve tatlı — genişletilmiş tam öğün senaryosu.",
        "icon": "✦",
    },
    "turkish_bistro": {
        "name": "Anadolu Sofrası",
        "tagline": "Türk Mutfağı",
        "type": "turkish_bistro",
        "description": "Gerçek demo menü verisi — ana yemek, garnitür, içecek ve tatlı.",
        "icon": "🍽",
    },
    "cafe": {
        "name": "Noir Coffee & Kitchen",
        "tagline": "Kafe · Hızlı servis",
        "type": "cafe",
        "description": "Atıştırmalık + ana yemek + içecek; tatlı kategorisi yok.",
        "icon": "☕",
    },
    "bar_lounge": {
        "name": "The Copper Bar",
        "tagline": "Bar & Lounge",
        "type": "bar_lounge",
        "description": "Ana yemek, alkolsüz ve alkollü içecek, tatlı — ayrı gen slotları.",
        "icon": "🍷",
    },
}

GUEST_PRESETS: Dict[str, Dict[str, Any]] = {
    "health_conscious": {
        "label": "Sağlık odaklı misafir",
        "user_id": "demo_guest_1",
        "age_range": "25-34",
        "activity_level": "high",
        "goal": "lose_weight",
        "calorie_mode": "yes",
        "diet_preference": "omnivore",
        "allergies": "",
        "liked_categories": "salad-chicken-seafood",
        "disliked_categories": "fried-spicy",
        "price_sensitivity": "medium",
        "recommendation_mode": "auto",
        "alcohol_preference": "no",
        "prefer_fast": False,
        "description": "Yüksek aktivite, kilo verme hedefi, kalori takibi açık.",
    },
    "vegan_guest": {
        "label": "Vegan misafir",
        "user_id": "demo_guest_2",
        "age_range": "18-24",
        "activity_level": "medium",
        "goal": "healthy_eating",
        "calorie_mode": "yes",
        "diet_preference": "vegan",
        "allergies": "",
        "liked_categories": "vegan-salad-pasta",
        "disliked_categories": "beef-chicken-seafood",
        "price_sensitivity": "high",
        "recommendation_mode": "auto",
        "alcohol_preference": "no",
        "prefer_fast": False,
        "description": "Tamamen bitkisel beslenme; fiyat hassasiyeti yüksek.",
    },
    "allergy_guest": {
        "label": "Gluten & laktoz alerjisi",
        "user_id": "demo_guest_3",
        "age_range": "35-44",
        "activity_level": "low",
        "goal": "maintain_weight",
        "calorie_mode": "yes",
        "diet_preference": "omnivore",
        "allergies": "gluten-lactose",
        "liked_categories": "seafood-rice",
        "disliked_categories": "pasta-pizza",
        "price_sensitivity": "medium",
        "recommendation_mode": "auto",
        "alcohol_preference": "no",
        "prefer_fast": False,
        "description": "Sert alerji filtresi devrede; gluten ve laktoz içeren ürünler elenir.",
    },
    "business_dinner": {
        "label": "İş yemeği — alkollü",
        "user_id": "demo_guest_4",
        "age_range": "45+",
        "activity_level": "medium",
        "goal": "maintain_weight",
        "calorie_mode": "no",
        "diet_preference": "omnivore",
        "allergies": "",
        "liked_categories": "steak-seafood-wine",
        "disliked_categories": "spicy",
        "price_sensitivity": "low",
        "recommendation_mode": "combination",
        "alcohol_preference": "yes",
        "prefer_fast": False,
        "description": "Kombinasyon modu zorunlu; alkollü içecek slotu aktif.",
    },
}

ALGO_LABELS = {
    "genetic_algorithm": "Genetik Algoritma (GA)",
    "astar": "A* Arama",
    "greedy_combination": "Greedy Kombinasyon",
    "brute_force": "Brute Force",
    "greedy_single": "Greedy",
    "hill_climbing": "Hill Climbing",
    "simulated_annealing": "Simulated Annealing",
    "tabu_search": "Tabu Search",
    "pso": "PSO",
    "bee_algorithm": "Bee Algorithm",
}

SCENARIO_CATALOG = [
    {
        "id": "full_meal",
        "label": "Tam öğün",
        "slots": ["main", "drink", "dessert"],
        "example": "Klasik restoran — ana yemek + içecek + tatlı",
    },
    {
        "id": "main_drink",
        "label": "Ana + içecek",
        "slots": ["main", "drink"],
        "example": "Lahmacun salonu — tatlı yok",
    },
    {
        "id": "main_dessert",
        "label": "Ana + tatlı",
        "slots": ["main", "dessert"],
        "example": "Tatlı odaklı akşam yemeği",
    },
    {
        "id": "main_side",
        "label": "Ana + garnitür",
        "slots": ["main", "side"],
        "example": "Çorba/garnitür ile ana yemek",
    },
]

FUZZY_RULES = [
    {
        "trigger": "Çok sayıda tercih kategorisi",
        "effect": "taste_score ağırlığı artar",
        "icon": "♥",
    },
    {
        "trigger": "Kalori modu açık",
        "effect": "calorie_score + goal_score artar",
        "icon": "⚡",
    },
    {
        "trigger": "Fiyat hassasiyeti yüksek",
        "effect": "price_score ağırlığı artar",
        "icon": "₺",
    },
    {
        "trigger": "Düşük stok seviyesi",
        "effect": "stock_score ağırlığı artar",
        "icon": "📦",
    },
    {
        "trigger": "Vegan / vejetaryen profil",
        "effect": "diet_score ağırlığı artar",
        "icon": "🌿",
    },
]

_MENU_CACHE: Dict[str, List[Dict[str, Any]]] = {}


def _load_base_menus() -> None:
    if _MENU_CACHE:
        return
    synthetic, _, _, _ = load_datasets("synthetic")
    raw, _, _, _ = load_datasets("raw")
    _MENU_CACHE["synthetic"] = [sanitize_record(i) for i in synthetic]
    _MENU_CACHE["raw"] = [sanitize_record(i) for i in raw]


def _build_menu(preset_id: str) -> List[Dict[str, Any]]:
    _load_base_menus()
    preset = RESTAURANT_PRESETS[preset_id]

    if preset["type"] == "fine_dining":
        return list(_MENU_CACHE["synthetic"]) + DEMO_APPETIZER_ITEMS

    if preset["type"] == "turkish_bistro":
        return list(_MENU_CACHE["raw"])

    if preset["type"] == "cafe":
        base = [
            i for i in _MENU_CACHE["synthetic"]
            if i.get("item_type") in ("main", "drink", "coffee", "appetizer")
        ]
        return DEMO_APPETIZER_ITEMS + base

    if preset["type"] == "bar_lounge":
        base = [
            i for i in _MENU_CACHE["synthetic"]
            if i.get("item_type") in ("main", "drink", "dessert")
        ]
        return base + DEMO_ALCOHOL_ITEMS

    return list(_MENU_CACHE["synthetic"])


def _merge_guest(data: Dict[str, Any]) -> Dict[str, Any]:
    preset_key = data.get("guest_preset", "")
    guest = data.get("guest", {})
    user = {**GUEST_PRESETS.get(preset_key, {}), **guest}
    user.setdefault("user_id", "demo_guest")
    user.setdefault("recommendation_mode", "auto")
    user.setdefault("alcohol_preference", "no")
    return user


def _serialize_item(item: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "name": sanitize_scalar(item.get("name", "?"), "name") or "?",
        "item_type": sanitize_scalar(item.get("item_type", ""), "item_type"),
        "category": sanitize_scalar(item.get("category", ""), "category"),
        "price": sanitize_scalar(item.get("price", 0), "price"),
        "calories": sanitize_scalar(item.get("calories", 0), "calories"),
        "protein": sanitize_scalar(item.get("protein", 0), "protein"),
        "carbs": sanitize_scalar(item.get("carbs", 0), "carbs"),
        "fat": sanitize_scalar(item.get("fat", 0), "fat"),
        "tags": sanitize_scalar(item.get("tags", ""), "tags"),
        "allergens": sanitize_scalar(item.get("allergens", ""), "allergens"),
    }


def _finite_number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    return math.isfinite(float(value))


def _serialize_result(result, profile) -> Dict[str, Any]:
    rec = result.recommendation
    items = []
    if isinstance(rec, list):
        items = [_serialize_item(i) for i in rec]
    elif rec:
        items = [_serialize_item(rec)]

    details = result.details or {}
    score_breakdown = {
        k: round(float(v), 3)
        for k, v in details.items()
        if k.endswith("_score") and _finite_number(v)
    }
    weights = details.get("adaptive_weights", {})
    total_price = sum(float(i.get("price", 0) or 0) for i in items)
    total_cal = sum(float(i.get("calories", 0) or 0) for i in items)

    return {
        "algorithm": result.algorithm_name,
        "algorithm_label": ALGO_LABELS.get(result.algorithm_name, result.algorithm_name),
        "mode": result.mode,
        "score": float(result.final_score) if _finite_number(result.final_score) else 0.0,
        "valid": result.valid,
        "execution_time_ms": round(result.execution_time * 1000, 1),
        "reason": result.reason_text or "",
        "items": items,
        "combination_scenario": result.combination_scenario or profile.combination_scenario,
        "scenario_label": result.combination_scenario_label or profile.combination_scenario_label_tr,
        "gene_slots": list(result.gene_slots or profile.combination_gene_slots),
        "score_breakdown": score_breakdown,
        "adaptive_weights": {
            k: round(float(v), 4) for k, v in weights.items() if _finite_number(v)
        } if weights else {},
        "total_price": total_price,
        "total_calories": total_cal,
        "menu_mode": profile.menu_mode,
        "combination_space": profile.combination_space_size,
    }


def _build_pipeline_trace(
    user: Dict[str, Any],
    menu: List[Dict[str, Any]],
    preset_id: str,
) -> List[Dict[str, Any]]:
    preset = RESTAURANT_PRESETS[preset_id]
    raw_count = len(menu)
    filtered = filter_menu(user, menu)
    filtered_count = len(filtered)
    removed = raw_count - filtered_count

    profile = analyze_menu(filtered, user=user)
    mode = select_recommendation_mode(user, profile)

    if mode == "combination":
        algos = select_combination_algorithms(profile, fast=user.get("prefer_fast", False))
        algo_reason = (
            f"Arama uzayı ~{profile.combination_space_size:,} kombinasyon. "
            f"Uygun algoritmalar: {', '.join(ALGO_LABELS.get(a, a) for a in algos)}."
        )
    else:
        algos = ["greedy_single", "hill_climbing", "pso", "tabu_search", "simulated_annealing", "bee_algorithm"]
        algo_reason = "Menü tek kategori veya kombinasyon şablonu çözülemedi — metaheuristic tek ürün modu."

    inv = {
        "appetizer": len(profile.appetizers),
        "main": len(profile.mains),
        "side": len(profile.sides),
        "drink": len(profile.drinks),
        "alcoholic_drink": len(profile.alcoholic_drinks),
        "dessert": len(profile.desserts),
    }
    active = [k for k, v in inv.items() if v > 0]

    return [
        {
            "step": 1,
            "title": "Menü Yükleme",
            "status": "done",
            "detail": f"{preset['name']} — {raw_count} ürün yüklendi.",
            "meta": preset["description"],
        },
        {
            "step": 2,
            "title": "Ön Filtreleme",
            "status": "done",
            "detail": f"{raw_count} → {filtered_count} ürün ({removed} elendi).",
            "meta": "Alerji, stok durumu ve beslenme tipi uyumsuz ürünler çıkarılır.",
        },
        {
            "step": 3,
            "title": "Menü Analizi",
            "status": "done",
            "detail": f"Aktif kategoriler: {', '.join(active) or '—'}",
            "meta": (
                f"Senaryo: {profile.combination_scenario_label_tr} · "
                f"Gen slotları: {' → '.join(profile.combination_gene_slots) or '—'}"
            ),
        },
        {
            "step": 4,
            "title": "Mod Seçimi",
            "status": "done",
            "detail": f"{'Kombinasyon' if mode == 'combination' else 'Tek ürün'} modu seçildi.",
            "meta": (
                f"Arama uzayı: ~{profile.combination_space_size:,} olasılık"
                if mode == "combination"
                else "Tek kategori menüsü veya kullanıcı tercihi"
            ),
        },
        {
            "step": 5,
            "title": "Algoritma Seçimi",
            "status": "done",
            "detail": algo_reason,
            "meta": f"Varsayılan birincil: {ALGO_LABELS.get(algos[0], algos[0]) if algos else '—'}",
        },
        {
            "step": 6,
            "title": "Fuzzy Skorlama",
            "status": "pending",
            "detail": "8 alt kriter × adaptif ağırlık → 0–100 fitness skoru.",
            "meta": "Tüm algoritmalar aynı calculate_recommendation_score() fonksiyonunu kullanır.",
        },
    ]


def _annotate_best(
    rows: List[Dict[str, Any]],
    metric: str = "avg_fitness",
) -> List[Dict[str, Any]]:
    """Sunum tabloları için yalnızca en yüksek metrikteki algoritmaya is_best işareti."""
    if not rows:
        return rows
    values = [
        float(r[metric])
        for r in rows
        if isinstance(r.get(metric), (int, float)) and math.isfinite(float(r[metric]))
    ]
    if not values:
        return [{**row, "is_best": False} for row in rows]
    best = max(values)
    return [{**row, "is_best": float(row.get(metric, float("-inf"))) == best} for row in rows]


def _load_presentation_data() -> Dict[str, Any]:
    path = resolve_path("results/presentation_report.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    return {}


def _load_ga_convergence() -> List[Dict[str, Any]]:
    path = resolve_path("results/ga_experiments/ga_convergence_history.csv")
    rows: List[Dict[str, Any]] = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row.get("user_id") != "1":
                continue
            generation = int(row["generation"])
            rows.append({
                "generation": generation,
                "best_fitness": float(row["best_fitness"]),
                "average_fitness": float(row["average_fitness"]),
                "worst_fitness": float(row.get("worst_fitness") or row["average_fitness"]),
            })

    if not rows:
        return rows

    # Eski CSV dosyaları 1..N ile başlıyordu — başlangıç popülasyonu için 0'a kaydır.
    if rows[0]["generation"] == 1:
        for row in rows:
            row["generation"] -= 1

    return rows[:41]


def _load_ga_params() -> Dict[str, Any]:
    path = resolve_path("results/ga_experiments/best_parameters.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    return {}


def _profile_summary(profile, preset_id: str) -> Dict[str, Any]:
    preset = RESTAURANT_PRESETS[preset_id]
    return {
        "restaurant_name": preset["name"],
        "menu_mode": profile.menu_mode,
        "supports_combination": profile.supports_combination,
        "scenario": profile.combination_scenario,
        "scenario_label": profile.combination_scenario_label_tr,
        "gene_slots": list(profile.combination_gene_slots),
        "space_size": profile.combination_space_size,
        "filtered_items": profile.total_items,
        "inventory": {
            "appetizer": len(profile.appetizers),
            "main": len(profile.mains),
            "side": len(profile.sides),
            "drink": len(profile.drinks),
            "alcoholic": len(profile.alcoholic_drinks),
            "dessert": len(profile.desserts),
        },
    }


def _format_rec_summary(rec) -> str:
    if isinstance(rec, list):
        return " · ".join(i.get("name", "?") for i in rec)
    if rec:
        return rec.get("name", "?")
    return "—"


@app.route("/")
def index():
    return render_template(
        "index.html",
        restaurants=RESTAURANT_PRESETS,
        guests=GUEST_PRESETS,
        scenarios=SCENARIO_CATALOG,
        fuzzy_rules=FUZZY_RULES,
        base_weights=RECOMMENDATION_WEIGHTS,
    )


@app.route("/api/project-info")
def project_info():
    presentation = _load_presentation_data()
    return safe_jsonify({
        "title": "WaiterMind Agent",
        "subtitle": "GA + Fuzzy Logic + Çok Kriterli Karar Verme ile Restoran Öneri Sistemi",
        "authors": ["Zahra Esparghami", "Nardin Fardidasl", "MohammadParsa Malek"],
        "pipeline_steps": [
            "Kullanıcı anketi",
            "Menü yükleme",
            "Ön filtreleme (alerji / stok / beslenme)",
            "Menü tipi analizi & senaryo seçimi",
            "Mod seçimi (single | combination)",
            "Algoritma seçimi (GA, A*, Greedy, …)",
            "Fuzzy adaptif skorlama",
            "Öneri + açıklama",
        ],
        "fitness_formula": presentation.get(
            "fitness_formula",
            "final_score = 100 × Σ(ağırlık_i × alt_skor_i)",
        ),
        "fuzzy_rules": FUZZY_RULES,
        "scenarios": SCENARIO_CATALOG,
        "base_weights": {
            k: {"weight": v, "name": presentation.get("fitness_weights", {}).get(k, {}).get("name", k)}
            for k, v in RECOMMENDATION_WEIGHTS.items()
        },
        "dataset": presentation.get("dataset", {}),
        "ga_params": _load_ga_params(),
    })


@app.route("/api/research-results")
def research_results():
    presentation = _load_presentation_data()
    combination = _annotate_best(presentation.get("combination_results", []))
    single = _annotate_best(presentation.get("single_item_results", []))
    return safe_jsonify({
        "combination_results": combination,
        "single_item_results": single,
        "fuzzy_rules": presentation.get("fuzzy_rules", []),
        "fitness_weights": presentation.get("fitness_weights", {}),
        "ga_convergence": _load_ga_convergence(),
        "ga_params": _load_ga_params(),
        "elapsed_seconds": presentation.get("elapsed_seconds"),
    })


@app.route("/api/menu-info/<preset_id>")
def menu_info(preset_id: str):
    if preset_id not in RESTAURANT_PRESETS:
        return safe_jsonify({"error": "Geçersiz restoran"}, 404)
    menu = _build_menu(preset_id)
    report = get_menu_capability_report(menu)
    preset = RESTAURANT_PRESETS[preset_id]
    profile = analyze_menu(menu)
    return safe_jsonify({
        "restaurant": preset,
        "item_count": len(menu),
        "capability": report,
        "scenario_label": profile.combination_scenario_label_tr,
        "gene_slots": list(profile.combination_gene_slots),
        "inventory": {
            "appetizer": len(profile.appetizers),
            "main": len(profile.mains),
            "side": len(profile.sides),
            "drink": len(profile.drinks),
            "alcoholic": len(profile.alcoholic_drinks),
            "dessert": len(profile.desserts),
        },
    })


@app.route("/api/pipeline-preview", methods=["POST"])
def pipeline_preview():
    try:
        data = request.get_json(force=True)
        preset_id = data.get("restaurant_id", "turkish_bistro")
        if preset_id not in RESTAURANT_PRESETS:
            return safe_jsonify({"error": "Geçersiz restoran"}, 400)

        user = _merge_guest(data)
        menu = _build_menu(preset_id)
        trace = _build_pipeline_trace(user, menu, preset_id)
        filtered = filter_menu(user, menu)
        profile = analyze_menu(filtered, user=user)

        return safe_jsonify({
            "pipeline": trace,
            "profile": _profile_summary(profile, preset_id),
        })
    except Exception as exc:
        print(f"[pipeline-preview] {exc}")
        return safe_jsonify({"error": "Pipeline önizlemesi hesaplanamadı.", "detail": str(exc)}, 500)


@app.route("/api/recommend", methods=["POST"])
def api_recommend():
    try:
        data = request.get_json(force=True)
        preset_id = data.get("restaurant_id", "turkish_bistro")
        compare = bool(data.get("compare", False))
        algorithm = data.get("algorithm") or None

        if preset_id not in RESTAURANT_PRESETS:
            return safe_jsonify({"error": "Geçersiz restoran"}, 400)

        menu = _build_menu(preset_id)
        user = _merge_guest(data)

        pipeline = _build_pipeline_trace(user, menu, preset_id)
        filtered = filter_menu(user, menu)
        profile = analyze_menu(filtered, user=user)

        if compare:
            best, all_results = recommend_with_comparison(user, menu)
            pipeline[-1]["status"] = "done"
            pipeline[-1]["detail"] = f"En iyi skor: {best.final_score:.1f}/100 — {ALGO_LABELS.get(best.algorithm_name, best.algorithm_name)}"
            return safe_jsonify({
                "result": _serialize_result(best, profile),
                "comparison": [
                    {
                        "algorithm": r.algorithm_name,
                        "algorithm_label": ALGO_LABELS.get(r.algorithm_name, r.algorithm_name),
                        "score": float(r.final_score) if _finite_number(r.final_score) else 0.0,
                        "time_ms": round(r.execution_time * 1000, 1),
                        "valid": r.valid,
                        "summary": _format_rec_summary(r.recommendation),
                    }
                    for r in sorted(all_results, key=lambda x: x.final_score, reverse=True)
                ],
                "profile": _profile_summary(profile, preset_id),
                "pipeline": pipeline,
            })

        result = recommend(user, menu, algorithm=algorithm)
        serialized = _serialize_result(result, profile)
        pipeline[-1]["status"] = "done"
        pipeline[-1]["detail"] = (
            f"Nihai skor: {result.final_score:.1f}/100 — "
            f"{ALGO_LABELS.get(result.algorithm_name, result.algorithm_name)}"
        )
        if serialized.get("adaptive_weights"):
            top = max(serialized["adaptive_weights"].items(), key=lambda x: x[1])
            pipeline[-1]["meta"] = f"En yüksek ağırlık: {top[0]} = {top[1]:.1%}"

        return safe_jsonify({
            "result": serialized,
            "profile": _profile_summary(profile, preset_id),
            "pipeline": pipeline,
        })
    except Exception as exc:
        print(f"[api/recommend] {exc}")
        return safe_jsonify({"error": "Öneri hesaplanırken hata oluştu.", "detail": str(exc)}, 500)


if __name__ == "__main__":
    print("\n  ═══════════════════════════════════════")
    print("  WaiterMind Agent — Sunum Demosu")
    print("  http://127.0.0.1:5050")
    print("  ═══════════════════════════════════════\n")
    app.run(host="127.0.0.1", port=5050, debug=False, threaded=True)
