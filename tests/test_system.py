"""Модульные и интеграционные тесты парсера, графа знаний, векторного поиска и RAG."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.graph import (
    NODE_CUISINE,
    NODE_DIET,
    NODE_DISH,
    NODE_INGREDIENT,
    build_recipe_graph,
    filter_recipes,
    get_all_values,
    get_graph_stats,
    recipes_by_diet,
    recipes_by_ingredients,
    related_recipes,
)
from src.parser import REQUIRED_FIELDS, load_recipes_from_markdown
from src.rag import answer_query, hybrid_search
from src.search import RecipeVectorStore, build_or_load_index

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RECIPES_DIR = PROJECT_ROOT / "recipes"


@pytest.fixture(scope="module")
def recipes():
    """Загружает все 35 рецептов из директории recipes/."""
    return load_recipes_from_markdown(RECIPES_DIR)


@pytest.fixture(scope="module")
def graph(recipes):
    """Строит граф знаний NetworkX на основе загруженных рецептов."""
    return build_recipe_graph(recipes)


@pytest.fixture(scope="module")
def vector_store(tmp_path_factory, recipes):
    """Создаёт временный персистентный индекс ChromaDB для тестов."""
    chroma_dir = tmp_path_factory.mktemp("chroma_db_test")
    return build_or_load_index(recipes, persist_dir=chroma_dir)


def test_all_35_recipes_loaded_and_valid(recipes):
    assert len(recipes) == 35
    names = {r["name"] for r in recipes}
    assert "Паста карбонара" in names
    assert "Борщ" in names

    cuisines = {r["cuisine"] for r in recipes}
    assert {
        "итальянская",
        "русская",
        "азиатская",
        "грузинская",
        "французская",
        "мексиканская",
    }.issubset(cuisines)

    for recipe in recipes:
        for field in REQUIRED_FIELDS:
            assert field in recipe
        assert 10 <= recipe["time_minutes"] <= 120
        assert recipe["difficulty"] in {"лёгкая", "средняя", "сложная"}
        assert len(recipe["ingredients"]) > 0
        assert all(ing == ing.lower() for ing in recipe["ingredients"])
        assert recipe["content"]
        assert recipe["html"]


def test_parser_rejects_invalid_recipe(tmp_path):
    bad_file = tmp_path / "broken.md"
    bad_file.write_text(
        "---\nname: Тест\ncuisine: русская\ndiet: []\ntime_minutes: 15\ndifficulty: лёгкая\ningredients:\n  - Соль\n---\n# Тест\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="нижнем регистре"):
        load_recipes_from_markdown(tmp_path)


def test_graph_structure_and_stats(graph):
    stats = get_graph_stats(graph)
    assert stats[NODE_DISH] == 35
    assert stats[NODE_CUISINE] == 6
    assert {"вегетарианская", "безглютеновая", "кето"}.issubset(
        set(get_all_values(graph, NODE_DIET))
    )
    assert stats[NODE_INGREDIENT] > 30
    assert stats["total_edges"] > 150


def test_recipes_by_ingredients_all_and_any(graph):
    both = recipes_by_ingredients(graph, ["помидоры", "моцарелла"], match_all=True)
    assert "Салат Капрезе" in both
    assert "Пицца Маргарита" in both
    assert "Борщ" not in both

    any_match = recipes_by_ingredients(graph, ["авокадо", "творог"], match_all=False)
    assert "Гуакамоле" in any_match
    assert "Сырники из творога" in any_match


def test_recipes_by_diet_and_combined_filter(graph):
    veg = recipes_by_diet(graph, "вегетарианская")
    assert "Салат Капрезе" in veg
    assert "Рататуй" in veg
    assert "Паста карбонара" not in veg
    assert "Борщ" not in veg

    keto = recipes_by_diet(graph, "кето")
    assert "Чкмерули" in keto
    assert "Гуакамоле" in keto

    filtered = filter_recipes(
        graph,
        diet="вегетарианская",
        cuisine="итальянская",
        max_time=45,
    )
    assert set(filtered) == {"Салат Капрезе", "Ризотто с грибами", "Пицца Маргарита"}


def test_related_recipes(graph):
    related = related_recipes(graph, "Салат Капрезе", top_k=5)
    assert len(related) == 5
    related_names = [item["name"] for item in related]
    assert "Пицца Маргарита" in related_names or "Курица Пармиджано" in related_names
    assert all(0 < item["score"] <= 1.0 for item in related)
    assert related == sorted(
        related,
        key=lambda item: (-item["score"], -len(item["shared_ingredients"]), item["name"]),
    )


def test_vector_store_persistence_and_semantic_search(recipes, vector_store):
    assert vector_store.count() == 35

    # Повторный вызов без изменений не должен пересчитывать эмбеддинги
    stats = vector_store.index_recipes(recipes)
    assert stats["added_or_updated"] == 0
    assert stats["skipped"] == 35

    # Проверка чтения с диска новым экземпляром клиента
    reloaded = RecipeVectorStore(persist_dir=vector_store.persist_dir)
    assert reloaded.count() == 35

    borsch_hits = reloaded.search("традиционный красный суп со свёклой и говядиной", top_k=3)
    assert any(hit["name"] == "Борщ" for hit in borsch_hits)

    guac_hits = reloaded.search("мексиканская холодная закуска из авокадо и лайма", top_k=3)
    assert any(hit["name"] == "Гуакамоле" for hit in guac_hits)


def test_hybrid_search_and_rag_fallback(graph, vector_store, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    hits, applied = hybrid_search(
        query="быстрое блюдо с авокадо",
        G=graph,
        vector_store=vector_store,
        diet="вегетарианская",
        max_time=20,
        top_k=3,
    )
    assert len(hits) >= 1
    assert hits[0]["name"] == "Гуакамоле"
    assert applied["diet"] == "вегетарианская"

    rag_result = answer_query(
        query="Что приготовить с курицей и чесноком?",
        G=graph,
        vector_store=vector_store,
        top_k=4,
    )
    assert rag_result["used_llm"] is False
    assert rag_result["answer"]
    assert len(rag_result["results"]) >= 1
    assert len(rag_result["related"]) >= 1
