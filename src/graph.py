"""Построение и запросы к графу знаний рецептов на базе NetworkX."""

from __future__ import annotations

from typing import Any, Iterable

import networkx as nx

NODE_DISH = "dish"
NODE_INGREDIENT = "ingredient"
NODE_CUISINE = "cuisine"
NODE_DIET = "diet"

REL_CONTAINS = "contains"
REL_BELONGS_TO = "belongs_to"
REL_SUITABLE_FOR = "suitable_for"


def _node_id(node_type: str, label: str) -> str:
    """Формирует уникальный идентификатор узла с учётом его типа."""
    return f"{node_type}:{label}"


def _all_dish_nodes(G: nx.DiGraph) -> list[tuple[str, dict[str, Any]]]:
    """Возвращает список кортежей (node_id, attrs) для всех узлов блюд."""
    return [
        (node_id, data)
        for node_id, data in G.nodes(data=True)
        if data.get("node_type") == NODE_DISH
    ]


def _resolve_dish_node(G: nx.DiGraph, dish_name: str) -> str | None:
    """Находит идентификатор узла блюда по названию или ID узла."""
    if dish_name in G and G.nodes[dish_name].get("node_type") == NODE_DISH:
        return dish_name

    direct_id = _node_id(NODE_DISH, dish_name.strip())
    if direct_id in G:
        return direct_id

    target = dish_name.strip().lower()
    for node_id, data in _all_dish_nodes(G):
        if data.get("label", "").lower() == target:
            return node_id
    return None


def _normalize_str_filter(value: str | Iterable[str] | None) -> list[str]:
    """Преобразует строковый фильтр или коллекцию строк в список в нижнем регистре."""
    if value is None:
        return []
    if isinstance(value, str):
        cleaned = value.strip().lower()
        return [cleaned] if cleaned else []
    result: list[str] = []
    for item in value:
        if isinstance(item, str):
            cleaned = item.strip().lower()
            if cleaned and cleaned not in result:
                result.append(cleaned)
    return result


def build_recipe_graph(recipes: list[dict[str, Any]]) -> nx.DiGraph:
    """Строит ориентированный граф знаний из списка нормализованных рецептов.

    Узлы: ``dish``, ``ingredient``, ``cuisine``, ``diet``.
    Рёбра: ``contains``, ``belongs_to``, ``suitable_for``.
    """
    G = nx.DiGraph()

    for recipe in recipes:
        dish_name = recipe["name"]
        dish_id = _node_id(NODE_DISH, dish_name)
        G.add_node(
            dish_id,
            node_type=NODE_DISH,
            type=NODE_DISH,
            label=dish_name,
            recipe_id=recipe.get("id", ""),
            cuisine=recipe["cuisine"],
            diet=list(recipe["diet"]),
            time_minutes=recipe["time_minutes"],
            difficulty=recipe["difficulty"],
            ingredients=list(recipe["ingredients"]),
            file_path=recipe.get("file_path", ""),
        )

        cuisine = recipe["cuisine"].strip().lower()
        cuisine_id = _node_id(NODE_CUISINE, cuisine)
        if cuisine_id not in G:
            G.add_node(cuisine_id, node_type=NODE_CUISINE, type=NODE_CUISINE, label=cuisine)
        G.add_edge(dish_id, cuisine_id, relation=REL_BELONGS_TO)

        for diet in recipe["diet"]:
            diet_norm = diet.strip().lower()
            diet_id = _node_id(NODE_DIET, diet_norm)
            if diet_id not in G:
                G.add_node(diet_id, node_type=NODE_DIET, type=NODE_DIET, label=diet_norm)
            G.add_edge(dish_id, diet_id, relation=REL_SUITABLE_FOR)

        for ingredient in recipe["ingredients"]:
            ing_norm = ingredient.strip().lower()
            ing_id = _node_id(NODE_INGREDIENT, ing_norm)
            if ing_id not in G:
                G.add_node(
                    ing_id, node_type=NODE_INGREDIENT, type=NODE_INGREDIENT, label=ing_norm
                )
            G.add_edge(dish_id, ing_id, relation=REL_CONTAINS)

    return G


def get_all_values(G: nx.DiGraph, node_type: str) -> list[str]:
    """Возвращает отсортированный список меток узлов заданного типа."""
    return sorted(
        data["label"]
        for _, data in G.nodes(data=True)
        if data.get("node_type") == node_type
    )


def get_graph_stats(G: nx.DiGraph) -> dict[str, int]:
    """Возвращает сводную статистику по узлам и рёбрам графа знаний."""
    counts = {NODE_DISH: 0, NODE_INGREDIENT: 0, NODE_CUISINE: 0, NODE_DIET: 0}
    for _, data in G.nodes(data=True):
        ntype = data.get("node_type")
        if ntype in counts:
            counts[ntype] += 1
    counts["total_nodes"] = G.number_of_nodes()
    counts["total_edges"] = G.number_of_edges()
    return counts


def recipes_by_ingredients(
    G: nx.DiGraph,
    ingredients_list: Iterable[str],
    match_all: bool = True,
) -> list[str]:
    """Ищет блюда, содержащие ВСЕ (``match_all=True``) или ХОТЯ БЫ ОДИН (``match_all=False``) ингредиент.

    Args:
        G: Граф знаний рецептов.
        ingredients_list: Список названий ингредиентов.
        match_all: Если ``True``, требуются все указанные ингредиенты; иначе достаточно хотя бы одного.

    Returns:
        Список названий подходящих блюд.
    """
    requested = _normalize_str_filter(ingredients_list)
    if not requested:
        return []

    requested_nodes = {_node_id(NODE_INGREDIENT, ing) for ing in requested}

    if match_all:
        if any(node not in G for node in requested_nodes):
            return []
        matching = []
        for dish_id, data in _all_dish_nodes(G):
            dish_ingredients = {
                target
                for target in G.successors(dish_id)
                if G.edges[dish_id, target].get("relation") == REL_CONTAINS
            }
            if requested_nodes.issubset(dish_ingredients):
                matching.append(data["label"])
        return sorted(matching)

    scored: list[tuple[int, str]] = []
    for dish_id, data in _all_dish_nodes(G):
        dish_ingredients = {
            target
            for target in G.successors(dish_id)
            if G.edges[dish_id, target].get("relation") == REL_CONTAINS
        }
        overlap = len(requested_nodes & dish_ingredients)
        if overlap > 0:
            scored.append((overlap, data["label"]))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [name for _, name in scored]


def recipes_by_diet(G: nx.DiGraph, diet: str) -> list[str]:
    """Возвращает отсортированный список блюд, подходящих для указанной диеты."""
    diet_norm = diet.strip().lower()
    diet_id = _node_id(NODE_DIET, diet_norm)
    if diet_id not in G:
        return []

    dishes = [
        G.nodes[pred]["label"]
        for pred in G.predecessors(diet_id)
        if G.nodes[pred].get("node_type") == NODE_DISH
        and G.edges[pred, diet_id].get("relation") == REL_SUITABLE_FOR
    ]
    return sorted(dishes)


def filter_recipes(
    G: nx.DiGraph,
    diet: str | Iterable[str] | None = None,
    cuisine: str | Iterable[str] | None = None,
    max_time: int | float | None = None,
    ingredients: Iterable[str] | None = None,
    match_all_ingredients: bool = True,
) -> list[str]:
    """Фильтрует блюда в графе знаний по диете, кухне, максимальному времени и ингредиентам."""
    diet_filters = _normalize_str_filter(diet)
    cuisine_filters = set(_normalize_str_filter(cuisine))
    ingredient_filters = _normalize_str_filter(ingredients)

    allowed_by_ingredients: set[str] | None = None
    if ingredient_filters:
        allowed_by_ingredients = set(
            recipes_by_ingredients(G, ingredient_filters, match_all=match_all_ingredients)
        )
        if not allowed_by_ingredients:
            return []

    matched: list[str] = []
    for dish_id, data in _all_dish_nodes(G):
        dish_name = data["label"]

        if allowed_by_ingredients is not None and dish_name not in allowed_by_ingredients:
            continue

        if max_time is not None and data.get("time_minutes", 0) > max_time:
            continue

        if cuisine_filters:
            dish_cuisines = {
                G.nodes[target]["label"]
                for target in G.successors(dish_id)
                if G.edges[dish_id, target].get("relation") == REL_BELONGS_TO
            }
            if not (dish_cuisines & cuisine_filters):
                continue

        if diet_filters:
            dish_diets = {
                G.nodes[target]["label"]
                for target in G.successors(dish_id)
                if G.edges[dish_id, target].get("relation") == REL_SUITABLE_FOR
            }
            if not set(diet_filters).issubset(dish_diets):
                continue

        matched.append(dish_name)

    return sorted(matched)


def related_recipes(
    G: nx.DiGraph,
    dish_name: str,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Находит похожие блюда по пересечению соседних узлов в графе (ингредиенты, кухня, диета).

    Ранжирование выполняется по коэффициенту Жаккара множества соседей узла блюда.
    """
    if top_k <= 0:
        return []

    source_id = _resolve_dish_node(G, dish_name)
    if source_id is None:
        return []

    source_neighbors = set(G.successors(source_id))
    if not source_neighbors:
        return []

    candidates: list[dict[str, Any]] = []
    for target_id, data in _all_dish_nodes(G):
        if target_id == source_id:
            continue

        target_neighbors = set(G.successors(target_id))
        union = source_neighbors | target_neighbors
        if not union:
            continue

        intersection = source_neighbors & target_neighbors
        if not intersection:
            continue

        jaccard = len(intersection) / len(union)
        shared_ingredients = sorted(
            G.nodes[n]["label"]
            for n in intersection
            if G.nodes[n].get("node_type") == NODE_INGREDIENT
        )
        shared_diets = sorted(
            G.nodes[n]["label"]
            for n in intersection
            if G.nodes[n].get("node_type") == NODE_DIET
        )
        same_cuisine = any(
            G.nodes[n].get("node_type") == NODE_CUISINE for n in intersection
        )

        candidates.append(
            {
                "name": data["label"],
                "score": round(jaccard, 4),
                "shared_ingredients": shared_ingredients,
                "shared_diets": shared_diets,
                "same_cuisine": same_cuisine,
                "cuisine": data.get("cuisine", ""),
                "time_minutes": data.get("time_minutes", 0),
                "shared_count": len(intersection),
            }
        )

    candidates.sort(
        key=lambda item: (-item["score"], -len(item["shared_ingredients"]), item["name"])
    )
    return candidates[:top_k]
