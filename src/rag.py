"""Гибридный поиск (граф знаний + векторный индекс) и RAG-генерация ответов."""

from __future__ import annotations

import os
import re
from typing import Any, Iterable

import networkx as nx
from dotenv import load_dotenv
from openai import OpenAI

from src.graph import (
    NODE_CUISINE,
    NODE_DIET,
    NODE_INGREDIENT,
    filter_recipes,
    get_all_values,
    related_recipes,
)
from src.search import RecipeVectorStore

load_dotenv()

_DIET_PATTERNS: dict[str, str] = {
    "вегетариан": "вегетарианская",
    "без мяса": "вегетарианская",
    "постн": "вегетарианская",
    "безглютен": "безглютеновая",
    "без глютена": "безглютеновая",
    "кето": "кето",
    "низкоуглевод": "кето",
}

_CUISINE_PATTERNS: dict[str, str] = {
    "итальян": "итальянская",
    "грузин": "грузинская",
    "русск": "русская",
    "азиат": "азиатская",
    "тайск": "азиатская",
    "японск": "азиатская",
    "китайск": "азиатская",
    "француз": "французская",
    "мексикан": "мексиканская",
}


def extract_query_constraints(query: str, G: nx.DiGraph) -> dict[str, Any]:
    """Извлекает подсказки о диете, кухне, времени и ингредиентах из естественного запроса."""
    q_lower = query.lower()

    diets: list[str] = []
    available_diets = set(get_all_values(G, NODE_DIET))
    for stem, canonical in _DIET_PATTERNS.items():
        if stem in q_lower and canonical in available_diets and canonical not in diets:
            diets.append(canonical)

    cuisines: list[str] = []
    available_cuisines = set(get_all_values(G, NODE_CUISINE))
    for stem, canonical in _CUISINE_PATTERNS.items():
        if stem in q_lower and canonical in available_cuisines and canonical not in cuisines:
            cuisines.append(canonical)

    max_time: int | None = None
    time_match = re.search(
        r"(?:до|за|быстрее|меньше|не более)\s*(\d{1,3})\s*(?:мин|минут|минуты)",
        q_lower,
    )
    if time_match:
        max_time = int(time_match.group(1))
    elif any(word in q_lower for word in ("быстр", "на скорую руку")):
        max_time = 30

    mentioned_ingredients: list[str] = []
    for ing in get_all_values(G, NODE_INGREDIENT):
        stem = ing[:-1] if len(ing) > 4 else ing
        if ing in q_lower or (len(stem) >= 4 and stem in q_lower):
            mentioned_ingredients.append(ing)

    return {
        "diets": diets,
        "cuisines": cuisines,
        "max_time": max_time,
        "ingredients": mentioned_ingredients,
    }


def hybrid_search(
    query: str,
    G: nx.DiGraph,
    vector_store: RecipeVectorStore,
    top_k: int = 5,
    diet: str | Iterable[str] | None = None,
    cuisine: str | Iterable[str] | None = None,
    max_time: int | float | None = None,
    ingredients: Iterable[str] | None = None,
    match_all_ingredients: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Выполняет гибридный поиск: графовая фильтрация + векторный поиск в ChromaDB.

    Возвращает кортеж ``(results, applied_filters)``.
    """
    has_explicit_filters = any(
        [
            bool(diet),
            bool(cuisine),
            max_time is not None,
            bool(list(ingredients) if ingredients else []),
        ]
    )

    hints = extract_query_constraints(query, G)

    explicit_candidates: list[str] | None = None
    if has_explicit_filters:
        explicit_candidates = filter_recipes(
            G,
            diet=diet,
            cuisine=cuisine,
            max_time=max_time,
            ingredients=ingredients,
            match_all_ingredients=match_all_ingredients,
        )
        if not explicit_candidates:
            return [], {
                "diet": diet,
                "cuisine": cuisine,
                "max_time": max_time,
                "ingredients": list(ingredients) if ingredients else [],
                "auto_hints": hints,
            }

    # Пытаемся применить авто-ограничения из запроса, если явных фильтров нет или они совместимы
    candidate_names = explicit_candidates
    used_auto_filter = False
    if not has_explicit_filters and (hints["diets"] or hints["cuisines"] or hints["max_time"]):
        auto_candidates = filter_recipes(
            G,
            diet=hints["diets"] or None,
            cuisine=hints["cuisines"] or None,
            max_time=hints["max_time"],
        )
        if auto_candidates:
            candidate_names = auto_candidates
            used_auto_filter = True

    semantic_hits = vector_store.search(
        query=query,
        top_k=max(top_k * 2, 10),
        allowed_names=candidate_names,
    )

    hint_ingredients = set(hints["ingredients"])
    hint_diets = set(hints["diets"])
    hint_cuisines = set(hints["cuisines"])

    enriched: list[dict[str, Any]] = []
    for hit in semantic_hits:
        ing_overlap = len(hint_ingredients & set(hit.get("ingredients", [])))
        diet_match = 1 if (hint_diets and hint_diets.issubset(set(hit.get("diet", [])))) else 0
        cuisine_match = 1 if (hint_cuisines and hit.get("cuisine") in hint_cuisines) else 0

        graph_bonus = min(0.25, 0.08 * ing_overlap + 0.05 * diet_match + 0.05 * cuisine_match)
        hybrid_score = round(min(1.0, hit["score"] + graph_bonus), 4)

        item = dict(hit)
        item["semantic_score"] = hit["score"]
        item["graph_bonus"] = round(graph_bonus, 4)
        item["score"] = hybrid_score
        enriched.append(item)

    enriched.sort(key=lambda item: (-item["score"], item["time_minutes"]))
    applied = {
        "diet": diet if diet else (hints["diets"] if used_auto_filter else None),
        "cuisine": cuisine if cuisine else (hints["cuisines"] if used_auto_filter else None),
        "max_time": max_time if max_time is not None else (hints["max_time"] if used_auto_filter else None),
        "ingredients": list(ingredients) if ingredients else hints["ingredients"],
        "auto_filtered": used_auto_filter,
    }
    return enriched[:top_k], applied


def is_llm_configured() -> bool:
    """Проверяет, задан ли API-ключ LLM в переменных окружения."""
    load_dotenv(override=False)
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    return bool(api_key)


def _build_fallback_answer(
    query: str,
    results: list[dict[str, Any]],
    related: list[dict[str, Any]],
    note: str | None = None,
) -> str:
    """Формирует структурированную выжимку из найденных рецептов без обращения к внешнему LLM."""
    if not results:
        return (
            "По вашему запросу и выбранным фильтрам подходящих рецептов не найдено. "
            "Попробуйте ослабить ограничения по диете, кухне или времени приготовления."
        )

    lines: list[str] = []
    if note:
        lines.append(f"> {note}\n")

    lines.append(f"### Подобранные рецепты по запросу: «{query}»\n")
    for idx, item in enumerate(results, start=1):
        diets = ", ".join(item["diet"]) if item.get("diet") else "обычное меню"
        ingredients = ", ".join(item.get("ingredients", []))
        lines.append(
            f"**{idx}. {item['name']}** "
            f"(кухня: {item['cuisine']}, время: {item['time_minutes']} мин, "
            f"сложность: {item['difficulty']}, диета: {diets}, релевантность: {item['score']:.2f})"
        )
        lines.append(f"- *Ключевые ингредиенты:* {ingredients}")

        steps = [
            line.strip()
            for line in item.get("document", "").splitlines()
            if re.match(r"^\d+\.", line.strip())
        ]
        if steps:
            preview = " ".join(steps[:2])
            lines.append(f"- *Краткий ход приготовления:* {preview}")
        lines.append("")

    if related:
        rel_names = ", ".join(f"**{r['name']}** ({r['cuisine']}, {r['time_minutes']} мин)" for r in related)
        lines.append(f"**Похожие блюда из графа знаний:** {rel_names}")

    return "\n".join(lines).strip()


def generate_llm_response(
    query: str,
    results: list[dict[str, Any]],
    related: list[dict[str, Any]] | None = None,
) -> tuple[str, bool, str | None]:
    """Генерирует ответ с помощью OpenAI-совместимого API или выполняет graceful fallback.

    Возвращает кортеж ``(answer_text, used_llm, error_message)``.
    """
    related = related or []
    if not results:
        return _build_fallback_answer(query, results, related), False, None

    if not is_llm_configured():
        return (
            _build_fallback_answer(
                query,
                results,
                related,
                note=(
                    "API-ключ LLM (`OPENAI_API_KEY`) не задан в `.env` — "
                    "показана структурированная выжимка на основе гибридного поиска (граф + ChromaDB)."
                ),
            ),
            False,
            None,
        )

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"

    context_blocks = []
    for idx, item in enumerate(results, start=1):
        context_blocks.append(f"--- Рецепт #{idx}: {item['name']} ---\n{item['document']}")
    context_text = "\n\n".join(context_blocks)

    system_prompt = (
        "Ты — интеллектуальный кулинарный помощник базы знаний «Кулинарная книга». "
        "Отвечай на русском языке, опираясь ТОЛЬКО на предоставленные рецепты из базы знаний. "
        "Обязательно ссылайся на точные названия подходящих рецептов, указывай время приготовления, "
        "ключевые ингредиенты и краткие рекомендации по приготовлению. "
        "Если ни один рецепт не подходит под условие полностью, честно укажи это и предложи ближайшие варианты."
    )
    user_prompt = (
        f"Запрос пользователя: {query}\n\n"
        f"Найденные рецепты из базы знаний:\n{context_text}\n\n"
        "Сформируй понятный, структурированный ответ со ссылками на названия рецептов."
    )

    try:
        client = OpenAI(api_key=api_key, base_url=base_url)
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
        )
        content = (completion.choices[0].message.content or "").strip()
        if not content:
            raise ValueError("LLM вернул пустой ответ.")
        return content, True, None
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        fallback = _build_fallback_answer(
            query,
            results,
            related,
            note=(
                f"Не удалось получить ответ от LLM ({err_msg}) — "
                "показана структурированная выжимка из найденных рецептов."
            ),
        )
        return fallback, False, err_msg


def answer_query(
    query: str,
    G: nx.DiGraph,
    vector_store: RecipeVectorStore,
    top_k: int = 5,
    diet: str | Iterable[str] | None = None,
    cuisine: str | Iterable[str] | None = None,
    max_time: int | float | None = None,
    ingredients: Iterable[str] | None = None,
    match_all_ingredients: bool = True,
) -> dict[str, Any]:
    """Полный RAG-пайплайн: гибридный поиск + генерация ответа + похожие блюда из графа."""
    results, applied_filters = hybrid_search(
        query=query,
        G=G,
        vector_store=vector_store,
        top_k=top_k,
        diet=diet,
        cuisine=cuisine,
        max_time=max_time,
        ingredients=ingredients,
        match_all_ingredients=match_all_ingredients,
    )

    related: list[dict[str, Any]] = []
    if results:
        related = related_recipes(G, results[0]["name"], top_k=4)

    answer_text, used_llm, llm_error = generate_llm_response(query, results, related)
    return {
        "answer": answer_text,
        "used_llm": used_llm,
        "llm_error": llm_error,
        "results": results,
        "related": related,
        "applied_filters": applied_filters,
    }
