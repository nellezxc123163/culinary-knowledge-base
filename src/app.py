"""Веб-интерфейс интеллектуальной базы знаний «Кулинарная книга» на Streamlit."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph import (
    NODE_CUISINE,
    NODE_DIET,
    NODE_INGREDIENT,
    build_recipe_graph,
    filter_recipes,
    get_all_values,
    get_graph_stats,
    related_recipes,
)
from src.parser import load_recipes_from_markdown
from src.rag import answer_query, is_llm_configured
from src.search import build_or_load_index

RECIPES_DIR = PROJECT_ROOT / "recipes"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"


@st.cache_resource(show_spinner="Загрузка базы знаний и индексация рецептов...")
def init_knowledge_base() -> tuple[
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    Any,
    Any,
]:
    """Загружает рецепты, строит граф знаний и инициализирует векторный индекс."""
    recipes = load_recipes_from_markdown(RECIPES_DIR)
    recipes_map = {recipe["name"]: recipe for recipe in recipes}
    graph = build_recipe_graph(recipes)
    vector_store = build_or_load_index(recipes, persist_dir=CHROMA_DIR)
    return recipes, recipes_map, graph, vector_store


def render_recipe_details(recipe: dict[str, Any]) -> None:
    """Отображает метаданные и полный текст рецепта."""
    diets_label = ", ".join(recipe["diet"]) if recipe["diet"] else "обычное меню"
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Кухня", recipe["cuisine"].capitalize())
    col2.metric("Время", f"{recipe['time_minutes']} мин")
    col3.metric("Сложность", recipe["difficulty"].capitalize())
    col4.metric("Диета", diets_label)

    st.caption(f"Ингредиенты в графе: {', '.join(recipe['ingredients'])}")
    st.markdown(recipe["content"])


def main() -> None:
    """Точка входа Streamlit-приложения."""
    st.set_page_config(
        page_title="Кулинарная ИБЗ",
        page_icon="🍳",
        layout="wide",
    )

    st.title("🍳 Интеллектуальная база знаний «Кулинарная книга»")
    st.markdown(
        "Гибридный поиск рецептов на основе **графа знаний (NetworkX)**, "
        "**векторного индекса (ChromaDB + Multilingual MiniLM)** и **RAG**."
    )

    recipes, recipes_map, graph, vector_store = init_knowledge_base()
    stats = get_graph_stats(graph)

    all_cuisines = get_all_values(graph, NODE_CUISINE)
    all_diets = get_all_values(graph, NODE_DIET)
    all_ingredients = get_all_values(graph, NODE_INGREDIENT)

    with st.sidebar:
        st.header("📊 Статистика ИБЗ")
        st.write(f"- **Рецептов:** {stats['dish']}")
        st.write(f"- **Ингредиентов:** {stats['ingredient']}")
        st.write(f"- **Кухонь:** {stats['cuisine']}")
        st.write(f"- **Диет:** {stats['diet']}")
        st.write(f"- **Узлов / рёбер в графе:** {stats['total_nodes']} / {stats['total_edges']}")

        st.divider()
        st.header("🤖 Статус LLM")
        if is_llm_configured():
            st.success("API-ключ LLM задан. Активна генерация ответов.")
        else:
            st.info(
                "API-ключ `OPENAI_API_KEY` не задан. "
                "Используется структурированная выжимка (graceful fallback)."
            )

        st.divider()
        st.header("⚙️ Ограничения для RAG")
        rag_cuisine = st.selectbox(
            "Кухня (опционально)",
            options=["Любая"] + all_cuisines,
            key="rag_cuisine",
        )
        rag_diet = st.selectbox(
            "Диета (опционально)",
            options=["Любая"] + all_diets,
            key="rag_diet",
        )
        rag_max_time = st.slider(
            "Макс. время (мин)",
            min_value=10,
            max_value=120,
            value=120,
            step=5,
            key="rag_max_time",
        )
        rag_top_k = st.slider("Количество источников", min_value=1, max_value=10, value=5)

    tab_rag, tab_graph = st.tabs(["🔎 Умный поиск и RAG", "🕸️ Поиск по графу и фильтрам"])

    with tab_rag:
        st.subheader("Задайте вопрос на естественном языке")
        example_queries = [
            "Быстрый вегетарианский ужин без глютена до 30 минут",
            "Что приготовить из курицы с чесноком и сливками?",
            "Сытный мясной суп для выходного дня",
            "Итальянская паста или ризотто на ужин",
        ]
        ex_cols = st.columns(len(example_queries))
        for idx, example in enumerate(example_queries):
            if ex_cols[idx].button(example, use_container_width=True, key=f"ex_{idx}"):
                st.session_state["rag_query_input"] = example

        query = st.text_input(
            "Ваш запрос",
            key="rag_query_input",
            placeholder="Например: что приготовить на кето-диете из авокадо или курицы?",
        )

        if st.button("Найти и ответить", type="primary") or query:
            if not query.strip():
                st.warning("Введите вопрос или выберите один из примеров выше.")
            else:
                with st.spinner("Выполняется гибридный поиск и формирование ответа..."):
                    response = answer_query(
                        query=query,
                        G=graph,
                        vector_store=vector_store,
                        top_k=rag_top_k,
                        cuisine=None if rag_cuisine == "Любая" else rag_cuisine,
                        diet=None if rag_diet == "Любая" else rag_diet,
                        max_time=None if rag_max_time >= 120 else rag_max_time,
                    )

                st.markdown("### Ответ системы")
                st.markdown(response["answer"])

                results = response["results"]
                if results:
                    st.markdown("### Найденные рецепты-источники")
                    for item in results:
                        label = (
                            f"📖 {item['name']} — {item['cuisine']}, "
                            f"{item['time_minutes']} мин (скор: {item['score']:.2f})"
                        )
                        with st.expander(label):
                            full_recipe = recipes_map.get(item["name"])
                            if full_recipe:
                                render_recipe_details(full_recipe)

                related = response["related"]
                if related:
                    st.markdown(
                        f"### Похожие блюда в графе знаний (к «{results[0]['name']}»)"
                    )
                    rel_cols = st.columns(len(related))
                    for idx, rel in enumerate(related):
                        with rel_cols[idx]:
                            st.markdown(f"**{rel['name']}**")
                            st.caption(
                                f"{rel['cuisine']} · {rel['time_minutes']} мин · "
                                f"Жаккар: {rel['score']:.2f}"
                            )
                            if rel["shared_ingredients"]:
                                st.write(
                                    f"Общие ингредиенты: {', '.join(rel['shared_ingredients'][:5])}"
                                )

    with tab_graph:
        st.subheader("Структурный поиск по графу знаний")

        fcol1, fcol2, fcol3 = st.columns(3)
        with fcol1:
            selected_ingredients = st.multiselect(
                "Ингредиенты",
                options=all_ingredients,
                placeholder="Выберите один или несколько ингредиентов",
            )
            match_mode = st.radio(
                "Режим совпадения ингредиентов",
                options=["Все выбранные", "Хотя бы один"],
                horizontal=True,
            )
        with fcol2:
            selected_diets = st.multiselect(
                "Диеты",
                options=all_diets,
                placeholder="Любая диета",
            )
            selected_cuisines = st.multiselect(
                "Кухни мира",
                options=all_cuisines,
                placeholder="Любая кухня",
            )
        with fcol3:
            max_time_filter = st.slider(
                "Максимальное время приготовления (мин)",
                min_value=10,
                max_value=120,
                value=120,
                step=5,
            )

        filtered_names = filter_recipes(
            graph,
            diet=selected_diets or None,
            cuisine=selected_cuisines or None,
            max_time=max_time_filter,
            ingredients=selected_ingredients or None,
            match_all_ingredients=(match_mode == "Все выбранные"),
        )

        st.success(f"Найдено рецептов: **{len(filtered_names)}**")

        if filtered_names:
            left_col, right_col = st.columns([1, 2])
            with left_col:
                selected_dish = st.radio(
                    "Выберите рецепт для просмотра",
                    options=filtered_names,
                )
            with right_col:
                recipe = recipes_map[selected_dish]
                render_recipe_details(recipe)

                rel_dishes = related_recipes(graph, selected_dish, top_k=4)
                if rel_dishes:
                    st.divider()
                    st.markdown("#### 🔗 Связанные блюда по графу")
                    for rel in rel_dishes:
                        shared = ", ".join(rel["shared_ingredients"]) or "общая кухня/диета"
                        st.write(
                            f"- **{rel['name']}** ({rel['cuisine']}, {rel['time_minutes']} мин, "
                            f"сходство {rel['score']:.2f}) — общее: {shared}"
                        )
        else:
            st.info(
                "По заданной комбинации фильтров блюда не найдены. "
                "Попробуйте убрать часть ингредиентов или увеличить время приготовления."
            )


if __name__ == "__main__":
    main()
