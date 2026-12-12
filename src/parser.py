"""Парсер и валидатор рецептов из Markdown-файлов с YAML front matter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import frontmatter
import markdown

REQUIRED_FIELDS: tuple[str, ...] = (
    "name",
    "cuisine",
    "diet",
    "time_minutes",
    "difficulty",
    "ingredients",
)

VALID_DIFFICULTIES: set[str] = {"лёгкая", "средняя", "сложная"}


def _validate_and_normalize_recipe(
    metadata: dict[str, Any],
    content: str,
    file_path: Path,
) -> dict[str, Any]:
    """Проверяет обязательные поля YAML front matter и нормализует данные рецепта."""
    missing = [field for field in REQUIRED_FIELDS if field not in metadata]
    if missing:
        raise ValueError(
            f"Файл {file_path.name}: отсутствуют обязательные поля: {', '.join(missing)}"
        )

    name = metadata["name"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Файл {file_path.name}: поле 'name' должно быть непустой строкой.")
    name = name.strip()

    cuisine = metadata["cuisine"]
    if not isinstance(cuisine, str) or not cuisine.strip():
        raise ValueError(f"Файл {file_path.name}: поле 'cuisine' должно быть непустой строкой.")
    cuisine = cuisine.strip().lower()

    diet_raw = metadata["diet"]
    if not isinstance(diet_raw, list) or not all(
        isinstance(item, str) and item.strip() for item in diet_raw
    ):
        raise ValueError(
            f"Файл {file_path.name}: поле 'diet' должно быть списком непустых строк."
        )
    diet = list(dict.fromkeys(item.strip().lower() for item in diet_raw))

    time_minutes = metadata["time_minutes"]
    if isinstance(time_minutes, bool) or not isinstance(time_minutes, int) or time_minutes <= 0:
        raise ValueError(
            f"Файл {file_path.name}: поле 'time_minutes' должно быть положительным целым числом."
        )

    difficulty = metadata["difficulty"]
    if not isinstance(difficulty, str) or difficulty.strip().lower() not in VALID_DIFFICULTIES:
        raise ValueError(
            f"Файл {file_path.name}: поле 'difficulty' должно быть одним из {sorted(VALID_DIFFICULTIES)}."
        )
    difficulty = difficulty.strip().lower()

    ingredients_raw = metadata["ingredients"]
    if (
        not isinstance(ingredients_raw, list)
        or not ingredients_raw
        or not all(isinstance(item, str) and item.strip() for item in ingredients_raw)
    ):
        raise ValueError(
            f"Файл {file_path.name}: поле 'ingredients' должно быть непустым списком строк."
        )

    normalized_ingredients: list[str] = []
    for item in ingredients_raw:
        cleaned = item.strip()
        if cleaned != cleaned.lower():
            raise ValueError(
                f"Файл {file_path.name}: ингредиент '{cleaned}' должен быть записан в нижнем регистре."
            )
        if cleaned not in normalized_ingredients:
            normalized_ingredients.append(cleaned)

    body = content.strip()
    if not body:
        raise ValueError(f"Файл {file_path.name}: тело Markdown-рецепта не может быть пустым.")

    return {
        "id": file_path.stem,
        "name": name,
        "cuisine": cuisine,
        "diet": diet,
        "time_minutes": time_minutes,
        "difficulty": difficulty,
        "ingredients": normalized_ingredients,
        "content": body,
        "html": markdown.markdown(body),
        "file_path": str(file_path),
    }


def load_recipes_from_markdown(folder_path: str | Path = "recipes") -> list[dict[str, Any]]:
    """Загружает и валидирует все Markdown-рецепты из указанной директории.

    Args:
        folder_path: Путь к папке с файлами рецептов ``*.md``.

    Returns:
        Список словарей с нормализованными данными рецептов, отсортированный по имени файла.
    """
    directory = Path(folder_path)
    if not directory.exists() or not directory.is_dir():
        raise FileNotFoundError(f"Директория рецептов не найдена: {directory}")

    md_files = sorted(directory.glob("*.md"))
    if not md_files:
        raise ValueError(f"В директории {directory} не найдено ни одного .md файла.")

    recipes: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for md_file in md_files:
        post = frontmatter.load(md_file)
        recipe = _validate_and_normalize_recipe(dict(post.metadata), post.content, md_file)
        name_key = recipe["name"].lower()
        if name_key in seen_names:
            raise ValueError(f"Обнаружен дубликат названия блюда: '{recipe['name']}'")
        seen_names.add(name_key)
        recipes.append(recipe)

    return recipes
