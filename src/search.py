"""Векторный семантический поиск рецептов на базе ChromaDB и SentenceTransformers."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_PERSIST_DIR = "./chroma_db"
DEFAULT_COLLECTION_NAME = "recipes"
DEFAULT_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

_MODEL_CACHE: dict[str, SentenceTransformer] = {}


def get_embedding_model(model_name: str = DEFAULT_MODEL_NAME) -> SentenceTransformer:
    """Возвращает кешированный экземпляр модели SentenceTransformer."""
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _MODEL_CACHE[model_name]


def recipe_to_document(recipe: dict[str, Any]) -> str:
    """Формирует текстовое представление рецепта для хранения и контекста RAG."""
    diet_str = ", ".join(recipe["diet"]) if recipe.get("diet") else "обычное"
    ingredients_str = ", ".join(recipe.get("ingredients", []))
    return (
        f"Блюдо: {recipe['name']}\n"
        f"Кухня: {recipe['cuisine']}\n"
        f"Диета: {diet_str}\n"
        f"Время приготовления: {recipe['time_minutes']} минут\n"
        f"Сложность: {recipe['difficulty']}\n"
        f"Ингредиенты: {ingredients_str}\n\n"
        f"{recipe['content']}"
    )


def _recipe_embedding_chunks(recipe: dict[str, Any]) -> list[tuple[str, float]]:
    """Разбивает рецепт на семантические фрагменты с весами для кодирования без усечения."""
    diet_str = ", ".join(recipe["diet"]) if recipe.get("diet") else "обычное меню"
    ingredients_str = ", ".join(recipe.get("ingredients", []))

    summary_chunk = (
        f"{recipe['name']}. {recipe['cuisine']} кухня. "
        f"Диета: {diet_str}. Ингредиенты: {ingredients_str}."
    )
    chunks: list[tuple[str, float]] = [(summary_chunk, 3.0)]

    clean_lines: list[str] = []
    in_ingredients_section = False
    for raw_line in recipe["content"].splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            heading = re.sub(r"^#+\s*", "", stripped).strip().lower()
            if heading == "ингредиенты":
                in_ingredients_section = True
            else:
                in_ingredients_section = False
            continue
        if in_ingredients_section:
            continue
        clean_lines.append(stripped)

    buffer = ""
    for line in clean_lines:
        candidate = f"{buffer} {line}".strip() if buffer else line
        if len(candidate) <= 320:
            buffer = candidate
        else:
            if buffer:
                chunks.append((buffer, 1.0))
            buffer = line
    if buffer:
        chunks.append((buffer, 1.0))

    return chunks


def _encode_recipe_embedding(model: SentenceTransformer, recipe: dict[str, Any]) -> list[float]:
    """Вычисляет взвешенный L2-нормализованный эмбеддинг рецепта по всем его фрагментам."""
    chunks = _recipe_embedding_chunks(recipe)
    texts = [text for text, _ in chunks]
    weights = np.array([weight for _, weight in chunks], dtype=np.float32)

    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    weighted_sum = np.sum(vectors * weights[:, None], axis=0)
    norm = float(np.linalg.norm(weighted_sum))
    if norm > 0:
        weighted_sum = weighted_sum / norm
    return weighted_sum.tolist()


def _compute_content_hash(recipe: dict[str, Any], document: str) -> str:
    """Вычисляет SHA-256 хеш содержимого и метаданных рецепта для инкрементальной индексации."""
    payload = "|".join(
        [
            "v3",
            recipe["name"],
            recipe["cuisine"],
            ",".join(recipe.get("diet", [])),
            str(recipe["time_minutes"]),
            recipe["difficulty"],
            ",".join(recipe.get("ingredients", [])),
            document,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class RecipeVectorStore:
    """Постоянное векторное хранилище рецептов на базе ChromaDB."""

    def __init__(
        self,
        persist_dir: str | Path = DEFAULT_PERSIST_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.model_name = model_name

        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )

    def count(self) -> int:
        """Возвращает количество проиндексированных рецептов в коллекции."""
        return self.collection.count()

    def index_recipes(
        self,
        recipes: list[dict[str, Any]],
        force_reindex: bool = False,
    ) -> dict[str, int]:
        """Индексирует рецепты на диск, пересчитывая эмбеддинги только при изменениях."""
        existing = self.collection.get(include=["metadatas"])
        existing_hashes: dict[str, str] = {}
        for doc_id, meta in zip(existing.get("ids", []), existing.get("metadatas", [])):
            if meta and "content_hash" in meta:
                existing_hashes[doc_id] = str(meta["content_hash"])

        current_ids = {recipe["id"] for recipe in recipes}
        stale_ids = [doc_id for doc_id in existing.get("ids", []) if doc_id not in current_ids]
        if stale_ids:
            self.collection.delete(ids=stale_ids)

        to_upsert_ids: list[str] = []
        to_upsert_docs: list[str] = []
        to_upsert_metas: list[dict[str, Any]] = []
        to_upsert_recipes: list[dict[str, Any]] = []

        for recipe in recipes:
            doc_id = recipe["id"]
            doc_text = recipe_to_document(recipe)
            content_hash = _compute_content_hash(recipe, doc_text)

            if not force_reindex and existing_hashes.get(doc_id) == content_hash:
                continue

            to_upsert_ids.append(doc_id)
            to_upsert_docs.append(doc_text)
            to_upsert_recipes.append(recipe)
            to_upsert_metas.append(
                {
                    "name": recipe["name"],
                    "cuisine": recipe["cuisine"],
                    "diet": ", ".join(recipe.get("diet", [])),
                    "time_minutes": int(recipe["time_minutes"]),
                    "difficulty": recipe["difficulty"],
                    "ingredients": ", ".join(recipe.get("ingredients", [])),
                    "file_path": recipe.get("file_path", ""),
                    "content_hash": content_hash,
                }
            )

        if to_upsert_docs:
            model = get_embedding_model(self.model_name)
            embeddings = [_encode_recipe_embedding(model, r) for r in to_upsert_recipes]
            self.collection.upsert(
                ids=to_upsert_ids,
                documents=to_upsert_docs,
                metadatas=to_upsert_metas,
                embeddings=embeddings,
            )

        return {
            "total": len(recipes),
            "added_or_updated": len(to_upsert_ids),
            "deleted": len(stale_ids),
            "skipped": len(recipes) - len(to_upsert_ids),
        }

    def search(
        self,
        query: str,
        top_k: int = 5,
        where: dict[str, Any] | None = None,
        allowed_names: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Выполняет семантический поиск по векторному индексу ChromaDB."""
        if not query or not query.strip() or top_k <= 0:
            return []

        total_docs = self.collection.count()
        if total_docs == 0:
            return []

        effective_where: dict[str, Any] | None = where
        if allowed_names is not None:
            if not allowed_names:
                return []
            name_filter: dict[str, Any] = {"name": {"$in": list(allowed_names)}}
            if where:
                effective_where = {"$and": [where, name_filter]}
            else:
                effective_where = name_filter

        n_results = min(top_k, total_docs)
        if allowed_names is not None:
            n_results = min(n_results, len(allowed_names))

        model = get_embedding_model(self.model_name)
        query_embedding = model.encode(
            [query.strip()],
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        raw = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
            where=effective_where,
            include=["documents", "metadatas", "distances"],
        )

        ids = raw.get("ids", [[]])[0]
        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        distances = raw.get("distances", [[]])[0]

        results: list[dict[str, Any]] = []
        for doc_id, doc, meta, dist in zip(ids, docs, metas, distances):
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            diet_str = (meta or {}).get("diet", "")
            ing_str = (meta or {}).get("ingredients", "")
            results.append(
                {
                    "id": doc_id,
                    "name": (meta or {}).get("name", doc_id),
                    "score": round(similarity, 4),
                    "cuisine": (meta or {}).get("cuisine", ""),
                    "diet": [d.strip() for d in diet_str.split(",") if d.strip()],
                    "time_minutes": int((meta or {}).get("time_minutes", 0)),
                    "difficulty": (meta or {}).get("difficulty", ""),
                    "ingredients": [i.strip() for i in ing_str.split(",") if i.strip()],
                    "file_path": (meta or {}).get("file_path", ""),
                    "document": doc,
                    "metadata": meta or {},
                }
            )
        return results


def build_or_load_index(
    recipes: list[dict[str, Any]],
    persist_dir: str | Path = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    model_name: str = DEFAULT_MODEL_NAME,
    force_reindex: bool = False,
) -> RecipeVectorStore:
    """Инициализирует постоянное хранилище ChromaDB и синхронизирует индекс рецептов."""
    store = RecipeVectorStore(
        persist_dir=persist_dir,
        collection_name=collection_name,
        model_name=model_name,
    )
    store.index_recipes(recipes, force_reindex=force_reindex)
    return store


def semantic_search(
    query: str,
    top_k: int = 5,
    persist_dir: str | Path = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    model_name: str = DEFAULT_MODEL_NAME,
    allowed_names: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Выполняет семантический поиск по существующему индексу ChromaDB."""
    store = RecipeVectorStore(
        persist_dir=persist_dir,
        collection_name=collection_name,
        model_name=model_name,
    )
    return store.search(query=query, top_k=top_k, allowed_names=allowed_names)
