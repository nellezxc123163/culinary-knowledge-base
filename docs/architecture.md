# Архитектура интеллектуальной базы знаний «Кулинарная книга»

## 1. Обзор пайплайна обработки данных

Система построена по модульной гибридной архитектуре **Graph + Vector RAG**, объединяющей детерминированный граф знаний (для точных логических ограничений и связей) и векторную базу данных (для семантического понимания запросов на естественном языке).

### Этапы пайплайна:
1. **Хранилище знаний (`recipes/*.md`)**: 35 структурированных Markdown-файлов с метаданными в формате YAML front matter и подробным описанием ингредиентов и шагов приготовления.
2. **Парсинг и валидация (`src/parser.py`)**: функция `load_recipes_from_markdown()` считывает файлы с помощью `python-frontmatter`, проверяет обязательные поля, регистр ингредиентов и корректность типов, а также рендерит HTML-представление через `markdown`.
3. **Построение графа знаний (`src/graph.py`)**: `build_recipe_graph()` формирует ориентированный граф `NetworkX` (`DiGraph`) с узлами `dish`, `ingredient`, `cuisine`, `diet` и рёбрами `contains`, `belongs_to`, `suitable_for`.
4. **Индексация и векторный поиск (`src/search.py`)**: класс `RecipeVectorStore` кодирует рецепты мультиязычной моделью `paraphrase-multilingual-MiniLM-L12-v2` (SentenceTransformers) и сохраняет индекс в персистентную директорию `./chroma_db` (ChromaDB). Для каждого рецепта вычисляется SHA-256 хеш содержимого (`content_hash`), благодаря чему повторный запуск не пересчитывает эмбеддинги неизменённых файлов.
5. **Гибридный поиск и RAG (`src/rag.py`)**:
   - `extract_query_constraints()` извлекает неявные ограничения (диета, кухня, лимит времени, упомянутые ингредиенты) из текста запроса.
   - `hybrid_search()` сужает пространство поиска с помощью графовых фильтров `filter_recipes()`, выполняет косинусный поиск в ChromaDB по допустимым кандидатам и добавляет графовый бонус за совпадение сущностей.
   - `generate_llm_response()` обращается к OpenAI-совместимому API (`openai` v1.x+ с поддержкой `OPENAI_BASE_URL` для OpenAI/OpenRouter/Ollama). При отсутствии `OPENAI_API_KEY` или сетевой ошибке срабатывает **graceful fallback** — пользователь получает структурированную выжимку из найденных рецептов.
   - Дополнительно через `related_recipes()` подбираются похожие блюда по пересечению соседей в графе.
6. **Веб-интерфейс (`src/app.py`)**: приложение на `Streamlit` с кешированием ресурсов (`@st.cache_resource`) и двумя основными режимами работы: «Умный поиск и RAG» и «Поиск по графу и фильтрам».

## 2. Диаграмма компонентов (Mermaid)

```mermaid
flowchart LR
    MD["recipes/*.md<br/>(YAML + Markdown)"] --> Parser["src/parser.py<br/>load_recipes_from_markdown()"]

    Parser --> Graph["src/graph.py<br/>NetworkX DiGraph"]
    Parser --> Search["src/search.py<br/>RecipeVectorStore"]

    Search <--> Model["SentenceTransformer<br/>paraphrase-multilingual-MiniLM-L12-v2"]
    Search <--> Chroma[("ChromaDB<br/>./chroma_db")]

    User["Пользователь<br/>(Streamlit UI)"] --> App["src/app.py"]
    App -->|Вкладка 2: фильтры| Graph
    App -->|Вкладка 1: вопрос| RAG["src/rag.py<br/>hybrid_search + answer_query"]

    RAG -->|Фильтрация и похожие блюда| Graph
    RAG -->|Семантический поиск| Search
    RAG -->|OPENAI_API_KEY задан| LLM["OpenAI-совместимый API<br/>(OpenAI / OpenRouter / Ollama)"]
    RAG -->|API-ключ отсутствует| Fallback["Graceful Fallback<br/>Структурированная выжимка"]

    LLM --> App
    Fallback --> App
```
