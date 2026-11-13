import os
from pathlib import Path

import httpx
import flet as ft
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from openai import OpenAI

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = str(BASE_DIR / "game-ai-dialogues.csv")
COLLECTION = "game_ai_dialogues"
TEXT_COLUMNS = ["situation", "npc_reaction"]
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://10.10.61.96:10000/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.6-35b-a3b")


def load_api_key() -> str:
    key = os.getenv("LLM_API_KEY")
    if not key:
        raise RuntimeError(
            "Не найден API-ключ. Установите переменную окружения LLM_API_KEY."
        )
    return key


SYSTEM_PROMPT = (
    "Ты — игровой помощник, который объясняет игровые ситуации и реакции NPC. "
    "Отвечай на вопрос пользователя, опираясь ТОЛЬКО на приведённый ниже контекст. "
    "Если в контексте нет ответа — честно скажи об этом. "
    "Ссылайся на источники в формате [id]. "
    "Отвечай кратко, по делу, на русском языке."
)

_resources = None


def get_resources():
    """Инициализация датасета, эмбеддера и in-memory Qdrant (как в ЛР 6)."""
    global _resources
    if _resources is not None:
        return _resources

    dataset = load_dataset("csv", data_files=DATASET_PATH, split="train[0:100]")
    model = SentenceTransformer(MODEL_NAME)
    vector_size = model.get_embedding_dimension()

    client = QdrantClient(":memory:")
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config={
            col: VectorParams(size=vector_size, distance=Distance.COSINE)
            for col in TEXT_COLUMNS
        },
    )

    embeddings = {
        col: model.encode(dataset[col], show_progress_bar=False)
        for col in TEXT_COLUMNS
    }

    points = [
        PointStruct(
            id=i,
            vector={col: embeddings[col][i].tolist() for col in TEXT_COLUMNS},
            payload={
                "id": i,
                "situation": row["situation"],
                "npc_reaction": row["npc_reaction"],
            },
        )
        for i, row in enumerate(dataset)
    ]
    client.upload_points(collection_name=COLLECTION, points=points)

    _resources = (dataset, model, client)
    return _resources


def build_context(hits) -> str:
    parts = []
    for h in hits:
        p = h.payload
        parts.append(
            f"[{p['id']}] Ситуация: {p['situation']}\n"
            f"Реакция NPC: {p['npc_reaction']}"
        )
    return "\n\n".join(parts)


def rag_answer(model, qdrant, llm, question, history, top_k=5, column="situation"):
    """Полный RAG-цикл: поиск → контекст → LLM."""
    qvec = model.encode(question).tolist()
    hits = qdrant.query_points(
        collection_name=COLLECTION,
        query=qvec,
        using=column,
        limit=top_k,
        with_payload=True,
    ).points

    if not hits:
        return "В базе не нашлось релевантных ситуаций, поэтому ответить не могу.", []

    context = build_context(hits)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history[-6:])  # последние ~3 обмена для связности
    messages.append(
        {
            "role": "user",
            "content": f"Контекст:\n{context}\n\nВопрос: {question}",
        }
    )

    resp = llm.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0.3,
    )
    return resp.choices[0].message.content, hits


def main(page: ft.Page):
    page.title = "Game AI Dialogues — RAG"
    page.theme_mode = ft.ThemeMode.LIGHT
    page.padding = 20

    page.add(
        ft.Container(
            content=ft.Column(
                [ft.ProgressRing(), ft.Text("Загрузка данных и модели...")],
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=12,
            ),
            alignment=ft.Alignment.CENTER,
            expand=True,
        )
    )
    page.update()

    dataset, model, client = get_resources()

    # Диагностика: видно, куда реально пойдёт запрос и какой моделью
    print(f"[LLM] base_url = {LLM_BASE_URL}")
    print(f"[LLM] model    = {LLM_MODEL}")

    llm = OpenAI(
        base_url=LLM_BASE_URL,
        api_key=load_api_key(),
        timeout=httpx.Timeout(300.0, connect=15.0),
        max_retries=1,
    )

    page.controls.clear()

    # ================= ВКЛАДКА ПОИСКА =================
    semantic_state = {"hits": []}

    search_type = ft.SegmentedButton(
        selected=["semantic"],
        allow_multiple_selection=False,
        segments=[
            ft.Segment(value="semantic", label=ft.Text("🔎 Семантический поиск")),
            ft.Segment(value="manual", label=ft.Text("🧹 Фильтр по результатам")),
        ],
    )

    column_dropdown = ft.Dropdown(
        label="Искать по",
        value="situation",
        width=320,
        options=[
            ft.dropdown.Option("situation", "🎬 Ситуация"),
            ft.dropdown.Option("npc_reaction", "💬 Реакция NPC"),
        ],
    )

    query_field = ft.TextField(
        label="Поисковый запрос",
        hint_text="Например: пожар в лесу",
        width=520,
    )

    limit_text = ft.Text("Количество результатов: 5")
    limit_slider = ft.Slider(
        min=1, max=20, divisions=19, value=5, label="{value}", width=320
    )
    limit_container = ft.Column([limit_text, limit_slider], spacing=4)

    manual_hint = ft.Text(
        "ℹ️ Фильтр применяется к результатам последнего семантического поиска. "
        "Сначала выполните семантический поиск.",
        italic=True,
        color=ft.Colors.GREY_700,
        visible=False,
    )

    def on_limit_change(e):
        limit_text.value = f"Количество результатов: {int(limit_slider.value)}"
        page.update()

    limit_slider.on_change = on_limit_change

    search_button = ft.Button(
        content="🔎 Выполнить поиск",
        style=ft.ButtonStyle(bgcolor=ft.Colors.BLUE_600, color=ft.Colors.WHITE),
    )

    def on_search_type_change(e):
        is_semantic = "semantic" in search_type.selected
        limit_container.visible = is_semantic
        manual_hint.visible = not is_semantic
        search_button.content = (
            "🔎 Выполнить поиск" if is_semantic else "🧹 Применить фильтр"
        )
        page.update()

    search_type.on_change = on_search_type_change

    results_column = ft.Column(spacing=10)

    def make_card(title: str, lines: list[str]):
        return ft.Container(
            content=ft.Column(
                [ft.Text(title, size=16, weight=ft.FontWeight.BOLD)]
                + [ft.Text(line, selectable=True) for line in lines],
                spacing=4,
            ),
            border=ft.Border.all(1, ft.Colors.GREY_300),
            border_radius=8,
            padding=12,
        )

    def do_search(e):
        results_column.controls.clear()
        query = (query_field.value or "").strip()
        column = column_dropdown.value

        if "semantic" in search_type.selected:
            if not query:
                results_column.controls.append(
                    ft.Text("⚠️ Введите поисковый запрос.", color=ft.Colors.ORANGE)
                )
                page.update()
                return

            limit = int(limit_slider.value)
            query_vector = model.encode(query).tolist()
            hits = client.query_points(
                collection_name=COLLECTION,
                query=query_vector,
                using=column,
                limit=limit,
                with_payload=True,
            ).points

            semantic_state["hits"] = list(hits)

            results_column.controls.append(
                ft.Text(
                    "Результаты семантического поиска",
                    size=20,
                    weight=ft.FontWeight.BOLD,
                )
            )
            if not hits:
                results_column.controls.append(
                    ft.Text("Ничего не найдено.", color=ft.Colors.BLUE)
                )
            else:
                for n, hit in enumerate(hits, start=1):
                    p = hit.payload
                    results_column.controls.append(
                        make_card(
                            f"{n}. Результат #{p['id']} · сходство {hit.score:.3f}",
                            [
                                f"🎬 Ситуация: {p['situation']}",
                                f"💬 Реакция NPC: {p['npc_reaction']}",
                            ],
                        )
                    )
        else:
            base_hits = semantic_state["hits"]

            if not base_hits:
                results_column.controls.append(
                    ft.Text(
                        "⚠️ Сначала выполните семантический поиск — "
                        "ручной фильтр работает только по его результатам.",
                        color=ft.Colors.ORANGE,
                    )
                )
                page.update()
                return

            if not query:
                filtered = list(base_hits)
                header = f"Все результаты семантического поиска ({len(filtered)})"
            else:
                q = query.lower()
                filtered = [
                    hit for hit in base_hits if q in str(hit.payload[column]).lower()
                ]
                header = f"Результаты фильтрации ({len(filtered)} из {len(base_hits)})"

            results_column.controls.append(
                ft.Text(header, size=20, weight=ft.FontWeight.BOLD)
            )

            if not filtered:
                results_column.controls.append(
                    ft.Text(
                        "В результатах семантического поиска нет совпадений. "
                        "Попробуйте изменить запрос или выполнить новый поиск.",
                        color=ft.Colors.BLUE,
                    )
                )
            else:
                for n, hit in enumerate(filtered, start=1):
                    p = hit.payload
                    results_column.controls.append(
                        make_card(
                            f"{n}. Результат #{p['id']} · сходство {hit.score:.3f}",
                            [
                                f"🎬 Ситуация: {p['situation']}",
                                f"💬 Реакция NPC: {p['npc_reaction']}",
                            ],
                        )
                    )

        page.update()

    search_button.on_click = do_search

    dataset_list = ft.Column(
        controls=[
            ft.Container(
                content=ft.Column(
                    [
                        ft.Text(f"Запись #{i}", weight=ft.FontWeight.BOLD),
                        ft.Text(f"Ситуация: {row['situation']}", selectable=True),
                        ft.Text(f"Реакция NPC: {row['npc_reaction']}", selectable=True),
                    ],
                    spacing=3,
                ),
                border=ft.Border.all(1, ft.Colors.GREY_300),
                border_radius=6,
                padding=10,
            )
            for i, row in enumerate(dataset)
        ],
        spacing=8,
        visible=False,
    )

    def toggle_dataset(e):
        dataset_list.visible = not dataset_list.visible
        e.control.content = (
            "📋 Скрыть датасет"
            if dataset_list.visible
            else "📋 Показать весь датасет"
        )
        page.update()

    dataset_toggle = ft.TextButton(
        content="📋 Показать весь датасет",
        on_click=toggle_dataset,
    )

    search_tab_content = ft.Column(
        [
            ft.Text("🔎 Поиск", size=22, weight=ft.FontWeight.BOLD),
            ft.Text("Режим:"),
            search_type,
            column_dropdown,
            query_field,
            limit_container,
            manual_hint,
            search_button,
            ft.Divider(),
            results_column,
            ft.Divider(),
            dataset_toggle,
            dataset_list,
        ],
        spacing=12,
        scroll=ft.ScrollMode.AUTO,
        expand=True,
    )

    # ================= ВКЛАДКА RAG-ЧАТА =================
    chat_history: list[dict] = []
    chat_list = ft.ListView(expand=True, spacing=10, auto_scroll=True)
    chat_input = ft.TextField(
        hint_text="Например: что делать, если мост обрушился?",
        expand=True,
    )

    rag_top_k_text = ft.Text("top-K: 5")
    rag_top_k = ft.Slider(
        min=1, max=10, divisions=9, value=5, label="{value}", width=200
    )

    rag_column = ft.Dropdown(
        label="Поле поиска",
        value="situation",
        width=200,
        options=[
            ft.dropdown.Option("situation", "🎬 Ситуация"),
            ft.dropdown.Option("npc_reaction", "💬 Реакция NPC"),
        ],
    )

    def on_rag_top_k_change(e):
        rag_top_k_text.value = f"top-K: {int(rag_top_k.value)}"
        page.update()

    rag_top_k.on_change = on_rag_top_k_change

    def make_user_bubble(text: str):
        return ft.Row(
            [
                ft.Container(
                    content=ft.Markdown(text, selectable=True),
                    bgcolor=ft.Colors.BLUE_100,
                    padding=10,
                    border_radius=10,
                )
            ],
            alignment=ft.MainAxisAlignment.END,
        )

    def make_assistant_bubble(text: str, sources=None):
        children = [ft.Markdown(text, selectable=True)]
        if sources:
            src_lines = [
                f"[{h.payload['id']}] {h.payload['situation']}  (score {h.score:.3f})"
                for h in sources
            ]
            children += [
                ft.Divider(height=1),
                ft.Text("📚 Источники:", size=11, weight=ft.FontWeight.BOLD),
                ft.Text(
                    "\n".join(src_lines),
                    size=11,
                    color=ft.Colors.GREY_700,
                    selectable=True,
                ),
            ]
        return ft.Container(
            content=ft.Column(children, spacing=4),
            bgcolor=ft.Colors.GREY_100,
            padding=10,
            border_radius=10,
        )

    def send_chat(e=None):
        question = (chat_input.value or "").strip()
        if not question:
            return

        chat_input.value = ""
        chat_list.controls.append(make_user_bubble(question))
        thinking = ft.Text(
            "⏳ Модель генерирует ответ...", italic=True, color=ft.Colors.GREY_600
        )
        chat_list.controls.append(thinking)
        page.update()

        def worker():
            try:
                answer, hits = rag_answer(
                    model,
                    client,
                    llm,
                    question,
                    chat_history,
                    top_k=int(rag_top_k.value),
                    column=rag_column.value,
                )
                chat_history.append({"role": "user", "content": question})
                chat_history.append({"role": "assistant", "content": answer})
                try:
                    chat_list.controls.remove(thinking)
                except ValueError:
                    pass
                chat_list.controls.append(make_assistant_bubble(answer, hits))
            except Exception as ex:
                try:
                    chat_list.controls.remove(thinking)
                except ValueError:
                    pass
                chat_list.controls.append(
                    make_assistant_bubble(
                        f"⚠️ Ошибка обращения к LLM: {ex}\n\n"
                        f"base_url = `{LLM_BASE_URL}`\n\n"
                        f"model = `{LLM_MODEL}`"
                    )
                )
            page.update()

        page.run_thread(worker)

    chat_send_btn = ft.IconButton(
        icon=ft.Icons.SEND,
        icon_color=ft.Colors.BLUE_600,
        tooltip="Отправить",
        on_click=send_chat,
    )
    chat_input.on_submit = send_chat

    chat_tab_content = ft.Column(
        [
            ft.Text("💬 Чат с LLM (RAG)", size=22, weight=ft.FontWeight.BOLD),
            ft.Text(
                "Вопрос → поиск в векторной БД → контекст для LLM → ответ со ссылками."
            ),
            ft.Row(
                [rag_column, rag_top_k_text, rag_top_k],
                spacing=15,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            ft.Divider(),
            ft.Container(
                content=chat_list,
                expand=True,
                border=ft.Border.all(1, ft.Colors.GREY_300),
                border_radius=8,
                padding=8,
            ),
            ft.Row(
                [chat_input, chat_send_btn],
                spacing=8,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
        ],
        spacing=12,
        expand=True,
    )

    tabs = ft.Tabs(
        selected_index=0,
        length=2,
        expand=True,
        content=ft.Column(
            expand=True,
            controls=[
                ft.TabBar(
                    tabs=[
                        ft.Tab(label="🔎 Поиск"),
                        ft.Tab(label="💬 Чат с LLM (RAG)"),
                    ]
                ),
                ft.TabBarView(
                    expand=True,
                    controls=[
                        search_tab_content,
                        chat_tab_content,
                    ],
                ),
            ],
        ),
    )

    # ================= САЙДБАР =================
    sidebar = ft.Container(
        content=ft.Column(
            [
                ft.Text("📊 Информация", size=18, weight=ft.FontWeight.BOLD),
                ft.Divider(),
                ft.Text(f"Количество записей: {len(dataset)}"),
                ft.Text(f"Эмбеддер: {MODEL_NAME}", selectable=True),
                ft.Text(f"Размер вектора: {model.get_embedding_dimension()}"),
                ft.Divider(),
                ft.Text("🤖 LLM", size=14, weight=ft.FontWeight.BOLD),
                ft.Text(f"Модель: {LLM_MODEL}", selectable=True),
                ft.Text(f"API: {LLM_BASE_URL}", selectable=True, size=11),
            ],
            spacing=8,
        ),
        width=280,
        padding=15,
        bgcolor=ft.Colors.GREY_100,
        border_radius=10,
    )

    main_area = ft.Column(
        [
            ft.Text("🎮 Game AI Dialogues", size=28, weight=ft.FontWeight.BOLD),
            ft.Text(
                "Семантический поиск (ЛР 6) + RAG-чат с LLM (ЛР 7) "
                "поверх in-memory векторной БД Qdrant."
            ),
            ft.Divider(),
            tabs,
        ],
        spacing=12,
        expand=True,
    )

    page.add(
        ft.Row(
            [sidebar, main_area],
            expand=True,
            vertical_alignment=ft.CrossAxisAlignment.START,
            spacing=20,
        )
    )
    page.update()


if __name__ == "__main__":
    ft.run(main)