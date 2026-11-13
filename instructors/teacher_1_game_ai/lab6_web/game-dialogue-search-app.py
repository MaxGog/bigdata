import flet as ft
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = str(BASE_DIR / "game-ai-dialogues.csv")
COLLECTION = "game_ai_dialogues"
TEXT_COLUMNS = ["situation", "npc_reaction"]
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

_resources = None

def get_resources():
    global _resources
    if _resources is not None:
        return _resources

    dataset = load_dataset("csv", data_files=DATASET_PATH, split="train[0:100]")
    model = SentenceTransformer(MODEL_NAME)
    vector_size = model.get_sentence_embedding_dimension()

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


def main(page: ft.Page):
    page.title = "Game AI Dialogues"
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
    page.controls.clear()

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
                header = (
                    f"Все результаты семантического поиска "
                    f"({len(filtered)})"
                )
            else:
                q = query.lower()
                filtered = [
                    hit
                    for hit in base_hits
                    if q in str(hit.payload[column]).lower()
                ]
                header = (
                    f"Результаты фильтрации "
                    f"({len(filtered)} из {len(base_hits)})"
                )

            results_column.controls.append(
                ft.Text(header, size=20, weight=ft.FontWeight.BOLD)
            )

            if not filtered:
                results_column.controls.append(
                    ft.Text(
                        "В результатах семантического поиска нет совпадений "
                        "по данному запросу. Попробуйте изменить запрос "
                        "или выполнить новый семантический поиск.",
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

    sidebar = ft.Container(
        content=ft.Column(
            [
                ft.Text("📊 Информация", size=18, weight=ft.FontWeight.BOLD),
                ft.Divider(),
                ft.Text(f"Количество записей: {len(dataset)}"),
                ft.Text(f"Модель: {MODEL_NAME}", selectable=True),
                ft.Text(
                    f"Размер вектора: {model.get_sentence_embedding_dimension()}"
                ),
            ],
            spacing=8,
        ),
        width=280,
        padding=15,
        bgcolor=ft.Colors.GREY_100,
        border_radius=10,
    )

    main_column = ft.Column(
        [
            ft.Text("🎮 Game AI Dialogues", size=28, weight=ft.FontWeight.BOLD),
            ft.Text(
                "Поиск игровых ситуаций и реакций NPC с использованием "
                "семантического поиска и Qdrant."
            ),
            ft.Divider(),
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
        expand=True,
        scroll=ft.ScrollMode.AUTO,
    )

    page.add(
        ft.Row(
            [sidebar, main_column],
            expand=True,
            vertical_alignment=ft.CrossAxisAlignment.START,
            spacing=20,
        )
    )
    page.update()


if __name__ == "__main__":
    ft.run(main)