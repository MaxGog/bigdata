from pathlib import Path

from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

dataset_path = Path(__file__).resolve().parents[1] / "lab4" / "game-ai-dialogues.csv"
dataset = load_dataset("csv", data_files=str(dataset_path), split="train[0:100]")
print(dataset)

TEXT_COLUMNS = ["situation", "npc_reaction"]

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
VECTOR_SIZE = model.get_sentence_embedding_dimension()  # 384

client = QdrantClient(":memory:")  # база в памяти
COLLECTION = "game_ai_dialogues"

client.create_collection(
    collection_name=COLLECTION,
    vectors_config={
        column: VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE)
        for column in TEXT_COLUMNS
    },
)

embeddings = {
    column: model.encode(dataset[column], show_progress_bar=True)
    for column in TEXT_COLUMNS
}

points = []
for i, row in enumerate(dataset):
    points.append(
        PointStruct(
            id=i,
            vector={column: embeddings[column][i].tolist() for column in TEXT_COLUMNS},
            payload=row,
        )
    )

client.upload_points(collection_name=COLLECTION, points=points)
print(f"В коллекцию записано {client.count(COLLECTION).count} строк")


def search(query: str, column: str, limit: int = 3):
    query_vector = model.encode(query).tolist()
    hits = client.query_points(
        collection_name=COLLECTION,
        query=query_vector,
        using=column,  # имя вектора = имя столбца
        limit=limit,
        with_payload=True,
    ).points

    print(f"\nЗапрос: «{query}»  |  поиск по столбцу: {column}")
    for hit in hits:
        print(f"  score={hit.score:.3f} | id={hit.payload['id']}")
        print(f"    situation:    {hit.payload['situation']}")
        print(f"    npc_reaction: {hit.payload['npc_reaction']}")


search("пожар в лесу", column="situation")
search("затопило, нужно спасать товар", column="situation")
search("враг отступает и просит прикрыть", column="npc_reaction")
search("стражник поднимает тревогу", column="npc_reaction")