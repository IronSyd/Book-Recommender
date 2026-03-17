import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

import gradio as gr

BOOKS_PATH = Path("books_with_emotions.csv")
TAGGED_DESCRIPTIONS_PATH = Path("tagged_description.txt")
VECTOR_STORE_DIR = Path(".chroma")
VECTOR_STORE_MANIFEST_PATH = VECTOR_STORE_DIR / "manifest.json"
VECTOR_STORE_COLLECTION = "books"

load_dotenv()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_tagged_documents(path: Path) -> list[Document]:
    return [
        Document(page_content=line, metadata={"source": str(path), "line_number": line_number})
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if line.strip()
    ]


def load_manifest() -> dict:
    if not VECTOR_STORE_MANIFEST_PATH.exists():
        return {}
    return json.loads(VECTOR_STORE_MANIFEST_PATH.read_text(encoding="utf-8"))


def write_manifest(manifest: dict) -> None:
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    VECTOR_STORE_MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )


def build_vector_store(documents: list[Document], embeddings: OpenAIEmbeddings, source_hash: str) -> Chroma:
    if VECTOR_STORE_DIR.exists():
        shutil.rmtree(VECTOR_STORE_DIR)

    print("Building local vector store cache...", flush=True)
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=VECTOR_STORE_COLLECTION,
        persist_directory=str(VECTOR_STORE_DIR),
    )
    write_manifest({"source_hash": source_hash, "document_count": len(documents)})
    return vector_store


def load_or_create_vector_store(path: Path) -> Chroma:
    source_hash = file_sha256(path)
    embeddings = OpenAIEmbeddings()
    manifest = load_manifest()

    if manifest.get("source_hash") == source_hash and VECTOR_STORE_DIR.exists():
        try:
            vector_store = Chroma(
                collection_name=VECTOR_STORE_COLLECTION,
                persist_directory=str(VECTOR_STORE_DIR),
                embedding_function=embeddings,
            )
            if vector_store.get(limit=1)["ids"]:
                print("Loaded cached vector store from disk.", flush=True)
                return vector_store
        except Exception:
            pass

    documents = load_tagged_documents(path)
    return build_vector_store(documents, embeddings, source_hash)


books = pd.read_csv(BOOKS_PATH)
books["large_thumbnail"] = books["thumbnail"] + "&fife=w800"
books["large_thumbnail"] = np.where(
    books["large_thumbnail"].isna(),
    "cover-not-found.jpg",
    books["large_thumbnail"],
)

db_books = load_or_create_vector_store(TAGGED_DESCRIPTIONS_PATH)


def retrieve_semantic_recommendations(
        query: str,
        category: str = None,
        tone: str = None,
        initial_top_k: int = 50,
        final_top_k: int = 16,
) -> pd.DataFrame:

    recs = db_books.similarity_search(query, k=initial_top_k)
    books_list = [int(rec.page_content.strip('"').split()[0]) for rec in recs]
    book_recs = books[books["isbn13"].isin(books_list)].head(initial_top_k)

    if category != "All":
        book_recs = book_recs[book_recs["simple_categories"] == category].head(final_top_k)
    else:
        book_recs = book_recs.head(final_top_k)

    if tone == "Happy":
        book_recs.sort_values(by="joy", ascending=False, inplace=True)
    elif tone == "Surprising":
        book_recs.sort_values(by="surprise", ascending=False, inplace=True)
    elif tone == "Angry":
        book_recs.sort_values(by="anger", ascending=False, inplace=True)
    elif tone == "Suspenseful":
        book_recs.sort_values(by="fear", ascending=False, inplace=True)
    elif tone == "Sad":
        book_recs.sort_values(by="sadness", ascending=False, inplace=True)

    return book_recs


def recommend_books(
        query: str,
        category: str,
        tone: str
):
    recommendations = retrieve_semantic_recommendations(query, category, tone)
    results = []

    for _, row in recommendations.iterrows():
        description = row["description"]
        truncated_desc_split = description.split()
        truncated_description = " ".join(truncated_desc_split[:30]) + "..."

        authors_split = row["authors"].split(";")
        if len(authors_split) == 2:
            authors_str = f"{authors_split[0]} and {authors_split[1]}"
        elif len(authors_split) > 2:
            authors_str = f"{', '.join(authors_split[:-1])}, and {authors_split[-1]}"
        else:
            authors_str = row["authors"]

        caption = f"{row['title']} by {authors_str}: {truncated_description}"
        results.append((row["large_thumbnail"], caption))
    return results

categories = ["All"] + sorted(books["simple_categories"].unique())
tones = ["All"] + ["Happy", "Surprising", "Angry", "Suspenseful", "Sad"]

with gr.Blocks(theme = gr.themes.Glass()) as dashboard:
    gr.Markdown("# Semantic book recommender")

    with gr.Row():
        user_query = gr.Textbox(label = "Please enter a description of a book:",
                                placeholder = "e.g., A story about forgiveness")
        category_dropdown = gr.Dropdown(choices = categories, label = "Select a category:", value = "All")
        tone_dropdown = gr.Dropdown(choices = tones, label = "Select an emotional tone:", value = "All")
        submit_button = gr.Button("Find recommendations")

    gr.Markdown("## Recommendations")
    output = gr.Gallery(label = "Recommended books", columns = 8, rows = 2)

    submit_button.click(fn = recommend_books,
                        inputs = [user_query, category_dropdown, tone_dropdown],
                        outputs = output)


if __name__ == "__main__":
    dashboard.launch()
