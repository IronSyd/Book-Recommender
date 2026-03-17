# Semantic Book Recommender

A book discovery app that turns plain-English prompts into recommendations.

Instead of relying on exact keyword matches, this project uses semantic search to find books that match the idea behind a query, then lets users refine results by category and emotional tone through a Gradio interface.

## Overview

This project combines:

- semantic retrieval over book descriptions
- category filtering for fiction and nonfiction use cases
- emotion-based sorting for tone-driven discovery
- a simple Gradio dashboard for interactive recommendations

The current app reads prepared CSV artifacts, loads tagged book descriptions into a Chroma vector store, and uses OpenAI embeddings to power similarity search.

## Why It Is Interesting

Traditional search works well when users know exactly what they want. This app is built for softer prompts such as:

- "a story about forgiveness"
- "a tense revenge novel"
- "something hopeful but not too heavy"

That makes it a good small-scale example of how LLM-era retrieval can improve discovery experiences in content-heavy products.

## Features

- Natural-language search over book descriptions
- Category filtering with simplified labels
- Tone-based ranking using emotion scores
- Gradio gallery output with cover images and short captions
- Local Chroma persistence for faster restarts after the first run

## Demo

Current demo mode:

- local Gradio app
- semantic query input
- category and tone filtering
- gallery-based recommendation results

Run the app with:

```powershell
.\.venv\Scripts\python.exe .\gradio-dashboard.py
```

Then open `http://127.0.0.1:7860`.

Example prompt:

```text
A story about forgiveness and hope after loss
```

## Screenshots

### Home Screen

![Semantic Book Recommender home screen](output/playwright/dashboard-home.png)

### Recommendation Results

![Semantic Book Recommender recommendation results](output/playwright/dashboard-results.png)

## How It Works

1. Book metadata is cleaned and filtered from the source dataset.
2. Books are grouped into simplified categories.
3. Descriptions are analyzed for emotional signals such as joy, sadness, fear, anger, and surprise.
4. Tagged descriptions are embedded into a vector store for semantic retrieval.
5. The Gradio app combines similarity search with category and tone filters to produce recommendations.

## Tech Stack

- Python 3.11
- Pandas and NumPy
- Hugging Face transformers
- OpenAI embeddings
- Chroma vector database
- Gradio
- Jupyter notebooks for the data pipeline

## Project Structure

- `gradio-dashboard.py` - application entrypoint
- `data-exploration.ipynb` - data cleaning and preparation
- `text-classification.ipynb` - simplified category generation
- `sentiment-analysis.ipynb` - emotion scoring
- `vector-search.ipynb` - tagged text generation for semantic retrieval
- `.env.example` - example local environment file

## Quick Start

### Prerequisites

- Python 3.11
- An OpenAI API key
- Kaggle access if you want to regenerate the data pipeline from scratch

### Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Then add your key to `.env`:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

### Required Files

The app expects these files in the project root:

- `books_with_emotions.csv`
- `tagged_description.txt`
- `cover-not-found.jpg`

If those files are present, you can launch the app directly.

### Run

```powershell
.\.venv\Scripts\python.exe .\gradio-dashboard.py
```

The app will usually be available at `http://127.0.0.1:7860`.

## Data Pipeline

If you need to rebuild the artifacts, run the notebooks in this order:

1. `data-exploration.ipynb`
2. `text-classification.ipynb`
3. `sentiment-analysis.ipynb`
4. `vector-search.ipynb`

These produce the cleaned dataset, simplified categories, emotion scores, and tagged descriptions used by the app.

The source data comes from Kaggle, so you will need Kaggle authentication before regenerating the pipeline.

## Vector Cache

On the first successful launch, the app creates a local Chroma cache in `.chroma/`.

- The first run is slower because embeddings are created.
- Later runs reuse the persisted vector store from disk.
- If `tagged_description.txt` changes, the cache rebuilds automatically.

This keeps the app much faster on normal restarts.

## Troubleshooting

- Missing `OPENAI_API_KEY`: the app cannot embed descriptions or user queries.
- Missing `books_with_emotions.csv` or `tagged_description.txt`: generate the notebook outputs first.
- Slow first startup: expected while the local vector cache is being created.
- Stale vector results: delete `.chroma/` and relaunch to rebuild the store.

## Future Improvements

- Add a hosted demo so the project can be explored without local setup.
- Prebuild and ship the vector store to remove the expensive first-run embedding step.
- Clean up source-text encoding issues that still appear in a few author and title strings.
- Add automated evaluation for recommendation quality across example prompts.
- Expand filtering with publication year, rating, and author-level facets.

## Notes

- Local-only files such as `.env`, `.venv/`, generated CSV artifacts, and `.chroma/` are ignored by git in this working copy.
- The app still requires OpenAI embeddings for semantic search, even after the local vector store has been created.
