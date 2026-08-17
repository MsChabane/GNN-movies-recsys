# LightGCN Movie Recommender System

A production-ready movie recommendation system built with **LightGCN** (Light Graph Convolutional Network) trained on the MovieLens 100K dataset. The project covers the full ML lifecycle from data ingestion to model serving through a REST API and interactive dashboard.

![Python](https://img.shields.io/badge/python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3-red)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-teal)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-ff4b4b)
![DVC](https://img.shields.io/badge/DVC-tracked-945dd6)
![Docker](https://img.shields.io/badge/Docker-ready-2496ed)

---

## Overview

This project implements a **Graph Neural Network based recommendation system** using LightGCN. Users and movies are represented as nodes in a bipartite graph, and the model learns embeddings via message passing to predict which movies a user is likely to enjoy.

The system is fully modular and reproducible, with each stage tracked by DVC. Once trained and validated, the model is automatically promoted to production and served through a FastAPI backend with a Streamlit dashboard as the user-facing interface.

---

## Key Features

- **Graph Neural Network model** (LightGCN) trained with BPR loss
- **Modular pipeline architecture** for data ingestion, preprocessing, training, testing, and inference
- **DVC pipeline tracking** for reproducible experiments and parameter management
- **Automated model promotion gate** based on configurable metric thresholds
- **REST API** for real-time recommendations
- **Interactive dashboard** for exploring results and testing predictions
- **Docker deployment** for both the API and the dashboard

---

## Dataset

**MovieLens 100K** — 100,000 ratings from 943 users on 1682 movies.

- Training split: `ua.base`
- Test split: `ua.test`
- Ratings >= 4 are treated as positive implicit feedback

---

## How It Works

### 1. Data Ingestion
Downloads and extracts the MovieLens dataset automatically.

### 2. Preprocessing
Builds user and movie ID mappings, filters positive interactions, and prepares the graph structure.

### 3. Training
Trains LightGCN with the following defaults:
- Embedding dimension: 64
- Number of layers: 3
- Loss: BPR with L2 regularization
- Optimizer: Adam
- Early stopping based on Recall@10

### 4. Testing
Evaluates the model on the test set:
- Recall @ 5, 10, 20, 50
- Precision @ K
- NDCG @ K
- Per-user hit rate analysis with plots

### 5. Inference (Promotion Gate)
Validates the model against quality thresholds defined in `params.yaml`:
- Minimum Recall@10
- Minimum NDCG@10
- Minimum overall hit rate
- Minimum percentage of users with at least one hit

Only models that pass all checks are pushed to production. Failed models are logged with a rejection report and the previous production model stays untouched.

---

## Running the Pipeline

Initialize the project once:

```bash
git init
dvc init
```

Run the full pipeline:

```bash
dvc repro
```

Or run a specific stage:

```bash
dvc repro training
dvc repro testing
dvc repro inference
```

View current metrics:

```bash
dvc metrics show
```

Change any hyperparameter in `params.yaml` and DVC will only rerun the affected stages.

---

## Serving the Model

### FastAPI Server

Start locally:

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Open the interactive API docs at http://localhost:8000/docs

**Available endpoints:**
- `GET /health` — service health check
- `GET /stats` — dataset statistics
- `GET /recommend/{user_id}` — top-K recommendations for a user
- `POST /recommend/batch` — recommendations for multiple users
- `GET /user/{user_id}` — user profile with previously seen movies

### Streamlit Dashboard

Start locally:

```bash
streamlit run src/dashboard/app.py
```

Open http://localhost:8501

**The dashboard has two tabs:**

- **Project Info** — dataset stats, model configuration, training results, test metrics, and all visualizations
- **Test Recommendations** — interactive interface to query the API for single-user recommendations, view user profiles, and run batch predictions

---

## Docker Deployment

Build and run both services with Docker Compose:

```bash
docker compose up -d
```

Then access:
- API: http://localhost:8000/docs
- Dashboard: http://localhost:8501

Stop everything:

```bash
docker compose down
```

Each service has its own Docker image with minimal dependencies, allowing them to be deployed and scaled independently.

---

## Configuration

All hyperparameters and pipeline settings live in `params.yaml`. This includes:

- Dataset source and paths
- Rating threshold for positive feedback
- Model architecture (embedding dim, number of layers)
- Training settings (learning rate, batch size, epochs, patience)
- Evaluation top-K values
- Promotion thresholds for production deployment

---

## Tech Stack

| Layer | Technology |
|---|---|
| Model | LightGCN (PyTorch + PyTorch Geometric) |
| Loss | BPR with L2 regularization |
| Pipeline Tracking | DVC |
| Configuration | YAML |
| REST API | FastAPI + Uvicorn |
| Dashboard | Streamlit |
| Containerization | Docker + Docker Compose |
| Language | Python 3.11 |

---

## Model Details

**LightGCN** is a graph convolutional network specifically designed for collaborative filtering. Unlike standard GCNs, it removes the feature transformation and non-linear activation layers, keeping only the neighborhood aggregation. This makes it faster to train, easier to tune, and often more accurate on recommendation tasks.

The final embeddings are computed by averaging the outputs of all propagation layers, then used to score user-item pairs via dot product.

---

## License

MIT

---

## Acknowledgments

- **LightGCN paper**: He et al., 2020 — [Simplifying and Powering Graph Convolution Network for Recommendation](https://arxiv.org/abs/2002.02126)
- **MovieLens dataset**: [GroupLens Research](https://grouplens.org/datasets/movielens/)
- **PyTorch Geometric**: [pytorch-geometric.readthedocs.io](https://pytorch-geometric.readthedocs.io)
