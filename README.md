# RAG Poisoning Detection & Defense

A Streamlit-based research project that investigates security threats in Retrieval-Augmented Generation (RAG) systems. It demonstrates how poisoned documents can influence retrieval results and compares Normal RAG, Poisoned RAG, and Defended RAG using the SciFact dataset.

The project includes multi-signal poisoning detection, evidence inspection, evaluation reporting, and administrator-controlled authentication.

## Project Overview

Retrieval-Augmented Generation systems retrieve external documents to provide context for AI-generated answers. However, malicious or manipulated documents can poison the knowledge base and influence the generated responses.

This project explores the detection and defense of retrieval poisoning through controlled experiments and a three-mode RAG pipeline.

## Key Features

- Three pipeline modes: Normal RAG, Poisoned RAG, and Defended RAG.
- SciFact dataset ingestion and vector-based document retrieval.
- Controlled poisoning experiments.
- Multi-signal poisoning detection.
- Retrieved evidence inspection and detector score visualization.
- Evaluation metrics and graphical reports.
- Streamlit interactive dashboard.
- SQLite-backed authentication and role-based access.
- Administrator-controlled user management.
- Docker Compose deployment support.

## System Architecture

The project follows this workflow:

1. **Data Ingestion:** Load the SciFact corpus and prepare documents.
2. **Chunking:** Divide documents into smaller text chunks.
3. **Embedding Generation:** Convert text chunks into vector representations using Sentence Transformers.
4. **Vector Storage:** Store and retrieve document embeddings using ChromaDB.
5. **Poisoning Simulation:** Introduce controlled poisoned documents into the benchmark.
6. **Detection:** Apply detection methods to identify suspicious retrieved content.
7. **RAG Pipeline:** Compare normal, poisoned, and defended retrieval workflows.
8. **Evaluation:** Calculate retrieval and detection metrics and generate reports.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| Machine Learning | Sentence Transformers |
| Vector Database | ChromaDB |
| Dataset | SciFact |
| Authentication | SQLite |
| Visualization | Matplotlib |
| AI Integration | Google Gemini |
| Testing | Pytest |
| Deployment | Docker, Docker Compose |
| Version Control | Git, GitHub |

## Project Structure

```text
rag_poison/
│
├── app.py
├── auth.py
├── auth_ui.py
├── config.py
├── create_admin.py
├── requirements.txt
├── README.md
│
├── src/
│   ├── chunking.py
│   ├── data_loader.py
│   ├── detector.py
│   ├── embeddings.py
│   ├── evaluate.py
│   ├── generator.py
│   ├── ingest.py
│   ├── poison.py
│   ├── rag_pipeline.py
│   └── vector_store.py
│
├── tests/
│   ├── test_auth.py
│   └── test_pipeline.py
│
├── results/
│   ├── metrics.json
│   ├── detection_details.csv
│   ├── graph_detection.png
│   ├── graph_modes.png
│   └── graph_retrieval.png
│
├── Dockerfile
├── docker-compose.yml
└── DEPLOYMENT.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/RohiniJakkam/RAG-Poisoning-Detection-and-Defense.git

cd RAG-Poisoning-Detection-and-Defense
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Gemini (optional)

Set your Gemini API key as an environment variable if using the Gemini-powered generation functionality.

PowerShell:

```powershell
$env:GEMINI_API_KEY="YOUR_PRIVATE_KEY"
```

Never commit API keys or other secrets to GitHub.

### 5. Prepare the knowledge base

Run the following commands in order:

```bash
python -m src.ingest
python -m src.poison
python -m src.evaluate
```

These commands prepare the clean knowledge base, create the poisoning benchmark, and generate evaluation reports.

### 6. Create an administrator account

```bash
python create_admin.py
```

### 7. Start the application

```bash
python -m streamlit run app.py
```

Open the application at:

http://localhost:8501

## Evaluation Results

The following results were obtained from the current evaluation run.

### Retrieval Performance

| Metric | Result |
|---|---:|
| Number of queries | 300 |
| Recall@1 | 47.57% |
| Recall@3 | 67.24% |
| Recall@5 | 72.09% |
| MRR@5 | 59.96% |

### Poisoning Detection Performance

| Detection Method | Accuracy | Detection Rate |
|---|---:|---:|
| Outlier | 33.33% | 50% |
| Three-Signal | 93.33% | 100% |
| Final Detection | 93.33% | 100% |

### Final Detection Confusion Matrix

| Metric | Count |
|---|---:|
| True Positives (TP) | 10 |
| False Negatives (FN) | 0 |
| False Positives (FP) | 1 |
| True Negatives (TN) | 4 |

**Observation:** The three-signal and final detection methods performed better than the outlier-based method in the current controlled benchmark.

**Research limitation:** The detection evaluation contains 10 poisoned queries and 5 clean queries. These results demonstrate performance on this particular experimental benchmark and should not be interpreted as proof of general real-world detection accuracy.

## Application Modules

- **Overview:** Dashboard summary and project information.
- **RAG Playground:** Experiment with retrieval and question answering.
- **Evaluation:** Inspect retrieval and detection performance.
- **Architecture:** Understand the system workflow.
- **Attack Lab:** Perform controlled poisoning experiments.
- **User Management:** Administrator-controlled account management.

### User Roles

**Administrator**
- Access all application screens.
- Create and deactivate user accounts.
- Perform controlled attack injection.
- Compare all three RAG modes.

**Normal User**
- Access overview, architecture and evaluation.
- Use defended question answering.
- No access to attack injection or account management.

## Testing

Run the automated tests:

```bash
python -m pytest -q
```

Check Python syntax:

```bash
python -m py_compile app.py auth.py auth_ui.py create_admin.py src/*.py
```

## Docker Deployment

Docker deployment instructions, persistent volume configuration, administrator provisioning, and deployment guidance are available in:

[DEPLOYMENT.md](DEPLOYMENT.md)

## Future Enhancements

- Evaluate detection on larger and more diverse poisoning datasets.
- Improve false-positive reduction.
- Explore additional poisoning detection techniques.
- Strengthen retrieval security and evidence validation.
- Expand performance testing under different attack scenarios.

## Author

**Jakkam Rohini**

MCA Student | PES University, Bengaluru

GitHub: [RohiniJakkam](https://github.com/RohiniJakkam)

---

**Project:** RAG Poisoning Detection & Defense  
**Domain:** Artificial Intelligence, Machine Learning and Cybersecurity