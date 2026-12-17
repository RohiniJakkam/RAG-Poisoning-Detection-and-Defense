# RAG Poisoning Detection & Defense

A Streamlit research prototype that compares Normal RAG, Poisoned RAG, and Defended RAG using the SciFact corpus. The application includes SQLite-backed administrator-controlled authentication, a role-aware dashboard, controlled poisoning experiments, detection inspection, and evaluation reporting.

## Features

- Administrator-provisioned accounts; public registration is disabled.
- Password hashing and failed-login lockout.
- Admin and normal-user roles.
- Overview, RAG Playground, Evaluation, Architecture, Attack Lab, and User Management screens.
- Three pipeline modes: Normal, Poisoned, and Defended RAG.
- Retrieved evidence inspection and detector score visualization.
- Evaluation metrics, generated plots, and downloadable detection details when available.
- Docker Compose deployment with persistent application data.

## Local setup

Use Python 3.13 (3.11+ also works) supported by the dependencies.

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Set Gemini configuration in the shell (optional if the configured generator supports its offline fallback):

```powershell
$env:GEMINI_API_KEY="YOUR_PRIVATE_KEY"
```

Prepare the data and evaluation outputs:

```powershell
python -m src.ingest
python -m src.poison
python -m src.evaluate
```

Create the first administrator interactively:

```powershell
python create_admin.py
```

Start the UI:

```powershell
python -m streamlit run app.py
```

Open `http://localhost:8501`.

## Roles

- **Admin:** all screens, controlled attack injection, user account creation/deactivation, and three-way comparisons.
- **User:** overview, architecture, evaluation, and defended question answering. Attack injection and account management are restricted.

## Docker deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for persistent volume setup, admin provisioning, HTTPS/reverse proxy guidance, backups, and update steps.

## Panel walkthrough

See [PANEL_UI_GUIDE.md](PANEL_UI_GUIDE.md) for a suggested presentation flow and explanations for each screen.

## Testing

```powershell
python -m pytest -q
python -m py_compile app.py auth.py auth_ui.py create_admin.py src\*.py
```

## Research limitations

Simulated poisoning benchmarks are controlled experiments, not proof of general real-world detection accuracy. Report the number and construction of test examples, include clean false positives, and discuss limitations. UI metrics are read from generated evaluation artifacts; no values are fabricated when those artifacts are absent.
