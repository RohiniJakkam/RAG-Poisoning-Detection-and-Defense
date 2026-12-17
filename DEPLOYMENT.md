# Deployment and security guide

## Recommended deployment target

Use Docker Compose on a Linux VM or server with persistent disk storage. This project stores user accounts in SQLite and vectors in ChromaDB's local persistent directory. A platform with an ephemeral filesystem can lose accounts, vectors, and generated results after a restart or redeployment. Do not use an ephemeral filesystem for this configuration.

## 1. Prepare the server

Install Docker Engine and the Docker Compose plugin. Copy the project directory to the server. Do not copy a local `.env`, `auth.db`, `.venv`, or personal API key into a public repository.

Create the environment file:

```bash
cp .env.example .env
```

Edit `.env` and set `GEMINI_API_KEY` if live Gemini generation is required. Keep this file private and restrict its permissions:

```bash
chmod 600 .env
```

No default admin password exists. The first administrator is created interactively in the next step.

## 2. Build the image

```bash
docker compose build
```

## 3. Create persistent directories and build the data stores

The Compose file mounts a named volume at `/app/persistent`. Run the initial ingestion and benchmark build as one-off containers:

```bash
docker compose run --rm rag-poison-app python -m src.ingest
docker compose run --rm rag-poison-app python -m src.poison
docker compose run --rm rag-poison-app python -m src.evaluate
```

The first run downloads SciFact and the MiniLM model. It may take several minutes and requires outbound internet access. Subsequent starts reuse the persistent volume.

## 4. Create the first administrator

```bash
docker compose run --rm -it rag-poison-app python create_admin.py
```

Enter a unique username, email address, and strong password when prompted. Use at least 12 characters. The password is hashed before storage. The app will refuse to start its dashboard until an administrator exists.

## 5. Start the application

```bash
docker compose up -d
```

Check status and logs:

```bash
docker compose ps
docker compose logs -f rag-poison-app
```

The app listens on port 8501. Test it locally on the server first:

```bash
curl --fail http://127.0.0.1:8501/_stcore/health
```

## 6. Expose it securely

Do not expose Streamlit directly to the public internet without TLS. Put it behind a reverse proxy such as Caddy, Nginx, or Traefik, configure HTTPS certificates, restrict inbound firewall access, and forward requests to `127.0.0.1:8501` or an internal Docker network. Use a valid domain and HTTPS. Keep Docker, Python dependencies, the operating system, and the host patched.

The included Streamlit XSRF and CORS settings are enabled. They do not replace HTTPS, network controls, secure operations, or a security review.

## 7. Account management

- The first administrator is created only through `python create_admin.py`.
- Public registration is disabled.
- Administrators create user accounts from **User management** after signing in.
- Administrator accounts cannot be created through the ordinary user-creation form.
- Passwords are salted PBKDF2-HMAC-SHA256 hashes; five failed attempts trigger a 15-minute lockout for that username.
- Do not share accounts. Use strong unique passwords. Restrict administrator access to trusted operators.
- If the first admin password is lost, perform a controlled server-side recovery after taking a backup; do not add a public password-reset endpoint without a verified email workflow.

## 8. Persistent data and backups

The named volume contains the SQLite authentication database, SciFact data, ChromaDB collections, and evaluation outputs. Back up the volume regularly and test restoration. Before copying the SQLite database, stop the app or use SQLite's backup API so the database and WAL state remain consistent.

List volumes:

```bash
docker volume ls
```

Inspect the Compose volume name:

```bash
docker compose config
```

Do not delete the volume during routine image updates. `docker compose down -v` deletes persistent application data and must not be used unless you intentionally want to erase accounts, vectors, and results.

## 9. Update the application

Back up the persistent volume, update the source, then rebuild and restart:

```bash
docker compose build
docker compose up -d
```

Re-run the test suite before deploying changes:

```bash
python -m pytest -q
```

## 10. Deployment limitations

This is a single-instance capstone application, not a hardened enterprise identity platform. SQLite and local ChromaDB are suitable for a single-node demo deployment. For multi-user/high-availability production, use a managed identity provider, server-side sessions, a managed relational database, a supported shared vector database, centralized secret management, monitoring, rate limiting at the proxy, and a formal security review.
