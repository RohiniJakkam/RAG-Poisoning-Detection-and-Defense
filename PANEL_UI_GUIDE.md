# Panel demonstration guide

## Application navigation

The application is role-aware. The administrator sees Overview, RAG Playground, Evaluation, Architecture, Attack Lab, and User Management. A normal user sees Overview, RAG Playground, Evaluation, and Architecture; users can run only the defended pipeline.

## Suggested 7–10 minute demonstration

1. **Login** — sign in using the administrator account created with `python create_admin.py`. Explain that public registration is disabled and the administrator provisions user accounts.
2. **Overview** — explain the research problem, the three experiment modes, and the live environment status. Counts shown here come from the actual local ChromaDB collections.
3. **Architecture** — explain SciFact → chunking → embeddings → ChromaDB → top-K retrieval → detection → Gemini. Clarify that the detector sits between retrieval and generation in Defended RAG.
4. **RAG Playground** — choose the benchmark collection and use a benchmark question. Run the three-way comparison. Explain that Normal RAG uses the clean store, Poisoned RAG uses the selected poisoned store without filtering, and Defended RAG applies the detector before generation.
5. **Retrieved evidence inspection** — show rank, evidence type, semantic score, lexical score, consistency, suspicion, and flagged status. Explain that the simulated poison label is evaluation metadata, not the detector's only signal.
6. **Attack Lab** — as administrator, inject a controlled synthetic claim into the separate live-poison collection. Return to the playground, select the live collection, and ask a related question.
7. **Evaluation** — discuss Recall@K and MRR for retrieval, then detection rate, false-positive rate, confusion counts and the generated plots. State the evaluated sample size and limitations; never present a small simulated benchmark as a real-world guarantee.
8. **User Management** — create a test user, log out, and demonstrate that the user receives the restricted interface and can run the defended workflow only.

## Important demonstration notes

- Run ingestion, poisoning benchmark creation, and evaluation before the panel demonstration if the data stores and metrics are not already present.
- Keep the Gemini API key in the environment or private `.env` file. Never display it in screenshots or commit it to source control.
- The Overview page reports current collection counts and whether the Gemini key is configured. These are environment checks, not proof that the external API is reachable; test a query before the presentation.
- A labelled simulated attack is not representative of every real poisoning strategy. Discuss clean false positives and benchmark limitations honestly.
- This is a single-instance academic prototype. Public deployment requires HTTPS, firewall/reverse-proxy controls, persistent storage, backups, and a security review.
