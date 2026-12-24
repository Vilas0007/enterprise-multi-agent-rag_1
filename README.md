# Enterprise Multi-Agent Agentic RAG Platform — Components 1–3

This starter contains:
- Component 1: Streamlit user interface
- Component 2: FastAPI API gateway
- Component 3: authentication, password hashing, JWT, RBAC, tenant checks, audit logging and PII masking

**Important:** Chat is deliberately a secure placeholder until the retrieval and agent components are implemented. Uploaded files are saved to disk; parsing, chunking, embeddings and indexing are later components.

## 1. Create and activate the environment (Windows PowerShell)

```powershell
cd D:\enterprise_multi_agent_rag
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and replace `SECRET_KEY` with a long random value before using this outside local development.

## 2. Initialize the database

```powershell
python -m scripts.init_db
```

This creates the SQLite database and starter roles/permissions.

## 3. Start the API (Terminal 1)

```powershell
uvicorn backend.main:app --reload
```

API docs: http://127.0.0.1:8000/docs

## 4. Start Streamlit (Terminal 2)

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run frontend/streamlit_app.py
```

Frontend: http://localhost:8501

## 5. First use

1. Register an account in the Streamlit app.
2. The first registered account is assigned the `admin` role for local development.
3. Log in.
4. Try the chat page and upload a PDF, DOCX, CSV or TXT file.

The first-account-admin rule is only a local bootstrap convenience. Replace it with an invitation/administrative provisioning workflow before production.

## Security notes

- Never commit `.env` or use the example secret in production.
- Use HTTPS, managed secrets, database migrations, rate limiting, malware scanning and object storage before production.
- Tenant IDs are assigned by the server during registration; clients cannot choose their tenant.
- This is a learning foundation, not a completed production security certification.



