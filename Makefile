.PHONY: help start stop restart status logs health setup format lint test test-cov clean api web

start:
	docker compose up --build -d

stop:
	docker compose down

status:
	docker compose ps

logs:
	docker compose logs -f

health:
	curl http://localhost:8000/api/v1/health

# Dev mode: no local infra needed — Postgres is Supabase, Pinecone is hosted.
# Run the API directly for fast reload, with no Docker rebuild per code change.
api:
	uv run uvicorn src.main:app --reload --host 0.0.0.0 --port 8000

# Next.js web app (web/) on http://localhost:3000. Needs the API running (make api).
web:
	cd web && npm install && npm run dev
