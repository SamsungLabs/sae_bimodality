format:
	uv run --active isort .
	uv run --active black .

check-format:
	uv run --active isort --check-only .
	uv run --active black --check .
	uv run --active ruff check .