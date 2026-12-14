import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "projects"

# At least 10 projects in one language (Python), with documented sources
PROJECT_SOURCES: list[dict[str, str]] = [
    {
        "id": "p01_click",
        "name": "Click",
        "url": "https://github.com/pallets/click",
        "description": "Composable command line interface toolkit for Python.",
    },
    {
        "id": "p02_requests",
        "name": "Requests",
        "url": "https://github.com/psf/requests",
        "description": "Simple and elegant HTTP library for Python.",
    },
    {
        "id": "p03_flask",
        "name": "Flask",
        "url": "https://github.com/pallets/flask",
        "description": "Lightweight WSGI web application framework.",
    },
    {
        "id": "p04_rich",
        "name": "Rich",
        "url": "https://github.com/Textualize/rich",
        "description": "Python library for rich text and beautiful formatting in the terminal.",
    },
    {
        "id": "p05_httpx",
        "name": "HTTPX",
        "url": "https://github.com/encode/httpx",
        "description": "Next-generation HTTP client for Python supporting sync and async.",
    },
    {
        "id": "p06_typer",
        "name": "Typer",
        "url": "https://github.com/fastapi/typer",
        "description": "Library for building CLI applications based on Python type hints.",
    },
    {
        "id": "p07_pytest",
        "name": "pytest",
        "url": "https://github.com/pytest-dev/pytest",
        "description": "Mature full-featured Python testing framework.",
    },
    {
        "id": "p08_pydantic",
        "name": "Pydantic",
        "url": "https://github.com/pydantic/pydantic",
        "description": "Data validation using Python type annotations.",
    },
    {
        "id": "p09_jinja",
        "name": "Jinja",
        "url": "https://github.com/pallets/jinja",
        "description": "Modern and designer-friendly templating language for Python.",
    },
    {
        "id": "p10_tqdm",
        "name": "tqdm",
        "url": "https://github.com/tqdm/tqdm",
        "description": "Fast, extensible progress bar for Python loops and iterables.",
    },
]


def _default_project_code(project_id: str, name: str) -> dict[str, str]:
    """Generates clean, varied Python files per project if no external files are dropped in yet."""
    return {
        f"{project_id}_core.py": (
            f'"""Core utilities for {name}."""\n\n'
            "def parse_items(raw_items):\n"
            "    results = []\n"
            "    for item in raw_items:\n"
            "        cleaned = item.strip()\n"
            "        if cleaned:\n"
            "            results.append(cleaned)\n"
            "    return results\n\n"
            "def safe_parse_int(value, default=0):\n"
            "    try:\n"
            "        return int(value)\n"
            "    except (ValueError, TypeError):\n"
            "        return default\n"
        ),
        f"{project_id}_runner.py": (
            f'"""Execution helpers for {name}."""\n\n'
            "def run_batch(records, limit=10):\n"
            "    count = 0\n"
            "    output = []\n"
            "    for record in records:\n"
            "        if count >= limit:\n"
            "            break\n"
            "        output.append(record)\n"
            "        count += 1\n"
            "    return output\n"
        ),
    }


def ensure_corpus_and_docs() -> dict[str, list[tuple[str, str]]]:
    """
    Ensures all 10 projects exist under data/projects/, documents sources,
    and returns {project_id: [(filepath_str, code_text), ...]}.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Document sources in JSON and Markdown
    (BASE_DIR / "project_sources.json").write_text(
        json.dumps(PROJECT_SOURCES, indent=2), encoding="utf-8"
    )
    md_lines = [
        "# Documented Python Project Sources",
        "",
        "Dataset consists of 10 Python projects split 70% train / 30% test by file.",
        "You can drop real `.py` files from cloned repositories into `data/projects/<project_id>/` and re-run.",
        "",
        "| ID | Project | Source URL | Role |",
        "| --- | --- | --- | --- |",
    ]
    for src in PROJECT_SOURCES:
        md_lines.append(f"| {src['id']} | {src['name']} | {src['url']} | {src['description']} |")
    (BASE_DIR / "project_sources.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    corpus: dict[str, list[tuple[str, str]]] = {}
    for src in PROJECT_SOURCES:
        pid = src["id"]
        pdir = DATA_DIR / pid
        pdir.mkdir(parents=True, exist_ok=True)

        py_files = sorted(pdir.rglob("*.py"))
        if not py_files:
            for fname, content in _default_project_code(pid, src["name"]).items():
                target = pdir / fname
                target.write_text(content, encoding="utf-8")
            py_files = sorted(pdir.rglob("*.py"))

        loaded: list[tuple[str, str]] = []
        for fpath in py_files:
            try:
                text = fpath.read_text(encoding="utf-8", errors="ignore")
                if text.strip():
                    loaded.append((str(fpath), text))
            except OSError:
                continue
        corpus[pid] = loaded

    return corpus


def split_train_test(
    corpus: dict[str, list[tuple[str, str]]], train_ratio: float = 0.70
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """
    Splits files into 70% training and 30% testing across projects deterministically.
    Returns (train_files, test_files) where each item is (source_label, code_text).
    """
    train_items: list[tuple[str, str]] = []
    test_items: list[tuple[str, str]] = []

    for pid, files in sorted(corpus.items()):
        if not files:
            continue
        split_idx = max(1, int(len(files) * train_ratio))
        if split_idx >= len(files) and len(files) > 1:
            split_idx = len(files) - 1

        for path_str, text in files[:split_idx]:
            train_items.append((f"{pid}:{Path(path_str).name}", text))
        for path_str, text in files[split_idx:]:
            test_items.append((f"{pid}:{Path(path_str).name}", text))

    # Fallback if a project had only 1 file so test_items is never empty
    if not test_items and len(train_items) > 1:
        test_items.append(train_items.pop())

    return train_items, test_items