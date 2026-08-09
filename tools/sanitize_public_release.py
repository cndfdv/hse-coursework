"""Remove personal/submission traces before publishing the lab archive.

The script is intentionally deterministic: it clears all Jupyter execution
outputs and metadata, renames student-named LSML notebooks by homework number,
and redacts common identifier patterns from notebook and Markdown text.
"""

from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LSML_DIR = ROOT / "lsml_labs"
PLACEHOLDER = "[removed for public release]"
EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
STUDENT_ID_RE = re.compile(
    r"(?iu)(?:студент(?:ческий)?(?:\s+(?:билет|id|номер))?|student\s*(?:id|number)?)"
    r"\s*[:№#-]?\s*\d{5,}"
)
HANDLE_LABEL_RE = re.compile(
    r"(?iu)(?:telegram|tg|github|ник(?:нейм)?|nickname)\s*[:@]\s*[^\s,;]+"
)


def source_to_text(source: str | list[str]) -> str:
    return source if isinstance(source, str) else "".join(source)


def text_to_source(text: str, original: str | list[str]) -> str | list[str]:
    return text if isinstance(original, str) else text.splitlines(keepends=True)


def scrub_text(text: str, name_tokens: set[str], *, redact_handles: bool) -> str:
    for token in name_tokens:
        if len(token) > 2:
            text = re.sub(re.escape(token), PLACEHOLDER, text, flags=re.IGNORECASE)
    text = EMAIL_RE.sub(PLACEHOLDER, text)
    text = STUDENT_ID_RE.sub(PLACEHOLDER, text)
    if redact_handles:
        text = HANDLE_LABEL_RE.sub(PLACEHOLDER, text)
    return text


def collect_and_rename_notebooks() -> set[str]:
    name_tokens: set[str] = set()
    for path in sorted(LSML_DIR.glob("*.ipynb")):
        match = re.search(r"hw[_ -]?(\d+)", path.stem, flags=re.IGNORECASE)
        if not match:
            continue
        name_tokens.update(re.findall(r"[A-Za-zА-Яа-яЁё]{3,}", path.stem))
        target = path.with_name(f"hw_{int(match.group(1)):02d}.ipynb")
        if path != target:
            path.rename(target)
    return name_tokens


def sanitize_notebook(path: Path, name_tokens: set[str]) -> None:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    notebook["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    for cell in notebook.get("cells", []):
        cell["metadata"] = {}
        cell["execution_count"] = None
        if "outputs" in cell:
            cell["outputs"] = []
        original = cell.get("source", [])
        cell["source"] = text_to_source(
            scrub_text(
                source_to_text(original),
                name_tokens,
                redact_handles=cell.get("cell_type") in {"markdown", "raw"},
            ),
            original,
        )
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def sanitize_markdown(path: Path, name_tokens: set[str]) -> None:
    text = path.read_text(encoding="utf-8")
    path.write_text(scrub_text(text, name_tokens, redact_handles=True), encoding="utf-8")


def main() -> None:
    tokens = collect_and_rename_notebooks()
    for notebook in ROOT.rglob("*.ipynb"):
        sanitize_notebook(notebook, tokens)
    for markdown in ROOT.rglob("*.md"):
        if markdown.resolve() != Path(__file__).resolve():
            sanitize_markdown(markdown, tokens)


if __name__ == "__main__":
    main()
