from dataclasses import dataclass
from pathlib import Path
import re

PERSIAN_CHAR_RE = re.compile(r"[\u0600-\u06FF]")

CONFIG_FILES = {
    "pyproject.toml",
    "Dockerfile",
    "mkdocs.yml",
}


@dataclass(frozen=True)
class SelectedFile:
    rel_path: str
    abs_path: Path
    kind: str
    lang: str


def detect_language(text: str, rel_path: str)-> str:
    has_fa = bool(PERSIAN_CHAR_RE.search(text))

    if rel_path.endswith(".fa.md"):
        return "fa"
    if has_fa:
        return "mixed"
    return "en"

def select_repository_files(repo_dir: Path) -> tuple[list[SelectedFile], list[dict]]:
    selected: list[SelectedFile] = []
    excluded: list[dict] = []

    for path in sorted(repo_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(repo_dir).as_posix()

        if rel.startswith(".git/") or "__pycache__" in path.parts:
            continue

        # Exclude noisy fixtures, templates, binaries, and raw experiment tables
        if rel.startswith("tests/fixtures/"):
            excluded.append({"path": rel, "reason": "test_fixture_noise"})
            continue
        if rel.startswith(".github/ISSUE_TEMPLATE/") or rel == ".github/PULL_REQUEST_TEMPLATE.md":
            excluded.append({"path": rel, "reason": "github_template_boilerplate"})
            continue
        if rel.startswith("experiments/orthographic-robustness/figures/") or rel.startswith(
            "experiments/orthographic-robustness/results/"
        ):
            excluded.append({"path": rel, "reason": "experiment_binary_or_raw_table"})
            continue
        if rel.startswith("benchmarks/data/"):
            excluded.append({"path": rel, "reason": "raw_benchmark_data"})
            continue

        kind = None
        if rel in CONFIG_FILES or path.suffix in {".yml", ".yaml"}:
            kind = "config"
        elif path.suffix == ".sh":
            kind = "script"
        elif rel.startswith("tests/") and path.suffix == ".py":
            kind = "test"
        elif path.suffix == ".py" and (
            rel.startswith("src/persian_rag/")
            or rel.startswith("experiments/orthographic-robustness/code/")
            or rel in {"examples/quickstart.py", "benchmarks/run_benchmark.py"}
        ):
            kind = "code"
        elif path.suffix == ".md" and (
            rel in {"README.md", "CONTRIBUTING.md", "CHANGELOG.md", "experiments/orthographic-robustness/README.md"}
            or rel.startswith("docs/")
        ):
            kind = "doc"

        if not kind:
            excluded.append({"path": rel, "reason": "out_of_scope_file_type"})
            continue

        text = path.read_text(encoding="utf-8")
        selected.append(
            SelectedFile(
                rel_path=rel,
                abs_path=path,
                kind=kind,
                lang=detect_language(text, rel),
            )
        )

    return selected, excluded



