import json
import re
import subprocess
from collections import Counter
from pathlib import Path
import httpx
from neo4j import GraphDatabase

from src.config import settings


import json
import re
import subprocess
from collections import Counter
from pathlib import Path

import httpx
from neo4j import GraphDatabase

from src.config import settings

REPO_URL = "https://github.com/sadrmanesh/persian-rag.git"
PERSIAN_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache"}


def clone_repo_if_needed(target_dir: Path) -> None:
    if target_dir.exists() and any(target_dir.iterdir()):
        print(f"[OK] Repo already exists at {target_dir}")
        return
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"[...] Cloning {REPO_URL} into {target_dir}")
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(target_dir)], check=True)
    print("[OK] Cloned repository.")


def verify_neo4j() -> None:
    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )
    with driver.session(database=settings.neo4j_database) as session:
        result = session.run("RETURN 1 AS ok").single()
        assert result and result["ok"] == 1
    driver.close()
    print(f"[OK] Neo4j reachable at {settings.neo4j_uri}")


def verify_ollama() -> None:
    with httpx.Client(base_url=settings.ollama_base_url, timeout=30.0) as client:
        tags_resp = client.get("/api/tags")
        tags_resp.raise_for_status()
        models = [m["name"] for m in tags_resp.json().get("models", [])]
        print(f"[OK] Ollama reachable. Installed models: {models}")

        emb_resp = client.post(
            "/api/embeddings",
            json={"model": settings.embedding_model, "prompt": "سلام test"},
        )
        emb_resp.raise_for_status()
        dim = len(emb_resp.json()["embedding"])
        print(f"[OK] Embedding model '{settings.embedding_model}' working (dim={dim}).")


def audit_repository(repo_dir: Path) -> dict:
    files_info = []
    ext_counter = Counter()

    for path in sorted(repo_dir.rglob("*")):
        if any(part in SKIP_DIRS for part in path.parts) or not path.is_file():
            continue

        rel_path = path.relative_to(repo_dir).as_posix()
        ext = path.suffix.lower() or "<no_ext>"
        size_bytes = path.stat().st_size

        is_text = True
        line_count = 0
        has_persian = False
        try:
            content = path.read_text(encoding="utf-8")
            line_count = len(content.splitlines())
            has_persian = bool(PERSIAN_CHAR_RE.search(content))
        except UnicodeDecodeError:
            is_text = False

        ext_counter[ext] += 1
        files_info.append(
            {
                "path": rel_path,
                "ext": ext,
                "size_bytes": size_bytes,
                "is_text": is_text,
                "lines": line_count,
                "has_persian": has_persian,
            }
        )

    audit = {
        "total_files": len(files_info),
        "by_extension": dict(ext_counter.most_common()),
        "files": files_info,
    }

    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = settings.processed_dir / "repo_audit.json"
    out_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Audit saved to {out_path} ({len(files_info)} files)")
    return audit


if __name__ == "__main__":
    clone_repo_if_needed(settings.raw_repo_dir)
    verify_neo4j()
    verify_ollama()
    audit = audit_repository(settings.raw_repo_dir)
    print("\nExtension summary:", audit["by_extension"])
    for f in audit["files"]:
        lang = "FA+EN" if f["has_persian"] else "EN/Code"
        print(f" - {f['path']} ({f['lines']} lines, {lang})")