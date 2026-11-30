from dataclasses import dataclass
from pathlib import Path
import re
import tomllib

HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
FENCE_RE = re.compile(r"^\s*```")

@dataclass
class ParsedDocSection:
    id: str
    file_path: str
    title: str
    heading_path: str
    level: int
    lang: str
    text: str
    order: int


def parse_markdown_sections(rel_path: str, abs_path: Path, lang:str) -> list[ParsedDocSection]:
    raw = abs_path.read_text(encoding="utf-8")
    lines = raw.splitlines()

    sections: list[ParsedDocSection] = []
    heading_stack: list[tuple[int, str]] = []
    current_title = Path(rel_path).name
    current_level = 1
    buf: list[str] = []
    in_fence = False
    order = 0

    def flush():
        nonlocal order
        body = "\n".join(buf).strip()
        if not body:
            return
        h_path = " > ".join(t for _, t in heading_stack) or current_title
        sections.append(
            ParsedDocSection(
                id=f"{rel_path}::sec_{order}",
                file_path=rel_path,
                title=current_title,
                heading_path=h_path,
                level=current_level,
                lang=lang,
                text=body,
                order=order,
            )
        )
        order += 1

    for line in lines:
        if FENCE_RE.match(line):
            in_fence = not in_fence
            buf.append(line)
            continue

        if not in_fence:
            m = HEADING_RE.match(line)
            if m:
                flush()
                buf = [line]
                level = len(m.group(1))
                title = m.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                current_title = title
                current_level = level
                continue

        buf.append(line)

    flush()
    return sections


def parse_config_as_section(rel_path: str, abs_path: Path) -> ParsedDocSection:
    content = abs_path.read_text(encoding="utf-8").strip()
    return ParsedDocSection(
        id=f"{rel_path}::sec_0",
        file_path=rel_path,
        title=Path(rel_path).name,
        heading_path=rel_path,
        level=1,
        lang="en",
        text=content,
        order=0,
    )


def parse_pyproject_dependencies(pyproject_path: Path) -> list[dict]:
    if not pyproject_path.exists():
        return []
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data.get("project", {})
    deps: list[dict] = []

    def _split_pkg(spec: str) -> tuple[str, str]:
        name = re.split(r"[<>=!~;\[\s]", spec, maxsplit=1)[0].strip()
        return name, spec.strip()

    for spec in project.get("dependencies", []):
        name, full = _split_pkg(spec)
        if name:
            deps.append({"name": name, "spec": full, "group": "core"})

    for group, specs in project.get("optional-dependencies", {}).items():
        for spec in specs:
            name, full = _split_pkg(spec)
            if name:
                deps.append({"name": name, "spec": full, "group": f"optional:{group}"})

    return deps