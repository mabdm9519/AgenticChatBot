from dataclasses import asdict
import json
import re

from src.config import settings
from src.ingestion.code_parser import ParsedCodeFile, parse_python_file
from src.ingestion.doc_parser import (
    ParsedDocSection,
    parse_config_as_section,
    parse_markdown_sections,
    parse_pyproject_dependencies,
)
from src.ingestion.file_filter import select_repository_files

BACKTICK_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_\.]*)`")


def resolve_relationships(
    code_files: list[ParsedCodeFile],
    doc_sections: list[ParsedDocSection],
    doc_paths: set[str],
    pyproject_deps: list[dict],
) -> dict:
    module_to_file = {cf.module_name: cf.file_path for cf in code_files}
    func_by_id = {fn.id: fn for cf in code_files for fn in cf.functions}
    top_func_by_file_name = {
        (fn.file_path, fn.name): fn.id
        for cf in code_files
        for fn in cf.functions
        if not fn.is_method
    }
    method_by_class_name = {
        (fn.class_id, fn.name): fn.id
        for cf in code_files
        for fn in cf.functions
        if fn.class_id
    }
    func_by_qualname = {fn.qualname: fn.id for cf in code_files for fn in cf.functions}

    # 1. IMPORTS & TESTS & USES_PACKAGE
    imports_edges = []
    tests_edges = []
    uses_package_edges = []
    external_packages: dict[str, dict] = {
        d["name"]: {"name": d["name"], "spec": d["spec"], "group": d["group"]}
        for d in pyproject_deps
    }

    for cf in code_files:
        for mod in cf.imported_modules:
            target_file = module_to_file.get(mod)
            if target_file and target_file != cf.file_path:
                imports_edges.append({"source": cf.file_path, "target": target_file})
                if cf.kind == "test" and not target_file.startswith("tests/"):
                    tests_edges.append({"source": cf.file_path, "target": target_file})
            else:
                top_pkg = mod.split(".")[0]
                if top_pkg and not top_pkg.startswith("persian_rag"):
                    external_packages.setdefault(
                        top_pkg, {"name": top_pkg, "spec": "", "group": "imported"}
                    )
                    uses_package_edges.append({"source": cf.file_path, "target": top_pkg})

    # 2. CALLS (conservative intra-repo resolution)
    calls_edges = []
    for cf in code_files:
        for fn in cf.functions:
            for call in fn.raw_calls:
                target_id = None
                if "." in call:
                    obj, attr = call.split(".", 1)
                    if obj == "self" and fn.class_id:
                        target_id = method_by_class_name.get((fn.class_id, attr))
                    elif obj in cf.imported_symbols:
                        qual = f"{cf.imported_symbols[obj]}.{attr}"
                        target_id = func_by_qualname.get(qual)
                else:
                    target_id = top_func_by_file_name.get((cf.file_path, call))
                    if not target_id and call in cf.imported_symbols:
                        target_id = func_by_qualname.get(cf.imported_symbols[call])

                if target_id and target_id != fn.id and target_id in func_by_id:
                    calls_edges.append({"source": fn.id, "target": target_id})

    # 3. TRANSLATION_OF (docs/*.fa.md <-> docs/*.md)
    translation_edges = []
    for p in sorted(doc_paths):
        if p.endswith(".fa.md"):
            en_pair = p[: -len(".fa.md")] + ".md"
            if en_pair in doc_paths:
                translation_edges.append({"fa": p, "en": en_pair})

    # 4. DOCUMENTS (backticked symbols/modules in docs -> code nodes)
    symbol_index: dict[str, tuple[str, str]] = {}
    for cf in code_files:
        if cf.kind != "code":
            continue
        symbol_index[cf.module_name] = ("File", cf.file_path)
        for cls in cf.classes:
            if len(cls.name) >= 4:
                symbol_index.setdefault(cls.name, ("Class", cls.id))
        for fn in cf.functions:
            if len(fn.name) >= 5 and not fn.name.startswith("_"):
                symbol_index.setdefault(fn.name, ("Function", fn.id))

    documents_edges = []
    for sec in doc_sections:
        for token in set(BACKTICK_RE.findall(sec.text)):
            lookup = token.rstrip("()")
            if lookup in symbol_index:
                t_label, t_id = symbol_index[lookup]
                documents_edges.append(
                    {"section_id": sec.id, "target_label": t_label, "target_id": t_id}
                )

    def dedup(items: list[dict]) -> list[dict]:
        seen = set()
        out = []
        for it in items:
            key = tuple(sorted(it.items()))
            if key not in seen:
                seen.add(key)
                out.append(it)
        return out

    return {
        "external_packages": list(external_packages.values()),
        "imports": dedup(imports_edges),
        "tests": dedup(tests_edges),
        "uses_package": dedup(uses_package_edges),
        "calls": dedup(calls_edges),
        "translations": translation_edges,
        "documents": dedup(documents_edges),
    }


def main() -> None:
    selected, excluded = select_repository_files(settings.raw_repo_dir)

    files_meta = []
    code_files: list[ParsedCodeFile] = []
    doc_sections: list[ParsedDocSection] = []
    doc_paths: set[str] = set()

    for sf in selected:
        if sf.kind in {"code", "test"}:
            parsed = parse_python_file(sf.rel_path, sf.abs_path, sf.kind)
            code_files.append(parsed)
            files_meta.append(
                {
                    "path": sf.rel_path,
                    "name": sf.abs_path.name,
                    "kind": sf.kind,
                    "lang": sf.lang,
                    "module_name": parsed.module_name,
                    "summary": parsed.docstring or parsed.imports_text[:400],
                    "module_code": parsed.module_code,
                }
            )
        elif sf.kind == "doc":
            doc_paths.add(sf.rel_path)
            secs = parse_markdown_sections(sf.rel_path, sf.abs_path, sf.lang)
            doc_sections.extend(secs)
            files_meta.append(
                {
                    "path": sf.rel_path,
                    "name": sf.abs_path.name,
                    "kind": "doc",
                    "lang": sf.lang,
                    "module_name": "",
                    "summary": secs[0].text[:400] if secs else "",
                }
            )
        elif sf.kind in {"config", "script"}:
            sec = parse_config_as_section(sf.rel_path, sf.abs_path)
            doc_sections.append(sec)
            files_meta.append(
                {
                    "path": sf.rel_path,
                    "name": sf.abs_path.name,
                    "kind": sf.kind,
                    "lang": sf.lang,
                    "module_name": "",
                    "summary": sec.text[:400],
                    "module_code": "",
                }
            )

    pyproject_deps = parse_pyproject_dependencies(settings.raw_repo_dir / "pyproject.toml")
    rels = resolve_relationships(code_files, doc_sections, doc_paths, pyproject_deps)

    graph_data = {
        "files": files_meta,
        "classes": [asdict(c) for cf in code_files for c in cf.classes],
        "functions": [asdict(f) for cf in code_files for f in cf.functions],
        "doc_sections": [asdict(s) for s in doc_sections],
        "external_packages": rels["external_packages"],
        "relationships": {
            "imports": rels["imports"],
            "tests": rels["tests"],
            "uses_package": rels["uses_package"],
            "calls": rels["calls"],
            "translations": rels["translations"],
            "documents": rels["documents"],
        },
    }

    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    out_file = settings.processed_dir / "graph_data.json"
    out_file.write_text(json.dumps(graph_data, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "selected_files": len(files_meta),
        "excluded_files": len(excluded),
        "classes": len(graph_data["classes"]),
        "functions": len(graph_data["functions"]),
        "doc_sections": len(graph_data["doc_sections"]),
        "external_packages": len(graph_data["external_packages"]),
        "relationships": {k: len(v) for k, v in graph_data["relationships"].items()},
    }
    (settings.processed_dir / "prep_report.json").write_text(
        json.dumps({"summary": summary, "excluded": excluded}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("[OK] Step 2 data preparation complete:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
