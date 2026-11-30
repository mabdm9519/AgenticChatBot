import ast
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ParsedFunction:
    id: str
    name: str
    qualname: str
    file_path: str
    class_id: str | None
    signature: str
    docstring: str
    source: str
    is_method: bool
    is_async: bool
    start_line: int
    end_line: int
    raw_calls: list[str] = field(default_factory=list)


@dataclass
class ParsedClass:
    id: str
    name: str
    file_path: str
    bases: list[str]
    docstring: str
    source: str
    start_line: int
    end_line: int


@dataclass
class ParsedCodeFile:
    file_path: str
    kind: str
    module_name: str
    docstring: str
    imports_text: str
    module_code: str
    imported_modules: list[str]
    imported_symbols: dict[str, str]
    classes: list[ParsedClass]
    functions: list[ParsedFunction]


def path_to_module(rel_path: str) -> str:
    if rel_path.startswith("src/"):
        mod = rel_path[len("src/"):]
    else:
        mod = rel_path

    if mod.endswith("/__init__.py"):
        mod = mod[: -len("/__init__.py")]
    elif mod.endswith(".py"):
        mod = mod[: -len(".py")]
    return mod.replace("/", ".")


def _slice_source(lines: list[str], node: ast.AST) -> tuple[int, int, str]:
    dec_lines = [d.lineno for d in getattr(node, "decorator_list", [])]
    start = min(dec_lines, default=node.lineno)
    end = getattr(node, "end_lineno", node.lineno)
    return start, end, "\n".join(lines[start-1: end])


def _format_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    args_str = ast.unparse(node.args)
    ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    return f"{prefix} {node.name}({args_str}){ret}"

def _extract_raw_calls(node: ast.AST) -> list[str]:
    calls: list[str] = []
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            if isinstance(child.func, ast.Name):
                calls.append(child.func.id)
            elif isinstance(child.func, ast.Attribute):
                if isinstance(child.func.value, ast.Name):
                    calls.append(f"{child.func.value.id}.{child.func.attr}")
                else:
                    calls.append(child.func.attr)

    return list(dict.fromkeys(calls))


def parse_python_file(rel_path: str, abs_path: Path, kind: str) -> ParsedCodeFile:
    source = abs_path.read_text(encoding="utf-8")
    lines = source.splitlines()
    tree = ast.parse(source, filename=rel_path)
    module_name = path_to_module(rel_path=rel_path)
    module_doc = ast.get_docstring(tree) or ""

    imported_modules: list[str] = []
    imported_symbols: dict[str, str] = {}
    import_lines: list[str] = []


    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            import_lines.append(ast.unparse(node))
            for alias in node.names:
                imported_modules.append(alias.name)
                local = alias.asname or alias.name.split(".")[0]
                imported_symbols[local] = alias.name
        elif isinstance(node, ast.ImportFrom):
            import_lines.append(ast.unparse(node))
            base_mod = node.module or ""
            if node.level > 0:
                parts = module_name.split(".")
                prefix = parts[: max(0, len(parts) - node.level)]
                base_mod = ".".join(prefix + ([base_mod] if base_mod else []))
            if base_mod:
                imported_modules.append(base_mod)
            for alias in node.names:
                local = alias.asname or alias.name
                imported_symbols[local] = f"{base_mod}.{alias.name}".strip(".")
    classes: list[ParsedClass] = []
    functions: list[ParsedFunction] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            s, e, src = _slice_source(lines, node)
            qual = f"{module_name}.{node.name}"
            functions.append(
                ParsedFunction(
                    id=f"{rel_path}::{node.name}",
                    name=node.name,
                    qualname=qual,
                    file_path=rel_path,
                    class_id=None,
                    signature=_format_signature(node),
                    docstring=ast.get_docstring(node) or "",
                    source=src,
                    is_method=False,
                    is_async=isinstance(node, ast.AsyncFunctionDef),
                    start_line=s,
                    end_line=e,
                    raw_calls=_extract_raw_calls(node)
                )
            )

        elif isinstance(node, ast.ClassDef):
            cs, ce, csrc = _slice_source(lines, node)
            class_id = f"{rel_path}::{node.name}"
            bases = [ast.unparse(b) for b in node.bases]

            method_ranges = [
                (m.lineno, getattr(m, "end_lineno", m.lineno))
                for m in node.body
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]

            header_lines = []
            for ln in range(cs, ce + 1):
                if not any(ms <= ln <= me for ms, me in method_ranges):
                    header_lines.append(lines[ln - 1])

            classes.append(
                ParsedClass(
                    id=class_id,
                    name=node.name,
                    file_path=rel_path,
                    bases=bases,
                    docstring=ast.get_docstring(node) or "",
                    source="\n".join(header_lines).strip() or csrc[:800],
                    start_line=cs,
                    end_line=ce,
                )
            )

            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    ms, me, msrc = _slice_source(lines, item)
                    qual = f"{module_name}.{node.name}.{item.name}"
                    functions.append(
                        ParsedFunction(
                            id=f"{rel_path}::{node.name}.{item.name}",
                            name=item.name,
                            qualname=qual,
                            file_path=rel_path,
                            class_id=class_id,
                            signature=_format_signature(item),
                            docstring=ast.get_docstring(item) or "",
                            source=msrc,
                            is_method=True,
                            is_async=isinstance(item, ast.AsyncFunctionDef),
                            start_line=ms,
                            end_line=me,
                            raw_calls=_extract_raw_calls(item),
                        )
                    )

    module_code = source if (not classes and not functions) else ""
    return ParsedCodeFile(
        file_path=rel_path,
        kind=kind,
        module_name=module_name,
        docstring=module_doc,
        imports_text="\n".join(import_lines),
        module_code=module_code,
        imported_modules=list(dict.fromkeys(imported_modules)),
        imported_symbols=imported_symbols,
        classes=classes,
        functions=functions,
    )
