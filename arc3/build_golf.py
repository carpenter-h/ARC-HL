"""Link the readable policies into one importable NumPy-only file."""

import ast
from pathlib import Path

import python_minifier

ROOT = Path(__file__).parent


def build():
    objects = ast.parse((ROOT.parent / "arc_heuristic/objects.py").read_text())
    body = [
        n
        for n in objects.body
        if isinstance(n, ast.FunctionDef) and n.name == "_components"
    ]
    for name in (
        "wires",
        "symbols",
        "rings",
        "fluid",
        "program",
        "expand",
        "pivot",
        "shift",
        "arms",
        "mirror",
        "toss",
        "echoes",
        "join",
        "paint",
        "pegs",
        "spells",
        "cargo",
        "beam",
        "gather",
        "connect",
        "bridges",
        "floatup",
        "beads",
        "agent",
    ):
        for node in ast.parse((ROOT / f"{name}.py").read_text()).body:
            if isinstance(node, ast.ImportFrom) and (
                node.level or node.module == "arc_heuristic.objects"
            ):
                continue
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                continue
            body.append(node)
    source = ast.unparse(ast.Module(body=body, type_ignores=[]))
    code = python_minifier.minify(
        source,
        rename_globals=True,
        preserve_globals=["play"],
        remove_literal_statements=True,
    )
    compile(code, "golf.py", "exec")
    return "# fmt: off\n# ruff: noqa\n" + code


if __name__ == "__main__":
    data = build().encode()
    (ROOT / "golf.py").write_bytes(data)
    print(f"golf.py {len(data)} bytes")
