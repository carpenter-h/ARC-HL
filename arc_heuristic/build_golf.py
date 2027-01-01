"""Package the DSL and search as a Python file and a zipapp."""

from pathlib import Path
from textwrap import indent
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import python_minifier

ROOT = Path(__file__).parent


def build():
    solver = (ROOT / "solver.py").read_text()
    prefix, rest = solver.split("if __package__:", 1)
    body = rest.split("    import dsl", 1)[1].lstrip()
    primitives = (ROOT / "dsl.py").read_text()
    source = (
        primitives[: primitives.index("def orient")]
        + prefix
        + "\nclass dsl:\n"
        + indent(primitives[primitives.index("def orient") :], "    ")
        + "\n"
        + body
    )
    code = python_minifier.minify(
        source, remove_annotations=False, rename_globals=False
    )
    compile(code, "golf.py", "exec")
    return "# fmt: off\n# ruff: noqa\n" + code


if __name__ == "__main__":
    data = build().encode()
    (ROOT / "golf.py").write_bytes(data)
    with ZipFile(ROOT / "golf.pyz", "w") as archive:
        archive.writestr(ZipInfo("__main__.py"), data, ZIP_DEFLATED, compresslevel=9)
