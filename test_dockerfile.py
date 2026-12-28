"""The image must contain every local module server.py needs at startup.

`docker build` succeeds when one is missing; the container then dies on import.
"""

import ast
from pathlib import Path

TEMPLATE_DIR = Path(__file__).parent


def _local_modules(entrypoint: str) -> set[str]:
    """Files in the template directory that `entrypoint` imports, transitively."""
    seen: set[str] = set()
    pending = [entrypoint]
    while pending:
        filename = pending.pop()
        if filename in seen:
            continue
        seen.add(filename)
        tree = ast.parse((TEMPLATE_DIR / filename).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                candidate = f"{name.split('.')[0]}.py"
                if (TEMPLATE_DIR / candidate).is_file():
                    pending.append(candidate)
    return seen


def _copied_files() -> set[str]:
    """Source arguments of every COPY instruction in the Dockerfile."""
    dockerfile = (TEMPLATE_DIR / "Dockerfile").read_text(encoding="utf-8")
    copied: set[str] = set()
    for line in dockerfile.splitlines():
        tokens = line.split()
        if tokens and tokens[0] == "COPY":
            copied.update(tokens[1:-1])
    return copied


def test_dockerfile_copies_every_local_module_server_imports():
    needed = _local_modules("server.py")

    # Guards against the walk itself finding nothing and passing vacuously.
    assert {"server.py", "auth.py", "fly_replay.py"} <= needed
    assert needed - _copied_files() == set()
