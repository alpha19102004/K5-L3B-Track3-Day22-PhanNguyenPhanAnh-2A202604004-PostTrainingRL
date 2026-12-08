"""Execute the supplied CPU math notebook without installing Jupyter."""

from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys


def main():
    repo_root = Path(__file__).resolve().parents[1]
    source = repo_root / "notebooks" / "00_math_cpu.ipynb"
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    work = repo_root / ".work"
    work.mkdir(exist_ok=True)
    notebook_copy = work / source.name
    shutil.copyfile(source, notebook_copy)
    notebook = json.loads(notebook_copy.read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__", "__file__": str(notebook_copy)}
    captured = io.StringIO()
    previous_directory = Path.cwd()
    previous_import_path = sys.path.copy()
    executed = 0
    try:
        os.chdir(repo_root)
        with redirect_stdout(captured):
            for index, cell in enumerate(notebook["cells"]):
                if cell["cell_type"] != "code":
                    continue
                code = "".join(cell["source"])
                exec(compile(code, f"{notebook_copy}:cell-{index}", "exec"), namespace)
                executed += 1
    finally:
        os.chdir(previous_directory)
        sys.path[:] = previous_import_path
    after = hashlib.sha256(source.read_bytes()).hexdigest()
    if before != after:
        raise RuntimeError("The frozen source notebook changed during execution")
    output = (f"Source: notebooks/{source.name}\nSHA-256: {before}\n"
              f"Code cells executed: {executed}\n\n{captured.getvalue()}")
    destination = repo_root / "submission" / "cpu_math_output.txt"
    destination.write_text(output, encoding="utf-8")
    print(output, end="")
    print("Saved: submission/cpu_math_output.txt")


if __name__ == "__main__":
    main()
