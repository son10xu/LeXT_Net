"""Refresh the self-contained Kaggle notebook from the repository sources."""
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "src/kaggle/LeXT_Net_v2_Fold1_T4x2.ipynb"
FILES = [
    "LICENSE", "src/__init__.py", "src/models/__init__.py", "src/models/leXT_net.py",
    "src/datasets.py", "src/transforms.py", "src/crossval.py", "src/metrics.py",
    "ecg_comparison/__init__.py", "ecg_comparison/splits.py",
    "src/kaggle/__init__.py", "src/kaggle/data100.py",
    "src/kaggle/train.py", "src/kaggle/evaluate.py",
]


def refresh():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for name in FILES:
            data = (ROOT / name).read_bytes()
            if name.endswith(".py"):
                compile(data, name, "exec")
            archive.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
    digest = hashlib.sha256(buf.getvalue()).hexdigest()
    payload = base64.b64encode(buf.getvalue()).decode()
    nb = json.loads(NOTEBOOK.read_text())
    for field, value in (("SOURCE_HASH", digest), ("PACKAGE", payload)):
        lines = nb["cells"][2]["source"]
        index, = [i for i, line in enumerate(lines) if line.startswith(field + "=")]
        lines[index] = f"{field}={value!r}\n"
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"cell{i}", "exec")
            cell.update(outputs=[], execution_count=None)
    NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
    print(digest)


if __name__ == "__main__":
    refresh()
