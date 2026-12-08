"""Shared paths and data helpers for the MaintiDoc stages."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MANUAL = DATA / "Manuel_Maintenance_SAN_Projet_Integrateur.pdf"
EXTRACTION = DATA / "maintidoc_san_extraction"
QDRANT = EXTRACTION / "indices" / "qdrant"
EVALUATION = EXTRACTION / "evaluation"
STATE = Path(os.environ.get("MAINTIDOC_STATE_DIR", EXTRACTION / "maintenance")).resolve()
DEMO_DATABASE = STATE / "demo.sqlite3"
DOC_ID = "SAN-MAN-001"
TEXT_MODEL = "BAAI/bge-m3"
IMAGE_MODEL = "sentence-transformers/clip-ViT-B-32"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def diagram_file(stored_path):
    """Resolve an indexed image inside the extracted-diagrams directory."""
    path = (DATA / str(stored_path).replace("\\", "/")).resolve()
    if not path.is_relative_to((EXTRACTION / "images").resolve()) or not path.is_file():
        raise ValueError("The indexed diagram is unavailable.")
    if path.stat().st_size > 4 * 1024 * 1024:
        raise ValueError("The diagram exceeds the 4 MiB input limit.")
    return path
