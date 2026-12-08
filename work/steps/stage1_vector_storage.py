"""Stage 1. Build or inspect persistent text and image collections in Qdrant."""

import argparse
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from .project import DOC_ID, EXTRACTION, IMAGE_MODEL, MANUAL, QDRANT, ROOT, TEXT_MODEL
from .project import fingerprint, load_json, save_json


COLLECTIONS = {
    "text": ("san_text", TEXT_MODEL, 1024, "manifest.json"),
    "images": ("san_images", IMAGE_MODEL, 512, "images_manifest.json"),
}


def inspect_index(index=QDRANT, manual=MANUAL):
    """Verify both saved collection manifests, settings and point counts."""
    document_hash = fingerprint(manual)
    manifests = [load_json(index / item[3]) for item in COLLECTIONS.values()]
    summary = {}
    with closing(QdrantClient(path=str(index))) as client:
        for (name, model, size, _), manifest in zip(COLLECTIONS.values(), manifests, strict=True):
            expected = (name, model, size, document_hash)
            keys = ("collection_name", "embedding_model", "vector_dimensions", "document_sha256")
            if tuple(manifest.get(key) for key in keys) != expected:
                raise ValueError(f"{name}: saved settings do not match this manual or model.")
            params = client.get_collection(name).config.params.vectors
            count = client.count(name, exact=True).count
            if params.size != size or params.distance != models.Distance.COSINE or count != manifest["vector_count"]:
                raise ValueError(f"{name}: Qdrant does not match the collection manifest.")
            summary[name] = {"points": count, "dimensions": size}
    return summary


def text_vectors(records):
    from llama_index.core.schema import MetadataMode, TextNode
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    model = HuggingFaceEmbedding(model_name=TEXT_MODEL, device="cpu", embed_batch_size=1)
    texts = []
    for record in records:
        metadata = {key: record[key] for key in ("document_id", "page", "element_id", "modality")}
        texts.append(TextNode(text=record["text"], metadata=metadata).get_content(MetadataMode.EMBED))
    return model.get_text_embedding_batch(texts, show_progress=True)


def image_vectors(records, data_dir):
    from PIL import Image
    from sentence_transformers import SentenceTransformer

    pictures = []
    try:
        for record in records:
            path = data_dir / record["image_path"]
            if fingerprint(path) != record["image_sha256"]:
                raise ValueError(f"Re-extract the manual before indexing {path.name}.")
            with Image.open(path) as picture:
                pictures.append(picture.convert("RGB"))
        model = SentenceTransformer(IMAGE_MODEL, device="cpu")
        return model.encode(pictures, normalize_embeddings=True, show_progress_bar=True).tolist()
    finally:
        for picture in pictures:
            picture.close()


def index_collection(modality, index, extracted, manual):
    """Populate one collection inside a temporary index directory."""
    name, model, size, manifest_name = COLLECTIONS[modality]
    document_hash = fingerprint(manual)
    if modality == "text":
        source = load_json(extracted / "texts.json") + load_json(extracted / "tables.json")
        records = [record for record in source if record["text"].strip()]
    else:
        source = load_json(extracted / "images.json")
        records = [record for record in source if record["modality"] == "schema"]
    if not records or {item.get("document_sha256") for item in records} != {document_hash}:
        raise ValueError("Run Stage 0 to extract the current manual before building Qdrant.")

    vectors = text_vectors(records) if modality == "text" else image_vectors(records, extracted.parent)
    points = [
        models.PointStruct(
            id=str(uuid5(NAMESPACE_URL, f"{record['document_id']}:{record['element_id']}")),
            vector=vector,
            payload={**record, "embedding_model": model},
        )
        for record, vector in zip(records, vectors, strict=True)
    ]
    with closing(QdrantClient(path=str(index))) as client:
        client.create_collection(name, vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE))
        client.upsert(name, points=points, wait=True)
    save_json(index / manifest_name, {
        "schema_version": 1, "storage_backend": "qdrant-local", "collection_name": name,
        "document_id": DOC_ID, "document_sha256": document_hash, "embedding_model": model,
        "vector_dimensions": size, "vector_count": len(points),
    })


def build_index(index=QDRANT, extracted=EXTRACTION, manual=MANUAL):
    """Reuse a valid index or build an unpublished index with one model per process."""
    if index.exists():
        return inspect_index(index, manual)
    index.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".building-", dir=index.parent) as directory:
        staged = Path(directory) / "qdrant"
        for modality in COLLECTIONS:
            subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "-m", "steps.stage1_vector_storage",
                 modality, "--index", str(staged), "--extraction", str(extracted),
                 "--manual", str(manual)],
                check=True, cwd=ROOT,
            )
        summary = inspect_index(staged, manual)
        staged.rename(index)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "build", "text", "images"))
    parser.add_argument("--index", type=Path, default=QDRANT)
    parser.add_argument("--extraction", type=Path, default=EXTRACTION)
    parser.add_argument("--manual", type=Path, default=MANUAL)
    args = parser.parse_args()
    index, extraction, manual = args.index.resolve(), args.extraction.resolve(), args.manual.resolve()
    if args.action == "build":
        print(build_index(index, extraction, manual))
    elif args.action == "inspect":
        print(inspect_index(index, manual))
    else:
        index_collection(args.action, index, extraction, manual)


if __name__ == "__main__":
    main()
