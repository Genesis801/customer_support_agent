
import hashlib
import json

from pathlib import Path

from app.config.settings import settings


MANIFEST_PATH = settings.FAISS_INDEX_PATH / "manifest.json"


def calculate_file_hash(file_path: Path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        # Read the file in small blocks
        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha256.update(block)

    return sha256.hexdigest()


def get_current_manifest():

    policy_directory = settings.PDF_PATH.parent

    # Find all PDFs in the policy directory
    pdf_files = sorted(
        file for file in policy_directory.iterdir()
        if file.is_file() and file.suffix.lower() == ".pdf"
    )

    manifest = {}

    for pdf in pdf_files:

        manifest[pdf.name] = calculate_file_hash(pdf)

    return manifest


def index_needs_update():

    # First check if the index exists
    index_file = settings.FAISS_INDEX_PATH / "index.faiss"
    metadata_file = settings.FAISS_INDEX_PATH / "index.pkl"

    if not index_file.exists() or not metadata_file.exists():
        return True

    # If manifest does not exist, rebuild
    if not MANIFEST_PATH.exists():
        return True

    # Load previous manifest
    with open(MANIFEST_PATH, "r") as file:
        previous_manifest = json.load(file)

    # Calculate current document fingerprints
    current_manifest = get_current_manifest()

    # Compare old and new fingerprints
    return current_manifest != previous_manifest


def save_manifest():

    current_manifest = get_current_manifest()

    settings.FAISS_INDEX_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(MANIFEST_PATH, "w") as file:

        json.dump(
            current_manifest,
            file,
            indent=4
        )
