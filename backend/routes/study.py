"""Study Center endpoints: list and serve markdown documents."""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from backend.paths import get_project_root, safe_child, bundled_runtime_root

router = APIRouter()

PROJECT_ROOT = get_project_root(Path(__file__).parent.parent.parent / "models-at-home")
STUDY_DIR = PROJECT_ROOT / "study_materials"


@router.get("/index")
def document_index(lang: str = Query("en")):
    """List available study documents."""
    documents = []

    if lang not in ("en", "ru"):
        raise HTTPException(400, "Unsupported language")
    paths = {}
    runtime = bundled_runtime_root()
    roots = ([runtime / 'study_materials'] if runtime else []) + [STUDY_DIR]
    for root in roots:
        lang_dir = safe_child(root, lang)
        if not lang_dir.exists():
            lang_dir = root / 'en'
        for file in sorted(lang_dir.rglob('*.md')):
            relative = str(file.relative_to(root))
            paths[relative] = {'name': file.stem.replace('_', ' ').replace('-', ' ').title(),
                               'path': relative, 'source': 'local'}
    documents = list(paths.values())

    return {"documents": documents}


@router.get("/document")
def get_document(path: str = Query(...)):
    """Get content of a specific document."""
    full_path = safe_child(STUDY_DIR, path)
    if full_path.suffix != ".md":
        raise HTTPException(400, "Expected a Markdown document")

    if not full_path.is_file():
        runtime = bundled_runtime_root()
        if runtime:
            full_path = safe_child(runtime / 'study_materials', path)
    if not full_path.is_file():
        raise HTTPException(404, "Document not found")

    content = full_path.read_text(encoding="utf-8")
    return {"content": content}
