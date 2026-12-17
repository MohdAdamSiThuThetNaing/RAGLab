"""Load PDF / Markdown / text files and split them into overlapping, paragraph-aware chunks."""
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from .config import settings

SUPPORTED = {".pdf", ".md", ".txt"}


@dataclass
class Chunk:
    id: str
    doc: str
    page: int
    text: str


def load_pages(path: Path) -> list[tuple[int, str]]:
    """Return [(page_number, text)]. Text files count as a single page."""
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return [(i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages)]
    return [(1, path.read_text(encoding="utf-8", errors="ignore"))]


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Greedy paragraph packing; long paragraphs are hard-split. Adds a character overlap
    from the previous chunk so facts on a boundary are not lost."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    pieces: list[str] = []
    for p in paras:
        while len(p) > size:
            cut = p.rfind(". ", 0, size)
            cut = cut + 1 if cut > size // 2 else size
            pieces.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            pieces.append(p)

    chunks, buf = [], ""
    for piece in pieces:
        if buf and len(buf) + len(piece) + 2 > size:
            chunks.append(buf)
            tail = buf[-overlap:]
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail
            buf = f"{tail} {piece}" if overlap else piece
        else:
            buf = f"{buf}\n\n{piece}" if buf else piece
    if buf:
        chunks.append(buf)
    return chunks


def chunk_files(paths: list[Path]) -> list[Chunk]:
    out: list[Chunk] = []
    for path in paths:
        if path.suffix.lower() not in SUPPORTED:
            continue
        for page, text in load_pages(path):
            for i, piece in enumerate(split_text(text, settings.chunk_size, settings.chunk_overlap)):
                cid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{path.name}:{page}:{i}"))
                out.append(Chunk(id=cid, doc=path.name, page=page, text=piece))
    return out
