"""Document ingestion, inventory, chunking, and persistent FAISS retrieval."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field
from pypdf import PdfReader

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf", ".csv"}
_REPO_ROOT = Path(__file__).resolve().parents[1]


def portable_docs_root(docs_dir: Path | str) -> str:
    """Return a portable string for `docs_dir` (relative to repo root or directory name only)."""
    raw = Path(docs_dir)
    if not raw.is_absolute():
        parts = [p for p in raw.parts if p not in {"", "."}]
        if parts and parts[0] != "..":
            return Path(*parts).as_posix()
    try:
        resolved = raw.resolve()
        if resolved.is_relative_to(_REPO_ROOT):
            rel = resolved.relative_to(_REPO_ROOT).as_posix()
            return rel if rel and rel != "." else resolved.name
    except OSError:
        pass
    return raw.name or "docs"


def relative_to_docs(path: Path | str, docs_root: Path | str | None) -> str:
    """Store `path` relative to `docs_root`; fall back strictly to filename (never absolute)."""
    p = Path(path)
    if docs_root is not None:
        try:
            rel = p.resolve().relative_to(Path(docs_root).resolve()).as_posix()
            if rel and rel != ".":
                return rel
        except (OSError, ValueError):
            pass
    if not p.is_absolute():
        posix = p.as_posix()
        if posix and not posix.startswith(".."):
            return posix
    return p.name


def resolve_docs_dir(
    docs_dir_hint: Path | str | None = None,
    *,
    docs_root: str = "",
    run_dir: Path | str | None = None,
) -> Path | None:
    """Re-anchor a documents directory from `--docs` override, `docs_root`, or run metadata."""
    candidates: list[Path] = []
    if docs_dir_hint is not None and str(docs_dir_hint).strip():
        hint_p = Path(str(docs_dir_hint).strip())
        candidates.append(hint_p)
        if not hint_p.is_absolute():
            candidates.append(_REPO_ROOT / hint_p)
    for root_str in (str(docs_root or "").strip(),):
        if root_str:
            rp = Path(root_str)
            candidates.append(rp)
            if not rp.is_absolute():
                candidates.append(_REPO_ROOT / rp)
            if run_dir is not None:
                rdir = Path(run_dir)
                candidates.extend(
                    [
                        rdir / rp,
                        rdir.parent / rp,
                        rdir.parent.parent / rp,
                        rdir.parent / rp.name,
                    ]
                )
    if run_dir is not None:
        rdir = Path(run_dir)
        candidates.extend([rdir / "uploads", rdir / "docs"])

    for cand in candidates:
        try:
            if cand.is_dir():
                return cand
        except OSError:
            continue
    return None


def reanchor_csv_paths(
    docs_root: Path | str | None,
    csv_entries: Sequence[Path | str] | None,
) -> list[Path]:
    """Resolve stored relative CSV references against `docs_root` safely."""
    resolved: list[Path] = []
    seen: set[str] = set()
    root_path = Path(docs_root) if docs_root is not None else None
    for item in csv_entries or []:
        p = Path(item)
        chosen: Path | None = None
        if root_path is not None and root_path.is_dir():
            if not p.is_absolute() and (root_path / p).is_file():
                chosen = root_path / p
            elif (root_path / p.name).is_file():
                chosen = root_path / p.name
            else:
                matches = sorted(root_path.rglob(p.name))
                if matches:
                    chosen = matches[0]
        if chosen is None and p.is_file():
            chosen = p
        if chosen is not None:
            key = str(chosen)
            if key not in seen:
                seen.add(key)
                resolved.append(chosen)
    return resolved


class EmbedderProtocol(Protocol):
    """Minimal embedding interface satisfied by LLMClient and LangChain embeddings."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


class FileInventoryItem(BaseModel):
    """Summary metadata for a single file discovered in a document folder."""

    filename: str
    relative_path: str
    format: str
    size_bytes: int
    readable: bool
    page_count: int | None = None
    row_count: int | None = None
    headings: list[str] = Field(default_factory=list)
    csv_columns: list[str] = Field(default_factory=list)
    first_chunk_preview: str = ""
    char_count: int = 0
    warning: str | None = None


class DocInventory(BaseModel):
    """Aggregate document inventory used by intake, generator, and reporting."""

    docs_dir: str
    docs_root: str = ""
    files: list[FileInventoryItem] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    csv_paths: list[str] = Field(default_factory=list)
    total_files: int = 0
    readable_files: int = 0
    total_chars: int = 0
    avg_doc_chars: float = 0.0


@dataclass
class RetrievedChunk:
    """Single retrieved document chunk with cosine similarity score in [0.0, 1.0]."""

    chunk: Document
    score: float


def _read_text_with_fallback(path: Path) -> tuple[str, str | None]:
    raw = path.read_bytes()
    for encoding in ("utf-8", "utf-8-sig"):
        try:
            return raw.decode(encoding), None
        except UnicodeDecodeError:
            continue
    return (
        raw.decode("latin-1", errors="replace"),
        f"Decoded '{path.name}' with latin-1 fallback.",
    )


def _extract_headings(text: str, ext: str) -> list[str]:
    headings: list[str] = []
    if ext in {".md", ".markdown"}:
        for line in text.splitlines():
            match = re.match(r"^\s{0,3}#{1,4}\s+(.+?)\s*#*$", line)
            if match:
                headings.append(match.group(1).strip())
    else:
        for line in text.splitlines():
            stripped = line.strip()
            if re.match(r"^(?:Section|Chapter|Part)\s+\d+[:.\s-].+$", stripped, re.I):
                headings.append(stripped)
            elif len(stripped) <= 80 and stripped.endswith(":") and len(stripped.split()) <= 8:
                headings.append(stripped[:-1])
    seen: set[str] = set()
    unique: list[str] = []
    for h in headings:
        if h not in seen:
            seen.add(h)
            unique.append(h)
    return unique[:30]


def _format_csv_rows(headers: list[str], rows: list[list[str]], start_row: int = 1) -> str:
    header_line = "Columns: " + ", ".join(headers)
    formatted_lines = [header_line]
    for offset, row in enumerate(rows):
        row_num = start_row + offset
        pairs = []
        for idx, col in enumerate(headers):
            val = row[idx].strip() if idx < len(row) else ""
            pairs.append(f"{col}={val}")
        formatted_lines.append(f"Row {row_num}: " + " | ".join(pairs))
    return "\n".join(formatted_lines)


def _load_csv_file(
    path: Path, rel_path: str
) -> tuple[list[Document], list[str], dict[str, Any]]:
    warnings: list[str] = []
    text, enc_warn = _read_text_with_fallback(path)
    if enc_warn:
        warnings.append(enc_warn)
    if not text.strip():
        msg = f"Skipped empty CSV file: {rel_path}"
        return [], [msg], {"readable": False, "warning": msg}

    reader = csv.reader(io.StringIO(text))
    all_rows = [row for row in reader if any(cell.strip() for cell in row)]
    if len(all_rows) < 2:
        msg = f"Skipped CSV without data rows: {rel_path}"
        return [], [msg], {"readable": False, "warning": msg}

    headers = [h.strip() for h in all_rows[0]]
    data_rows = all_rows[1:]
    formatted = _format_csv_rows(headers, data_rows, start_row=1)
    doc = Document(
        page_content=formatted,
        metadata={
            "source": rel_path,
            "filename": path.name,
            "format": "csv",
            "columns": headers,
            "row_count": len(data_rows),
            "csv_path": rel_path,
        },
    )
    info = {
        "readable": True,
        "columns": headers,
        "row_count": len(data_rows),
        "headings": [],
        "char_count": len(formatted),
        "preview": formatted[:240],
    }
    return [doc], warnings, info


def _load_pdf_file(
    path: Path, rel_path: str
) -> tuple[list[Document], list[str], dict[str, Any]]:
    warnings: list[str] = []
    try:
        reader = PdfReader(str(path))
        total_pages = len(reader.pages)
    except Exception as exc:
        msg = f"Skipped corrupted or unreadable PDF '{rel_path}': {type(exc).__name__}: {exc}"
        logger.warning("%s", msg)
        return [], [msg], {"readable": False, "warning": msg}

    if total_pages == 0:
        msg = f"Skipped zero-page PDF: {rel_path}"
        return [], [msg], {"readable": False, "warning": msg}

    docs: list[Document] = []
    total_chars = 0
    first_preview = ""
    for page_idx, page in enumerate(reader.pages, start=1):
        try:
            page_text = (page.extract_text() or "").strip()
        except Exception as exc:
            warnings.append(
                f"Failed extracting text from '{rel_path}' page {page_idx}: {exc}"
            )
            continue
        if not page_text:
            continue
        if not first_preview:
            first_preview = page_text[:240]
        total_chars += len(page_text)
        docs.append(
            Document(
                page_content=page_text,
                metadata={
                    "source": rel_path,
                    "filename": path.name,
                    "format": "pdf",
                    "page": page_idx,
                    "total_pages": total_pages,
                },
            )
        )

    if not docs:
        msg = (
            f"Skipped scanned or image-only PDF with no extractable text: {rel_path} "
            f"({total_pages} pages)."
        )
        logger.warning("%s", msg)
        return (
            [],
            [msg],
            {"readable": False, "page_count": total_pages, "warning": msg},
        )

    info = {
        "readable": True,
        "page_count": total_pages,
        "headings": _extract_headings(docs[0].page_content, ".txt"),
        "char_count": total_chars,
        "preview": first_preview,
    }
    return docs, warnings, info


def load_documents(docs_dir: Path | str) -> tuple[list[Document], list[str]]:
    """Load all supported documents in a directory, skipping empty/corrupt files with warnings."""
    root = Path(docs_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Documents directory not found: {root}")

    all_docs: list[Document] = []
    warnings: list[str] = []
    seen_hashes: dict[str, str] = {}

    files = sorted(
        (p for p in root.rglob("*") if p.is_file() and not p.name.startswith(".")),
        key=lambda p: p.relative_to(root).as_posix(),
    )

    for path in files:
        ext = path.suffix.lower()
        rel_path = path.relative_to(root).as_posix()
        if ext not in SUPPORTED_EXTENSIONS:
            continue

        if path.stat().st_size == 0:
            msg = f"Skipped empty file: {rel_path}"
            logger.warning("%s", msg)
            warnings.append(msg)
            continue

        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen_hashes:
            msg = f"Skipped duplicate file '{rel_path}' (identical content to '{seen_hashes[digest]}')."
            logger.warning("%s", msg)
            warnings.append(msg)
            continue
        seen_hashes[digest] = rel_path

        if ext == ".csv":
            docs, w, _ = _load_csv_file(path, rel_path)
            all_docs.extend(docs)
            warnings.extend(w)
        elif ext == ".pdf":
            docs, w, _ = _load_pdf_file(path, rel_path)
            all_docs.extend(docs)
            warnings.extend(w)
        else:
            text, enc_warn = _read_text_with_fallback(path)
            if enc_warn:
                warnings.append(enc_warn)
            stripped = text.strip()
            if not stripped:
                msg = f"Skipped whitespace-only file: {rel_path}"
                logger.warning("%s", msg)
                warnings.append(msg)
                continue
            all_docs.append(
                Document(
                    page_content=stripped,
                    metadata={
                        "source": rel_path,
                        "filename": path.name,
                        "format": ext.lstrip("."),
                    },
                )
            )

    return all_docs, warnings


def build_inventory(docs_dir: Path | str) -> DocInventory:
    """Build a structured inventory of all files in `docs_dir` with previews and warnings."""
    root = Path(docs_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Documents directory not found: {root}")

    items: list[FileInventoryItem] = []
    warnings: list[str] = []
    csv_paths: list[str] = []
    seen_hashes: dict[str, str] = {}

    files = sorted(
        (p for p in root.rglob("*") if p.is_file() and not p.name.startswith(".")),
        key=lambda p: p.relative_to(root).as_posix(),
    )

    for path in files:
        ext = path.suffix.lower()
        rel_path = path.relative_to(root).as_posix()
        size_bytes = path.stat().st_size
        if ext not in SUPPORTED_EXTENSIONS:
            continue

        if size_bytes == 0:
            msg = f"Skipped empty file: {rel_path}"
            warnings.append(msg)
            items.append(
                FileInventoryItem(
                    filename=path.name,
                    relative_path=rel_path,
                    format=ext.lstrip("."),
                    size_bytes=0,
                    readable=False,
                    warning=msg,
                )
            )
            continue

        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen_hashes:
            msg = f"Skipped duplicate file '{rel_path}' (identical content to '{seen_hashes[digest]}')."
            warnings.append(msg)
            items.append(
                FileInventoryItem(
                    filename=path.name,
                    relative_path=rel_path,
                    format=ext.lstrip("."),
                    size_bytes=size_bytes,
                    readable=False,
                    warning=msg,
                )
            )
            continue
        seen_hashes[digest] = rel_path

        if ext == ".csv":
            docs, w, info = _load_csv_file(path, rel_path)
            warnings.extend(w)
            if docs:
                csv_paths.append(rel_path)
            items.append(
                FileInventoryItem(
                    filename=path.name,
                    relative_path=rel_path,
                    format="csv",
                    size_bytes=size_bytes,
                    readable=bool(info.get("readable")),
                    row_count=info.get("row_count"),
                    csv_columns=list(info.get("columns", [])),
                    first_chunk_preview=str(info.get("preview", "")),
                    char_count=int(info.get("char_count", 0)),
                    warning=info.get("warning"),
                )
            )
        elif ext == ".pdf":
            docs, w, info = _load_pdf_file(path, rel_path)
            warnings.extend(w)
            items.append(
                FileInventoryItem(
                    filename=path.name,
                    relative_path=rel_path,
                    format="pdf",
                    size_bytes=size_bytes,
                    readable=bool(info.get("readable")),
                    page_count=info.get("page_count"),
                    headings=list(info.get("headings", [])),
                    first_chunk_preview=str(info.get("preview", "")),
                    char_count=int(info.get("char_count", 0)),
                    warning=info.get("warning"),
                )
            )
        else:
            text, enc_warn = _read_text_with_fallback(path)
            if enc_warn:
                warnings.append(enc_warn)
            stripped = text.strip()
            if not stripped:
                msg = f"Skipped whitespace-only file: {rel_path}"
                warnings.append(msg)
                items.append(
                    FileInventoryItem(
                        filename=path.name,
                        relative_path=rel_path,
                        format=ext.lstrip("."),
                        size_bytes=size_bytes,
                        readable=False,
                        warning=msg,
                    )
                )
                continue
            items.append(
                FileInventoryItem(
                    filename=path.name,
                    relative_path=rel_path,
                    format=ext.lstrip("."),
                    size_bytes=size_bytes,
                    readable=True,
                    headings=_extract_headings(stripped, ext),
                    first_chunk_preview=stripped[:240],
                    char_count=len(stripped),
                )
            )

    readable_items = [i for i in items if i.readable]
    total_chars = sum(i.char_count for i in readable_items)
    avg_chars = (total_chars / len(readable_items)) if readable_items else 0.0

    portable_root = portable_docs_root(root)
    return DocInventory(
        docs_dir=portable_root,
        docs_root=portable_root,
        files=items,
        warnings=warnings,
        csv_paths=csv_paths,
        total_files=len(items),
        readable_files=len(readable_items),
        total_chars=total_chars,
        avg_doc_chars=round(avg_chars, 2),
    )


def _chunk_csv_document(
    doc: Document, chunk_size: int, rows_per_chunk: int
) -> list[Document]:
    lines = doc.page_content.splitlines()
    if not lines:
        return []
    header_line = lines[0]
    row_lines = [ln for ln in lines[1:] if ln.strip()]
    if not row_lines:
        meta = dict(doc.metadata)
        meta["row_range"] = "0-0"
        meta["chunk_id"] = f"{meta['source']}#r0-0#c0"
        return [Document(page_content=header_line, metadata=meta)]

    chunks: list[Document] = []
    buf: list[str] = []
    start_row = 1
    current_row = 1

    def _flush(group: list[str], s_row: int, e_row: int) -> None:
        if not group:
            return
        content = header_line + "\n" + "\n".join(group)
        meta = dict(doc.metadata)
        row_range = f"{s_row}-{e_row}"
        meta["row_range"] = row_range
        meta["chunk_id"] = f"{meta['source']}#r{row_range}#c{len(chunks)}"
        chunks.append(Document(page_content=content, metadata=meta))

    for row_line in row_lines:
        candidate_len = len(header_line) + sum(len(x) + 1 for x in buf) + len(row_line) + 1
        if buf and (len(buf) >= rows_per_chunk or candidate_len > chunk_size):
            _flush(buf, start_row, current_row - 1)
            buf = [row_line]
            start_row = current_row
        else:
            buf.append(row_line)
        current_row += 1

    _flush(buf, start_row, current_row - 1)
    return chunks


def chunk_documents(
    docs: list[Document],
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    csv_rows_per_chunk: int = 10,
) -> list[Document]:
    """Split documents into non-empty metadata-preserving chunks with deterministic IDs."""
    if chunk_size < 20:
        raise ValueError("chunk_size must be >= 20")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")
    if csv_rows_per_chunk < 1:
        raise ValueError("csv_rows_per_chunk must be >= 1")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[Document] = []
    source_counters: dict[str, int] = {}

    for doc in docs:
        text = doc.page_content.strip()
        if not text:
            continue
        fmt = doc.metadata.get("format", "")
        source = str(doc.metadata.get("source", "unknown"))

        if fmt == "csv":
            chunks.extend(_chunk_csv_document(doc, chunk_size, csv_rows_per_chunk))
            continue

        pieces = [p.strip() for p in splitter.split_text(text) if p.strip()]
        if not pieces:
            pieces = [text]

        page = doc.metadata.get("page")
        prefix = f"{source}#p{page}" if page is not None else source

        for piece in pieces:
            idx = source_counters.get(prefix, 0)
            source_counters[prefix] = idx + 1
            meta = dict(doc.metadata)
            meta["chunk_id"] = f"{prefix}#c{idx}"
            chunks.append(Document(page_content=piece, metadata=meta))

    return chunks


def _embed_batch(embedder: Any, texts: list[str]) -> list[list[float]]:
    if hasattr(embedder, "embed_texts"):
        return embedder.embed_texts(texts)
    if hasattr(embedder, "embed_documents"):
        return embedder.embed_documents(texts)
    raise TypeError("Embedder must provide embed_texts() or embed_documents().")


def _embed_one(embedder: Any, text: str) -> list[float]:
    if hasattr(embedder, "embed_query"):
        return [float(x) for x in embedder.embed_query(text)]
    if hasattr(embedder, "embed_texts"):
        vecs = embedder.embed_texts([text])
        return [float(x) for x in vecs[0]]
    raise TypeError("Embedder must provide embed_query() or embed_texts().")


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / norms).astype("float32")


@dataclass
class RAGIndex:
    """Persistent local FAISS cosine-similarity index over chunked Documents."""

    chunks: list[Document]
    index: faiss.IndexFlatIP | None
    embeddings: Any
    warnings: list[str] = field(default_factory=list)
    csv_paths: list[Path] = field(default_factory=list)
    docs_root: Path | None = None
    chunk_size: int = 500
    chunk_overlap: int = 50
    _query_vec_cache: dict[str, list[float]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _cache_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )

    @classmethod
    def from_directory(
        cls,
        docs_dir: Path | str,
        *,
        embeddings: Any,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        csv_rows_per_chunk: int = 10,
    ) -> "RAGIndex":
        root_path = Path(docs_dir).resolve()
        docs, warnings = load_documents(root_path)
        chunks = chunk_documents(
            docs,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            csv_rows_per_chunk=csv_rows_per_chunk,
        )
        raw_csv_rels = sorted(
            {
                str(d.metadata["csv_path"])
                for d in docs
                if d.metadata.get("format") == "csv" and "csv_path" in d.metadata
            }
        )
        csv_paths = reanchor_csv_paths(root_path, raw_csv_rels)
        return cls.from_chunks(
            chunks=chunks,
            embeddings=embeddings,
            warnings=warnings,
            csv_paths=csv_paths,
            docs_root=root_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    @classmethod
    def from_chunks(
        cls,
        chunks: list[Document],
        *,
        embeddings: Any,
        warnings: list[str] | None = None,
        csv_paths: list[Path] | None = None,
        docs_root: Path | None = None,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ) -> "RAGIndex":
        if not chunks:
            return cls(
                chunks=[],
                index=None,
                embeddings=embeddings,
                warnings=list(warnings or []),
                csv_paths=list(csv_paths or []),
                docs_root=docs_root,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

        texts = [c.page_content for c in chunks]
        vectors = _embed_batch(embeddings, texts)
        if len(vectors) != len(chunks):
            raise RuntimeError(
                f"Embedding count mismatch: got {len(vectors)} for {len(chunks)} chunks."
            )
        mat = _l2_normalize(np.array(vectors, dtype="float32"))
        index = faiss.IndexFlatIP(mat.shape[1])
        index.add(mat)
        return cls(
            chunks=list(chunks),
            index=index,
            embeddings=embeddings,
            warnings=list(warnings or []),
            csv_paths=list(csv_paths or []),
            docs_root=docs_root,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        score_threshold: float = 0.0,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k chunks matching `query` with similarity >= `score_threshold`."""
        if not query.strip() or self.index is None or not self.chunks or top_k <= 0:
            return []

        with self._cache_lock:
            q_vec = self._query_vec_cache.get(query)
        if q_vec is None:
            q_vec = _embed_one(self.embeddings, query)
            with self._cache_lock:
                self._query_vec_cache[query] = list(q_vec)
        q_mat = _l2_normalize(np.array([q_vec], dtype="float32"))
        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(q_mat, k)

        results: list[RetrievedChunk] = []
        for raw_score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            clamped = max(0.0, min(1.0, float(raw_score)))
            if clamped >= score_threshold:
                results.append(RetrievedChunk(chunk=self.chunks[idx], score=clamped))
        return results

    def save(self, directory: Path | str) -> Path:
        """Persist FAISS index and JSON metadata safely (no pickle)."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        if self.index is not None:
            faiss.write_index(self.index, str(out_dir / "index.faiss"))
        serialized_chunks = []
        for c in self.chunks:
            meta_copy = dict(c.metadata)
            if "csv_path" in meta_copy:
                meta_copy["csv_path"] = relative_to_docs(meta_copy["csv_path"], self.docs_root)
            serialized_chunks.append({"page_content": c.page_content, "metadata": meta_copy})
        (out_dir / "chunks.json").write_text(
            json.dumps(serialized_chunks, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        meta = {
            "warnings": self.warnings,
            "docs_root": portable_docs_root(self.docs_root) if self.docs_root is not None else "",
            "csv_paths": [relative_to_docs(p, self.docs_root) for p in self.csv_paths],
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "has_index": self.index is not None,
        }
        (out_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return out_dir

    @classmethod
    def load(
        cls,
        directory: Path | str,
        *,
        embeddings: Any,
        docs_dir: Path | str | None = None,
    ) -> "RAGIndex":
        """Load persisted FAISS index and JSON metadata, re-anchoring paths from `docs_dir` or `docs_root`."""
        in_dir = Path(directory)
        meta = json.loads((in_dir / "meta.json").read_text(encoding="utf-8"))
        anchored_root = resolve_docs_dir(
            docs_dir,
            docs_root=str(meta.get("docs_root") or ""),
            run_dir=in_dir.parent,
        )
        chunks_raw = json.loads((in_dir / "chunks.json").read_text(encoding="utf-8"))
        chunks = [
            Document(page_content=item["page_content"], metadata=item["metadata"])
            for item in chunks_raw
        ]
        raw_csv_entries = list(meta.get("csv_paths", []))
        reanchored_csvs = reanchor_csv_paths(anchored_root, raw_csv_entries)
        index_path = in_dir / "index.faiss"
        index = (
            faiss.read_index(str(index_path))
            if meta.get("has_index") and index_path.exists()
            else None
        )
        return cls(
            chunks=chunks,
            index=index,
            embeddings=embeddings,
            warnings=list(meta.get("warnings", [])),
            csv_paths=reanchored_csvs,
            docs_root=anchored_root,
            chunk_size=int(meta.get("chunk_size", 500)),
            chunk_overlap=int(meta.get("chunk_overlap", 50)),
        )
