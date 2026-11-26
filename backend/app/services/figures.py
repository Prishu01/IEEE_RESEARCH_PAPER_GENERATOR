"""
Figure Validation, Metadata Stripping, Storage & Auto-Numbering
─────────────────────────────────────────────────────────────
Security & formatting rules:
  - Accepts ONLY PNG and JPEG/JPG images validated by real magic bytes + Pillow verify()
    (never trusts the filename extension alone).
  - Enforces max 5 MB per image and max 10 figures per paper.
  - Strips EXIF / PNG text / XMP metadata by decoding pixel data into a fresh Image.
  - Saves uploaded files under data/figures/ with random UUID4 filenames.
  - Guards all path lookups so no file outside data/figures/ can ever be accessed.
  - Renumbers figures (Fig. 1, Fig. 2, ...) automatically in section order and
    updates in-text Fig. N references on reorder or removal.
"""

from __future__ import annotations

import io
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from app.schemas.paper import DraftSection

MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_FIGURES_PER_PAPER = 10

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
FIGURES_DIR = _PROJECT_ROOT / "data" / "figures"

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC = b"\xff\xd8\xff"

_FIG_REF_RE = re.compile(r"\b(Fig\.|Figure)\s*(\d+)\b", re.IGNORECASE)


def resolve_figure_path(filename: str) -> Path:
    """Resolve a filename strictly inside FIGURES_DIR, rejecting traversal attempts."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise ValueError("Invalid figure filename.")
    root = FIGURES_DIR.resolve()
    root.mkdir(parents=True, exist_ok=True)
    candidate = (root / filename).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError("Path traversal outside figures directory rejected.")
    return candidate


def _detect_real_image_format(raw_bytes: bytes) -> str:
    """Inspect magic bytes and Pillow decoder to confirm actual PNG or JPEG payload."""
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise ValueError(
            f"Image size exceeds maximum limit of 5 MB ({len(raw_bytes) / (1024 * 1024):.2f} MB)."
        )
    if len(raw_bytes) < 16:
        raise ValueError("File is empty or too small to be a valid PNG/JPG image.")

    is_png = raw_bytes.startswith(_PNG_MAGIC)
    is_jpg = raw_bytes.startswith(_JPEG_MAGIC)
    if not (is_png or is_jpg):
        raise ValueError("Unsupported file signature. Only real PNG and JPG/JPEG images are allowed.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt not in ("PNG", "JPEG"):
                raise ValueError(f"Unsupported decoded image format '{fmt}'. Only PNG and JPEG are allowed.")
            if is_png and fmt != "PNG":
                raise ValueError("Image header/body mismatch for PNG.")
            if is_jpg and fmt != "JPEG":
                raise ValueError("Image header/body mismatch for JPEG.")
            return fmt
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Corrupt or unreadable image file: {exc}") from exc


def strip_metadata_and_encode(raw_bytes: bytes) -> Tuple[bytes, str]:
    """
    Validate real PNG/JPEG bytes and re-encode pixels into a fresh Image with zero
    EXIF/IPTC/XMP/comment metadata chunks. Returns (clean_bytes, ext).
    """
    fmt = _detect_real_image_format(raw_bytes)
    with Image.open(io.BytesIO(raw_bytes)) as src:
        src.load()
        out_buf = io.BytesIO()
        if fmt == "PNG":
            target_mode = "RGBA" if src.mode in ("RGBA", "LA") or ("transparency" in src.info) else "RGB"
            converted = src.convert(target_mode)
            clean = Image.frombytes(converted.mode, converted.size, converted.tobytes())
            clean.save(out_buf, format="PNG", optimize=True)
            return out_buf.getvalue(), "png"

        # JPEG: flatten alpha if present cleanly on white
        if src.mode in ("RGBA", "LA") or (src.mode == "P" and "transparency" in src.info):
            rgba = src.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            converted = bg
        else:
            converted = src.convert("RGB")
        clean = Image.frombytes("RGB", converted.size, converted.tobytes())
        clean.save(out_buf, format="JPEG", quality=92)
        return out_buf.getvalue(), "jpg"


def validate_and_store_image(raw_bytes: bytes, declared_filename: str = "") -> Tuple[Path, str]:
    """
    Validate real PNG/JPG image, strip metadata, save under FIGURES_DIR with a random
    UUID4 filename, and return (saved_path, filename).
    """
    if declared_filename and (".." in declared_filename or "/" in declared_filename or "\\" in declared_filename):
        raise ValueError("Invalid filename: path traversal characters are not allowed.")
    clean_bytes, ext = strip_metadata_and_encode(raw_bytes)
    fname = f"{uuid.uuid4().hex}.{ext}"
    dest = resolve_figure_path(fname)
    dest.write_bytes(clean_bytes)
    return dest, fname


def _norm_sec_key(name: str) -> str:
    return re.sub(r"^(?:[IVXLCDM]+\.\s*)+", "", (name or "").strip(), flags=re.IGNORECASE).lower().strip()


def renumber_figures_and_text(
    abstract: str,
    sections: List[DraftSection],
    figures: List[Dict[str, Any]],
) -> Tuple[str, List[DraftSection], List[Dict[str, Any]]]:
    """
    Order figures by appearance across document sections (preserving relative order
    when multiple figures share a section), renumber figure_number to 1..N, and
    atomically rewrite in-text 'Fig. k' / 'Figure k' references across abstract and sections.
    References pointing to removed figures become '[removed figure]'.
    """
    sec_order: Dict[str, int] = {"abstract": 0}
    for idx, sec in enumerate(sections, start=1):
        sec_order.setdefault(_norm_sec_key(sec.section_name), idx)

    def _sort_key(item: Tuple[int, Dict[str, Any]]) -> Tuple[int, int]:
        orig_idx, fg = item
        s_key = _norm_sec_key(fg.get("section_name", ""))
        rank = sec_order.get(s_key, len(sec_order) + orig_idx)
        return (rank, orig_idx)

    indexed = list(enumerate(figures))
    indexed.sort(key=_sort_key)

    old_to_new: Dict[int, int] = {}
    new_figures: List[Dict[str, Any]] = []
    for new_num, (orig_idx, fg) in enumerate(indexed, start=1):
        fg_copy = dict(fg)
        old_num = int(fg_copy.get("figure_number") or (orig_idx + 1))
        old_to_new[old_num] = new_num
        fg_copy["figure_number"] = new_num
        fg_copy.setdefault("id", f"fig{new_num}")
        new_figures.append(fg_copy)

    def _rewrite_fig_refs(text: str) -> str:
        if not text:
            return text

        def _repl(m: re.Match) -> str:
            prefix = m.group(1)
            old_n = int(m.group(2))
            if old_n in old_to_new:
                return f"{prefix} {old_to_new[old_n]}"
            return "[removed figure]"

        return _FIG_REF_RE.sub(_repl, text)

    new_abs = _rewrite_fig_refs(abstract)
    new_secs = [
        DraftSection(
            section_name=s.section_name,
            content=_rewrite_fig_refs(s.content),
            is_placeholder=s.is_placeholder,
            user_edited=s.user_edited,
        )
        for s in sections
    ]
    return new_abs, new_secs, new_figures
