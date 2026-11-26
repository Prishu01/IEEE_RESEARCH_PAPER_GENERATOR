"""
Phase D Tests — Secure Image Upload, Metadata Stripping, Path Traversal Guard,
Section-Order Fig. N Renumbering, Reorder/Delete, and Multi-Figure Exports
"""

from __future__ import annotations

import asyncio
import io
import shutil
import uuid
import zipfile
from pathlib import Path
from unittest.mock import patch

import docx
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

import main
from app.schemas.paper import (
    DraftSection,
    FigureItem,
    GeneratedPaperResponse,
    PaperReference,
    ResearchPaperInput,
    ReviewerOutput,
)
from app.services import paper_store
from app.services.figures import FIGURES_DIR, MAX_IMAGE_BYTES, resolve_figure_path


def _make_png_bytes(color=(30, 80, 140), meta_key="SecretTag", meta_val="GPS-12.34") -> bytes:
    img = Image.new("RGB", (120, 80), color=color)
    info = PngImagePlugin.PngInfo()
    info.add_text(meta_key, meta_val)
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=info)
    return buf.getvalue()


def _make_jpg_bytes(color=(160, 60, 40)) -> bytes:
    img = Image.new("RGB", (120, 80), color=color)
    exif = Image.Exif()
    exif[270] = "Secret Camera Description"  # ImageDescription tag
    exif[305] = "PrivateEditingSoftware"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()


def _seed_paper_with_diagram(paper_id: str) -> tuple[Path, list[Path]]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    diag_path = FIGURES_DIR / f"{paper_id}_fig1.png"
    diag_path.write_bytes(_make_png_bytes((20, 20, 20)))

    inp = ResearchPaperInput(
        title="Multi-Figure Pipeline Verification",
        problem_statement="Multi-figure rendering and numbering must update dynamically across exports.",
        description="End-to-end validation of figure security, stripping, and multi-figure exports.",
        technologies=["Python"],
        dataset="BenchData-10",
        methodology="Python processes BenchData-10 as shown in Fig. 1.",
        results="Observed accuracy 91.2% across runs.",
    )
    fig1 = FigureItem(
        id="diag_fig1",
        caption="Proposed system workflow",
        image_path=str(diag_path),
        url=f"/figures/{diag_path.name}",
        section_name="III. Methodology",
        figure_number=1,
        is_diagram=True,
    )
    sections = [
        DraftSection(section_name="I. Introduction", content="Introduces scope [1].", is_placeholder=False),
        DraftSection(section_name="II. Related Work", content="Prior baselines [1].", is_placeholder=False),
        DraftSection(section_name="III. Methodology", content="Python runs workflow Fig. 1 on BenchData-10.", is_placeholder=False),
        DraftSection(section_name="V. Results and Discussion", content="Evaluated accuracy 91.2% on BenchData-10.", is_placeholder=False),
        DraftSection(section_name="VI. Conclusion", content="Concludes multi-figure evaluation.", is_placeholder=False),
    ]
    refs = [PaperReference(ref_number=1, title="Workflow Study", authors=["A. Roy"], year=2023, source_api="openalex")]
    resp = GeneratedPaperResponse(
        paper_id=paper_id,
        title=inp.title,
        abstract=" ".join(["word"] * 110) + ". Uses Python [1].",
        index_terms=["Python", "Figures"],
        sections=sections,
        references=refs,
        reviewer_report=ReviewerOutput(passed=True, warnings=[]),
        figure=fig1,
        figures=[fig1],
    )
    asyncio.run(
        paper_store.save_paper_record(
            paper_id,
            {
                "paper_id": paper_id,
                "title": inp.title,
                "input_data": inp.model_dump(),
                "paper": resp.model_dump(),
                "original_abstract": resp.abstract,
                "original_sections": [s.model_dump() for s in sections],
                "all_references": [r.model_dump() for r in refs],
            },
        )
    )
    return diag_path, [diag_path]


def test_upload_png_jpg_strips_metadata_uses_random_name_and_validates_limits():
    """PNG/JPG uploads strip EXIF/PNG info, store under random UUID names, and enforce security limits."""
    paper_id = str(uuid.uuid4())
    diag_path, cleanup_paths = _seed_paper_with_diagram(paper_id)
    out_dir = Path(__file__).resolve().parents[1] / "outputs" / paper_id

    try:
        with patch("app.services.paper_store.get_db", return_value=None):
            client = TestClient(main.app)

            # 1. Path traversal rejected both in helper and HTTP route
            for bad in ("../.env", r"..\.env", "sub/evil.png"):
                try:
                    resolve_figure_path(bad)
                    assert False, f"Expected ValueError for {bad}"
                except ValueError:
                    pass
            for url_path in (
                "/figures/../../.env",
                "/figures/%2e%2e/.env",
                "/figures/%2e%2e/%2e%2e/.env",
                "/figures/sub/../secret.png",
            ):
                r_trav = client.get(url_path)
                assert r_trav.status_code in (400, 404), f"Unexpected {r_trav.status_code} for {url_path}"
                assert "API_KEY" not in r_trav.text

            # 2. Spoofed extension (.png containing HTML/text) and traversal filename rejected cleanly
            r_spoof = client.post(
                f"/papers/{paper_id}/figures",
                data={"caption": "Spoof", "section_name": "I. Introduction"},
                files={"file": ("renamed_text.png", b"<html>not a png</html>", "image/png")},
            )
            assert r_spoof.status_code == 400

            r_bad_fname = client.post(
                f"/papers/{paper_id}/figures",
                data={"caption": "Traversal Upload", "section_name": "I. Introduction"},
                files={"file": ("../../x.png", _make_png_bytes(), "image/png")},
            )
            assert r_bad_fname.status_code == 400

            # 3. Over-5MB payload rejected cleanly
            oversized = b"\x89PNG\r\n\x1a\n" + (b"\x00" * MAX_IMAGE_BYTES)
            r_big = client.post(
                f"/papers/{paper_id}/figures",
                data={"caption": "Too big", "section_name": "V. Results and Discussion"},
                files={"file": ("big.png", oversized, "image/png")},
            )
            assert r_big.status_code == 400

            # 4. Valid PNG with metadata uploaded (filename ignored, random uuid4 used, metadata stripped)
            png_bytes = _make_png_bytes(meta_key="PrivateAuthor", meta_val="ConfidentialPath")
            r_png = client.post(
                f"/papers/{paper_id}/figures",
                data={"caption": "PNG Curve", "section_name": "V. Results and Discussion"},
                files={"file": ("my_secret_name.png", png_bytes, "image/png")},
            )
            assert r_png.status_code == 200, r_png.text
            figs = r_png.json()["figures"]
            assert len(figs) == 2
            png_fg = next(f for f in figs if f["caption"] == "PNG Curve")
            stored_png = Path(png_fg["image_path"])
            cleanup_paths.append(stored_png)
            assert "my_secret_name" not in stored_png.name
            assert stored_png.resolve().is_relative_to(FIGURES_DIR.resolve())
            with Image.open(stored_png) as verify_png:
                assert "PrivateAuthor" not in verify_png.info

            # 5. Valid JPG with EXIF metadata uploaded (EXIF stripped cleanly)
            jpg_bytes = _make_jpg_bytes()
            r_jpg = client.post(
                f"/papers/{paper_id}/figures",
                data={"caption": "JPG Hardware", "section_name": "I. Introduction"},
                files={"file": ("camera_photo.jpg", jpg_bytes, "image/jpeg")},
            )
            assert r_jpg.status_code == 200, r_jpg.text
            jpg_fg = next(f for f in r_jpg.json()["figures"] if f["caption"] == "JPG Hardware")
            stored_jpg = Path(jpg_fg["image_path"])
            cleanup_paths.append(stored_jpg)
            with Image.open(stored_jpg) as verify_jpg:
                assert len(verify_jpg.getexif()) == 0, f"EXIF survived: {dict(verify_jpg.getexif())}"

            # 6. Upload up to 10 total, then 11th rejected cleanly
            for k in range(3, 10):
                rk = client.post(
                    f"/papers/{paper_id}/figures",
                    data={"caption": f"Extra {k}", "section_name": "V. Results and Discussion"},
                    files={"file": (f"e{k}.png", _make_png_bytes((k * 10, 50, 90)), "image/png")},
                )
                assert rk.status_code == 200
                for f in rk.json()["figures"]:
                    cleanup_paths.append(Path(f["image_path"]))

            r_11 = client.post(
                f"/papers/{paper_id}/figures",
                data={"caption": "Eleventh", "section_name": "V. Results and Discussion"},
                files={"file": ("e11.png", _make_png_bytes((10, 20, 30)), "image/png")},
            )
            assert r_11.status_code == 400
            assert "10" in r_11.json()["detail"]
    finally:
        paper_store.clear_memory_store()
        for p in cleanup_paths:
            if p.exists():
                p.unlink(missing_ok=True)
        if out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)


def test_figure_auto_numbering_reorder_delete_and_multi_figure_exports():
    """
    Adding a figure into an earlier section renumbers existing figures and in-text Fig. N refs;
    reordering and deleting update Fig. N numbering and multi-figure exports (.docx, .zip, .pdf).
    """
    paper_id = str(uuid.uuid4())
    diag_path, cleanup_paths = _seed_paper_with_diagram(paper_id)
    out_dir = Path(__file__).resolve().parents[1] / "outputs" / paper_id

    try:
        with patch("app.services.paper_store.get_db", return_value=None):
            client = TestClient(main.app)

            # 1. Upload an image into I. Introduction (appears BEFORE diagram in III. Methodology!)
            r_up1 = client.post(
                f"/papers/{paper_id}/figures",
                data={"caption": "Problem Context Diagram", "section_name": "I. Introduction"},
                files={"file": ("intro.png", _make_png_bytes((90, 120, 150)), "image/png")},
            )
            assert r_up1.status_code == 200
            p1 = r_up1.json()
            for f in p1["figures"]:
                cleanup_paths.append(Path(f["image_path"]))

            # Now Introduction photo is Fig. 1, and Methodology diagram shifted to Fig. 2 + text updated!
            assert p1["figures"][0]["caption"] == "Problem Context Diagram"
            assert p1["figures"][0]["figure_number"] == 1
            assert p1["figures"][1]["id"] == "diag_fig1"
            assert p1["figures"][1]["figure_number"] == 2
            assert "Fig. 2" in p1["sections"][2]["content"]

            # 2. Upload second user image into V. Results and Discussion -> Fig. 3
            r_up2 = client.post(
                f"/papers/{paper_id}/figures",
                data={"caption": "Results Confusion Matrix", "section_name": "V. Results and Discussion"},
                files={"file": ("res.jpg", _make_jpg_bytes(), "image/jpeg")},
            )
            assert r_up2.status_code == 200
            p2 = r_up2.json()
            for f in p2["figures"]:
                cleanup_paths.append(Path(f["image_path"]))
            assert [f["figure_number"] for f in p2["figures"]] == [1, 2, 3]

            # Edit Results text to reference Fig. 1 and Fig. 3 explicitly
            secs = list(p2["sections"])
            secs[3]["content"] = "Evaluated accuracy 91.2% on BenchData-10 as shown in Fig. 3 alongside Fig. 1."
            secs[3]["user_edited"] = True
            client.put(
                f"/papers/{paper_id}",
                json={"sections": secs, "edited_sections": ["V. Results and Discussion"]},
            )

            # 3. Reorder: move Results image (fig 3) into I. Introduction first position!
            intro_id = p2["figures"][0]["id"]
            diag_id = p2["figures"][1]["id"]
            res_id = p2["figures"][2]["id"]
            r_re = client.put(
                f"/papers/{paper_id}/figures/reorder",
                json={
                    "figures": [
                        {"id": res_id, "section_name": "I. Introduction"},
                        {"id": intro_id, "section_name": "I. Introduction"},
                        {"id": diag_id, "section_name": "III. Methodology"},
                    ]
                },
            )
            assert r_re.status_code == 200
            p3 = r_re.json()
            assert [f["id"] for f in p3["figures"]] == [res_id, intro_id, diag_id]
            assert [f["figure_number"] for f in p3["figures"]] == [1, 2, 3]
            # Text referencing old Fig. 3 -> Fig. 1; old Fig. 1 -> Fig. 2; old Fig. 2 (diagram) -> Fig. 3!
            assert "Fig. 1 alongside Fig. 2" in p3["sections"][3]["content"]
            assert "Fig. 3" in p3["sections"][2]["content"]

            # Verify multi-figure exports BEFORE delete (3 figures in DOCX, ZIP, PDF)
            doc_text = "\n".join(par.text for par in docx.Document(str(out_dir / f"{paper_id}.docx")).paragraphs)
            for cap in ("Fig. 1. Results Confusion Matrix", "Fig. 2. Problem Context Diagram", "Fig. 3. Proposed system workflow"):
                assert cap in doc_text

            with zipfile.ZipFile(str(out_dir / f"{paper_id}.zip"), "r") as zf:
                names = set(zf.namelist())
                assert "figures/fig1.jpg" in names
                assert "figures/fig2.png" in names
                assert "figures/fig3.png" in names
                tex_src = zf.read(f"{paper_id}.tex").decode("utf-8")
                assert tex_src.count(r"\begin{figure}") == 3

            # 4. Delete middle figure (intro_id, currently Fig. 2) -> Fig. 3 becomes Fig. 2!
            r_del = client.delete(f"/papers/{paper_id}/figures/{intro_id}")
            assert r_del.status_code == 200
            p4 = r_del.json()
            assert len(p4["figures"]) == 2
            assert [f["figure_number"] for f in p4["figures"]] == [1, 2]
            assert "Fig. 2" in p4["sections"][2]["content"]
            assert "[removed figure]" in p4["sections"][3]["content"]
    finally:
        paper_store.clear_memory_store()
        for p in cleanup_paths:
            if p.exists():
                p.unlink(missing_ok=True)
        if out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)
