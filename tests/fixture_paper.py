"""Builds a tiny synthetic 'paper' PDF: headings, body text, a drawn architecture figure with
a caption below it, a ruled table with a caption above it, and a reference list."""

from pathlib import Path

import pymupdf

BODY = (
    "Vision transformers split an image into patches and process them with self-attention. "
    "Our model, PatchNet, adds a convolutional stem before the transformer encoder, as shown in Figure 1. "
    "On ImageNet, PatchNet reaches 81.2 percent top-1 accuracy, see Table 1 for the full comparison. "
)


def make_paper(path: Path, extra_text: str = "") -> Path:
    doc = pymupdf.open()
    page = doc.new_page()  # 595 x 842
    page.insert_text((72, 60), "PatchNet: Convolutional Stems for Vision Transformers", fontsize=14)
    page.insert_text((72, 90), "1 Introduction", fontsize=12, fontname="hebo")
    page.insert_textbox(pymupdf.Rect(72, 100, 523, 200), BODY * 2 + extra_text, fontsize=10)
    # Figure 1: boxes and arrows (vector drawing), caption below
    for i, label in enumerate(["Stem", "Encoder", "Head"]):
        r = pymupdf.Rect(110 + i * 140, 230, 200 + i * 140, 290)
        page.draw_rect(r, color=(0, 0, 0), fill=(0.8, 0.9, 1.0))
        page.insert_text((r.x0 + 10, r.y0 + 35), label, fontsize=10)
        if i < 2:
            page.draw_line((r.x1, 260), (r.x1 + 50, 260), color=(0, 0, 0))
    page.insert_text((72, 320), "Figure 1: Overview of the PatchNet architecture pipeline.", fontsize=9)
    page.insert_text((72, 360), "2 Experiments", fontsize=12, fontname="hebo")
    page.insert_textbox(pymupdf.Rect(72, 370, 523, 440), BODY, fontsize=10)
    # Table 1: caption above, ruled rows below
    page.insert_text((72, 470), "Table 1: Top-1 accuracy on ImageNet.", fontsize=9)
    rows = [("Model", "Top-1"), ("ViT-B", "79.9"), ("PatchNet", "81.2")]
    for j, (a, b) in enumerate(rows):
        y = 490 + j * 20
        page.draw_line((100, y - 12), (400, y - 12), color=(0, 0, 0))
        page.insert_text((110, y), a, fontsize=10)
        page.insert_text((300, y), b, fontsize=10)
    page.draw_line((100, 538), (400, 538), color=(0, 0, 0))
    page.insert_text((72, 600), "References", fontsize=12, fontname="hebo")
    page.insert_textbox(pymupdf.Rect(72, 610, 523, 700), "[1] A. Author. An image is worth 16x16 words. 2021.", fontsize=9)
    doc.save(path)
    doc.close()
    return path


def make_cvf_table_page(path: Path) -> Path:
    """A table whose caption sits BELOW it (CVF style), followed by body text."""
    doc = pymupdf.open()
    page = doc.new_page()
    rows = [("Method", "PQ", "FPS"), ("ViT-Adapter", "57.1", "32"), ("EoMT", "56.0", "128")]
    for j, row in enumerate(rows):
        y = 120 + j * 20
        page.draw_line((100, y - 12), (400, y - 12), color=(0, 0, 0))
        for k, cell in enumerate(row):
            page.insert_text((110 + k * 100, y), cell, fontsize=10)
    page.draw_line((100, 168), (400, 168), color=(0, 0, 0))
    page.insert_text((72, 185), "Table 1. From ViT-Adapter + Mask2Former to EoMT.", fontsize=9)
    page.insert_textbox(pymupdf.Rect(72, 300, 523, 400), "Body text far below the table. " * 8, fontsize=10)
    page.draw_line((100, 420), (400, 420), color=(0, 0, 0))  # an unrelated rule further down
    doc.save(path)
    doc.close()
    return path
