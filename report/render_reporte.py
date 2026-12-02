# -*- coding: utf-8 -*-
"""Renderiza el informe del TC a PDF con Edge headless y añade pie de página.

Uso:
    python report/render_reporte.py

Requiere Microsoft Edge y pypdf. El HTML se genera antes con
``python report/build_reporte.py``.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parents[1]
HTML = ROOT / "report" / "informe_TC.html"
RAW = ROOT / "report" / "informe_TC_raw.pdf"
FOOT_HTML = ROOT / "report" / "footer_TC.html"
FOOT_PDF = ROOT / "report" / "footer_TC.pdf"
OUT_LOCAL = ROOT / "report" / "TC_Grupo401_Rodriguez_Nefrologia.pdf"
OUT = Path(r"D:\cuestionarios\TC_Grupo401_Rodriguez_Nefrologia.pdf")
EDGE_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]
PROFILE = ROOT / "report" / ".edge-profile"

FOOT_CSS = """
@page{size:A4;margin:0}
html,body{margin:0;padding:0;background:transparent}
*{box-sizing:border-box}
.sheet{width:210mm;height:297mm;position:relative;overflow:hidden;break-after:page;background:transparent}
.sheet:last-child{break-after:auto}
.foot{position:absolute;left:18mm;right:18mm;bottom:9mm;border-top:.45pt solid #d7e0e7;
 padding-top:2mm;font-family:"Helvetica","Arial",sans-serif;font-size:7.2pt;color:#5d6b78;
 display:flex;justify-content:space-between;letter-spacing:.03em}
.foot .r{color:#12324a;font-weight:700}
"""


def find_edge() -> str:
    for candidate in EDGE_CANDIDATES:
        if Path(candidate).exists():
            return candidate
    sys.exit("No se encontró Microsoft Edge en las rutas habituales.")


def edge_print(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    subprocess.run([
        find_edge(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
        "--run-all-compositor-stages-before-draw", "--virtual-time-budget=12000",
        f"--user-data-dir={PROFILE}", f"--print-to-pdf={dst}", src.as_uri(),
    ], check=False, capture_output=True, text=True)
    if not dst.exists():
        sys.exit(f"Edge no generó {dst}")


def main() -> None:
    if not HTML.exists():
        sys.exit(f"Falta {HTML}. Ejecute antes build_reporte.py")
    edge_print(HTML, RAW)
    n = len(PdfReader(RAW).pages)
    print("Páginas:", n)

    sheets = ['<div class="sheet"></div>']
    for i in range(2, n + 1):
        sheets.append(
            '<div class="sheet"><div class="foot">'
            '<span>SAD-ERC &nbsp;·&nbsp; Trabajo de Curso &nbsp;·&nbsp; '
            'Inteligencia Artificial y Aprendizaje Automático &nbsp;·&nbsp; Grupo 401</span>'
            f'<span class="r">Página {i} de {n}</span></div></div>'
        )
    FOOT_HTML.write_text(
        '<!DOCTYPE html><html lang="es"><head><meta charset="UTF-8">'
        f"<style>{FOOT_CSS}</style></head><body>{''.join(sheets)}</body></html>",
        encoding="utf-8",
    )
    edge_print(FOOT_HTML, FOOT_PDF)

    foot = PdfReader(FOOT_PDF)
    if len(foot.pages) != n:
        sys.exit(f"Pies {len(foot.pages)} != páginas {n}")

    writer = PdfWriter(clone_from=RAW)
    for i, page in enumerate(writer.pages):
        if i > 0:
            page.merge_page(foot.pages[i])
    writer.add_metadata({
        "/Title": "Sistema inteligente de apoyo a la decisión para el tamizaje de "
                  "enfermedad renal crónica",
        "/Author": "Dennis A Rodríguez Larramendi",
        "/Subject": "Trabajo de Curso — Inteligencia Artificial y Aprendizaje Automático",
        "/Keywords": "enfermedad renal crónica, apoyo a la decisión, aprendizaje automático, "
                     "lógica difusa, algoritmos genéticos, métricas",
        "/Creator": "Dennis A Rodríguez Larramendi",
    })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for target in (OUT_LOCAL, OUT):
        with open(target, "wb") as f:
            writer.write(f)
        print("PDF:", target, "|", round(target.stat().st_size / 1024, 1), "KB")
    print("Páginas totales:", n)


if __name__ == "__main__":
    main()
