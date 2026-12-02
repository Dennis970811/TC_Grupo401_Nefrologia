# -*- coding: utf-8 -*-
"""Renderiza las diapositivas de la defensa a PDF con Edge headless.

Uso:
    python defensa/render_defensa.py

Requiere Microsoft Edge y pypdf. El HTML se genera antes con
``python defensa/build_defensa.py``. El formato es 16:9 (338 × 190 mm), el
habitual para proyección; cada diapositiva ocupa una página del PDF.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parents[1]
HTML = ROOT / "defensa" / "defensa_TC.html"
RAW = ROOT / "defensa" / "defensa_TC_raw.pdf"
OUT_LOCAL = ROOT / "defensa" / "TC_Grupo401_Defensa.pdf"
OUT = Path(r"D:\cuestionarios\TC_Grupo401_Defensa.pdf")
EDGE_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]
PROFILE = ROOT / "defensa" / ".edge-profile"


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
        "--run-all-compositor-stages-before-draw", "--virtual-time-budget=15000",
        f"--user-data-dir={PROFILE}", f"--print-to-pdf={dst}", src.as_uri(),
    ], check=False, capture_output=True, text=True)
    if not dst.exists():
        sys.exit(f"Edge no generó {dst}")


def main() -> None:
    if not HTML.exists():
        sys.exit(f"Falta {HTML}. Ejecute antes build_defensa.py")
    edge_print(HTML, RAW)
    reader = PdfReader(RAW)
    print("Diapositivas:", len(reader.pages))

    writer = PdfWriter(clone_from=RAW)
    writer.add_metadata({
        "/Title": "SAD-ERC — Defensa del Trabajo de Curso",
        "/Author": "Dennis A Rodríguez Larramendi",
        "/Subject": "Defensa · Inteligencia Artificial y Aprendizaje Automático · Grupo 401",
        "/Keywords": "enfermedad renal crónica, apoyo a la decisión, lógica difusa, "
                     "algoritmos genéticos, aprendizaje automático",
        "/Creator": "Dennis A Rodríguez Larramendi",
    })
    OUT_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    for target in (OUT_LOCAL, OUT):
        with open(target, "wb") as f:
            writer.write(f)
        print("PDF:", target, "|", round(target.stat().st_size / 1024, 1), "KB")


if __name__ == "__main__":
    main()
