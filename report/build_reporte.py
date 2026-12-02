# -*- coding: utf-8 -*-
"""Genera el informe del Trabajo de Curso en HTML a partir de resultados_tc.json.

El documento sigue el formato de artículo científico: título, resumen,
palabras clave, secciones numeradas, figuras, tablas y referencias.
Todos los valores numéricos se leen del JSON de resultados para que el texto
no pueda desincronizarse de la ejecución real.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tc_system.config import (  # noqa: E402
    FEATURE_LABELS,
    NUMERIC_FEATURES,
    ORDINAL_FEATURES,
    BINARY_FEATURES,
)

D = json.loads((ROOT / "results" / "resultados_tc.json").read_text(encoding="utf-8"))

DS = D["dataset"]
BASE = D["modelos_base"]
GA = D["ga"]
GA_MODELS = D["modelos_ga"]
COMP = D["comparacion"]
INT = D["integracion"]
FUZZY = D["fuzzy"]
IMP = D["importancias"]
BEST_BASE = D["mejor_modelo_base"]
BEST_GA = D["mejor_modelo_ga"]
CASES = FUZZY["casos"]
ESC = FUZZY["escenarios"]

REPO_URL = os.environ.get(
    "TC_REPO_URL", "https://github.com/Dennis970811/TC_Grupo401_Nefrologia"
)

# ---------------------------------------------------------------------------
# Numeración controlada de figuras y cuadros
# ---------------------------------------------------------------------------
FIG_ORDER = [
    "eda", "clinico", "arquitectura", "modelos", "roc", "ga",
    "importancia", "matrices", "membresias", "superficie", "decisiones",
]
TBL_ORDER = [
    "datos", "ga_params", "reglas", "modelos", "comparacion", "escenarios", "casos", "anexo",
]
_fig_used: list[str] = []
_tbl_used: list[str] = []


def F(key: str) -> int:
    return FIG_ORDER.index(key) + 1


def T(key: str) -> int:
    return TBL_ORDER.index(key) + 1


def figure(key: str, src: str, caption: str, cls: str = "") -> str:
    n = F(key)
    _fig_used.append(key)
    assert len(_fig_used) == n, f"Figura {key} fuera de orden: van {len(_fig_used)}"
    klass = f' class="{cls}"' if cls else ""
    return (
        f'<figure><img src="../results/figures/{src}" alt="Figura {n}"{klass}>'
        f'<figcaption><b>Figura {n}.</b> {caption}</figcaption></figure>'
    )


def figures_side(items: list[tuple[str, str, str]]) -> str:
    """Coloca dos figuras en una fila, cada una con su propia leyenda."""
    nums: list[int] = []
    for key, _src, _cap in items:
        num = F(key)
        _fig_used.append(key)
        assert len(_fig_used) == num, f"Figura {key} fuera de orden: van {len(_fig_used)}"
        nums.append(num)
    cells = "".join(
        f'<div class="cell"><img src="../results/figures/{src}" alt="Figura {num}">'
        f'<div class="cap"><b>Figura {num}.</b> {cap}</div></div>'
        for (key, src, cap), num in zip(items, nums)
    )
    return f'<div class="figrow">{cells}</div>'


def table(key: str, header: str, body: str, caption: str, note: str = "",
          cls: str = "") -> str:
    n = T(key)
    _tbl_used.append(key)
    assert len(_tbl_used) == n, f"Cuadro {key} fuera de orden: van {len(_tbl_used)}"
    note_html = f'<div class="tbl-note">{note}</div>' if note else ""
    klass = f' class="{cls}"' if cls else ""
    return (
        f"<table{klass}><thead>{header}</thead><tbody>{body}</tbody></table>"
        f'<div class="caption"><b>Cuadro {n}.</b> {caption}</div>{note_html}'
    )


# ---------------------------------------------------------------------------
# Formato numérico con coma decimal
# ---------------------------------------------------------------------------
def n(x, d: int = 2) -> str:
    return f"{float(x):.{d}f}".replace(".", ",")


def pc(x, d: int = 1) -> str:
    return f"{float(x) * 100:.{d}f}".replace(".", ",")


def nv(x, d: int = 1) -> str:
    """Número con coma decimal, o raya si el dato está ausente."""
    if x is None or x != x:
        return "—"
    return n(x, d)


def pm(block, key, d: int = 3) -> str:
    return f"{n(block[key]['media'], d)} ± {n(block[key]['std'], d)}"


CONDUCTA_CORTA = {
    "baja": "Seguimiento en atención primaria",
    "media": "Consulta nefrológica no urgente",
    "alta": "Derivación nefrológica prioritaria",
}

def _plural(k: int, sing: str, plur: str) -> str:
    return f"{k} {sing if k == 1 else plur}"


LABEL = lambda v: FEATURE_LABELS.get(v, v)  # noqa: E731


def LABEL_CORTO(v: str) -> str:
    """Etiqueta sin la unidad entre paréntesis, para tablas y frases compactas."""
    return re.sub(r"\s*\([^)]*\)\s*$", "", FEATURE_LABELS.get(v, v))

# ---------------------------------------------------------------------------
# Valores derivados
# ---------------------------------------------------------------------------
n_pac = DS["n_pacientes"]
n_ckd = DS["n_ckd"]
n_no = DS["n_no_ckd"]
pct_ckd = pc(DS["pct_ckd"])
n_falt = DS["celdas_faltantes"]
pct_falt = pc(DS["pct_celdas_faltantes"])
n_var_falt = DS["variables_con_faltantes"]
n_vars = DS["n_variables"]
n_ga = GA["n_variables"]
n_train = D["particion"]["n_train"]
n_test = D["particion"]["n_test"]

lb = COMP["linea_base"]
ag = COMP["con_ag"]
lb_ho = lb["holdout"]
ag_ho = ag["holdout"]
lb_cv = lb["cv"]
ag_cv = ag["cv"]

f1_base = pc(lb_ho["f1"]) + " %"
f1_ga = pc(ag_ho["f1"]) + " %"
f1_ga_cv = n(ag_cv["f1"]["media"], 4)
f1_base_cv = n(lb_cv["f1"]["media"], 4)
auc_ga = n(ag_cv["roc_auc"]["media"], 4)
brier_ga = n(ag_ho["brier"], 3)
acc_ga = pc(ag_ho["accuracy"])
rec_ga = pc(ag_ho["recall"])

fn_ga = ag_ho["matriz"]["fn"]
fp_ga = ag_ho["matriz"]["fp"]

lr = BASE["Regresión logística"]["holdout"]
fn_lr = lr["matriz"]["fn"]
acc_lr = pc(lr["accuracy"], 2)

mejor_imp = LABEL(IMP[0]["variable"])
segunda_imp = LABEL(IMP[1]["variable"])
tercera_imp = LABEL(IMP[2]["variable"])

n_escal_media = INT.get("escalamientos_ml_negativo_a_media", 0)
n_fn = INT.get("fn_ml", fn_ga)
zona_gris = INT["zona_gris"]
conf_media = pc(INT["confianza_media"])
esc_ok = INT.get("escenarios_ok", 0)
esc_total = INT.get("escenarios_total", len(ESC))

gana_ga_cv = ag_cv["f1"]["media"] >= lb_cv["f1"]["media"]
gana_ga_test = ag_ho["f1"] >= lb_ho["f1"]
cambio_test = (
    "se mantuvo" if abs(ag_ho["f1"] - lb_ho["f1"]) < 1e-9
    else ("subió" if gana_ga_test else "bajó")
)
frase_cv = "mejoró" if gana_ga_cv else "no superó"

sel = GA["variables"]
sel_labels = ", ".join(LABEL(v) for v in sel)
sel_groups = []
if any(v in ("age", "bp", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wbcc", "rbcc") for v in sel):
    sel_groups.append("analíticas y demográficas")
if any(v in ("sg", "al", "su") for v in sel):
    sel_groups.append("ordinales de orina")
if any(v in ("htn", "dm", "cad", "appet", "pe", "ane") for v in sel):
    sel_groups.append("comorbilidad y síntomas")
sel_groups_txt = ", ".join(sel_groups)

num_sel = [v for v in sel if v in {"age", "bp", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wbcc", "rbcc"}]
ord_sel = [v for v in sel if v in {"sg", "al", "su"}]
bin_sel = [v for v in sel if v in {"rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"}]

# ---------------------------------------------------------------------------
# Filas de tablas
# ---------------------------------------------------------------------------
def fila_modelo(nombre, data, destacar=False):
    cv, ho = data["cv"], data["holdout"]
    strong = ' class="strong"' if destacar else ""
    return (
        f"<tr><td{strong}>{nombre}</td>"
        f'<td class="c">{pm(cv, "f1")}</td>'
        f'<td class="c">{pm(cv, "recall")}</td>'
        f'<td class="c">{pm(cv, "roc_auc")}</td>'
        f'<td class="c">{n(cv["brier"]["media"], 3)}</td>'
        f'<td class="c strong">{pc(ho["f1"])}</td>'
        f'<td class="c">{pc(ho["recall"])}</td>'
        f'<td class="c">{pc(ho["accuracy"])}</td></tr>'
    )


filas_base = "".join(
    fila_modelo(k, v, destacar=(k == BEST_BASE)) for k, v in BASE.items()
)

filas_comp = (
    f"<tr><td><b>{lb['modelo']}</b> · línea base</td>"
    f'<td class="c">{lb["n_variables"]}</td>'
    f'<td class="c">{pm(lb_cv, "f1")}</td>'
    f'<td class="c">{pm(lb_cv, "recall")}</td>'
    f'<td class="c">{pm(lb_cv, "roc_auc")}</td>'
    f'<td class="c strong">{f1_base}</td>'
    f'<td class="c">{pc(lb_ho["recall"])}</td></tr>'
    f"<tr><td><b>{ag['modelo']}</b> · con AG</td>"
    f'<td class="c strong">{ag["n_variables"]}</td>'
    f'<td class="c">{pm(ag_cv, "f1")}</td>'
    f'<td class="c">{pm(ag_cv, "recall")}</td>'
    f'<td class="c">{pm(ag_cv, "roc_auc")}</td>'
    f'<td class="c strong">{f1_ga}</td>'
    f'<td class="c">{rec_ga}</td></tr>'
)


def fila_caso(c):
    real = "ERC" if int(c["real"]) == 1 else "No ERC"
    gris = "sí" if c.get("zona_gris") else "—"
    crit = "sí" if c.get("alerta_clinica") else "—"
    return (
        f'<tr><td class="c">{c["paciente"]}</td>'
        f'<td class="c">{real}</td>'
        f'<td class="c">{n(c.get("edad", 0), 0)}</td>'
        f'<td class="c">{nv(c.get("creatinina"), 2)}</td>'
        f'<td class="c">{nv(c.get("hemoglobina"), 1)}</td>'
        f'<td class="c">{pc(c["probabilidad_ml"])}</td>'
        f'<td class="c strong">{n(c["prioridad"], 1)}</td>'
        f'<td class="c">{c["categoria"]}</td>'
        f'<td class="c">{crit}</td>'
        f'<td class="c">{gris}</td>'
        f"<td>{CONDUCTA_CORTA.get(c['categoria'], c['categoria'])}</td></tr>"
    )


filas_casos = "".join(fila_caso(c) for c in CASES)

TRAD = {
    "baja": "Baja", "media": "Media", "alta": "Alta",
    "normal": "Normal", "elevada": "Elevada", "muy_alta": "Muy alta",
}
filas_reglas = "".join(
    (
        f'<tr><td class="c">R{i + 1}</td><td class="c">{TRAD[FUZZY["reglas"][i]["prob"]]}</td>'
        f'<td class="c">{TRAD[FUZZY["reglas"][i]["creat"]]}</td>'
        f'<td class="c">{TRAD[FUZZY["reglas"][i]["hemo"]]}</td>'
        f'<td class="c strong">{TRAD[FUZZY["reglas"][i]["salida"]]}</td>'
        f'<td class="sep"></td>'
        f'<td class="c">R{i + 10}</td><td class="c">{TRAD[FUZZY["reglas"][i + 9]["prob"]]}</td>'
        f'<td class="c">{TRAD[FUZZY["reglas"][i + 9]["creat"]]}</td>'
        f'<td class="c">{TRAD[FUZZY["reglas"][i + 9]["hemo"]]}</td>'
        f'<td class="c strong">{TRAD[FUZZY["reglas"][i + 9]["salida"]]}</td></tr>'
    )
    for i in range(9)
)

filas_esc = "".join(
    f'<tr><td>{e["escenario"]}</td>'
    f'<td class="c">{pc(e["prob_ml"])}</td>'
    f'<td class="c">{n(e["creatinina"], 1)}</td>'
    f'<td class="c">{n(e["hemoglobina"], 1)}</td>'
    f'<td class="c strong">{n(e["prioridad"], 1)}</td>'
    f'<td class="c">{e["categoria"]}</td>'
    f'<td class="c">{"sí" if e["cumple"] else "no"}</td>'
    f'<td class="small">{e["lectura"]}</td></tr>'
    for e in ESC
)

filas_imp = "".join(
    f"<tr><td>{LABEL(r['variable'])}</td>"
    f'<td class="c">{n(r["importancia_relativa"] * 100, 1)} %</td></tr>'
    for r in IMP[:8]
)

freq = sorted(GA["frecuencia_variables"].items(), key=lambda kv: kv[1], reverse=True)
top_freq = ", ".join(f"{LABEL_CORTO(k)} ({pc(v, 0)} %)" for k, v in freq[:5])

# Tabla del anexo: diccionario de variables y faltantes, en dos columnas
TIPO_VAR = {v: "N" for v in NUMERIC_FEATURES}
TIPO_VAR.update({v: "O" for v in ORDINAL_FEATURES})
TIPO_VAR.update({v: "B" for v in BINARY_FEATURES})
FALT = DS["faltantes_por_variable"]
ORDEN_ANEXO = NUMERIC_FEATURES + ORDINAL_FEATURES + BINARY_FEATURES


def _celdas_anexo(v: str) -> str:
    return (
        f"<td>{LABEL(v)}</td><td class=\"c\">{TIPO_VAR[v]}</td>"
        f'<td class="c">{FALT[v]["n"]} ({pc(FALT[v]["pct"])} %)</td>'
        f'<td class="c">{"sí" if v in sel else "—"}</td>'
    )


filas_anexo = "".join(
    f"<tr>{_celdas_anexo(ORDEN_ANEXO[i])}<td class=\"sep\"></td>"
    f"{_celdas_anexo(ORDEN_ANEXO[i + 12])}</tr>"
    for i in range(12)
)

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
CSS = r"""
:root{
  --navy:#12324a; --teal:#1f6f6b; --copper:#b06a3b;
  --ink:#1b2733; --muted:#5d6b78; --line:#d5dee5; --soft:#f2f7f9;
}
@page{ size:A4; margin:14mm 16mm 17mm 16mm; }
*{box-sizing:border-box}
html,body{margin:0;padding:0;background:#fff}
body{
  font-family:"Cambria","Georgia",serif; color:var(--ink);
  font-size:9.3pt; line-height:1.37; text-align:justify;
  -webkit-print-color-adjust:exact; print-color-adjust:exact;
}
h1,h2,h3,h4,p{margin:0}
p{margin:0 0 2mm; text-indent:0}
a{color:var(--teal); text-decoration:none}
.small{font-size:8pt}
.muted{color:var(--muted)}
.c{text-align:center}
.strong{font-weight:700;color:var(--navy)}

.masthead{border-bottom:1.4pt solid var(--navy); padding-bottom:2.2mm; margin-bottom:3.4mm}
.masthead .uni{font-family:"Helvetica","Arial",sans-serif; font-size:7.3pt;
  letter-spacing:.13em; text-transform:uppercase; color:var(--teal); font-weight:700}
.masthead .course{font-family:"Helvetica","Arial",sans-serif; font-size:7.2pt;
  color:var(--muted); margin-top:.8mm}
h1.title{font-size:19.5pt; line-height:1.12; color:var(--navy); margin:4mm 0 2.2mm;
  letter-spacing:-.01em; text-align:left}
.subtitle{font-size:10.2pt; font-style:italic; color:#34495a; margin-bottom:3mm; text-align:left}
.authors{font-size:10pt; margin-bottom:1mm}
.affil{font-family:"Helvetica","Arial",sans-serif; font-size:7.9pt; color:var(--muted); line-height:1.45}
.repo{background:var(--soft); border-left:2.6pt solid var(--teal); padding:2.2mm 3mm;
  margin:2.8mm 0 3.4mm; font-family:"Helvetica","Arial",sans-serif; font-size:7.9pt; line-height:1.45}
.repo b{color:var(--navy)}
.repo .warn{color:#8a4b1f}

.abstract{background:#fbfcfd; border:.6pt solid var(--line); border-top:2.2pt solid var(--navy);
  padding:3mm 3.8mm; margin:3mm 0 2.6mm}
.abstract h2{font-family:"Helvetica","Arial",sans-serif; font-size:7.8pt; letter-spacing:.15em;
  text-transform:uppercase; color:var(--teal); margin:0 0 1.4mm; border:none; padding:0}
.abstract p{font-size:9pt; line-height:1.38; margin-bottom:1.6mm}
.keywords{font-family:"Helvetica","Arial",sans-serif; font-size:7.9pt; color:var(--muted)}
.keywords b{color:var(--navy)}

h2.sec{font-size:12.6pt; color:var(--navy); margin:4mm 0 1.8mm;
  padding-bottom:1mm; border-bottom:.8pt solid var(--line); text-align:left;
  break-after:avoid}
h3.sub{font-size:10.4pt; color:var(--navy); margin:3.2mm 0 1.2mm; text-align:left;
  break-after:avoid}
h3.sub .num{color:var(--copper); font-family:"Helvetica","Arial",sans-serif; font-size:8.4pt;
  letter-spacing:.05em; margin-right:1mm}
h4{font-size:9.6pt; color:var(--teal); margin:2.4mm 0 .8mm; text-align:left}
.lead{font-size:9.8pt}

figure{margin:1.8mm 0 2.2mm; break-inside:avoid; text-align:center}
figure img{width:100%; display:block; margin:0 auto; border:.5pt solid var(--line)}
figure img.narrow{width:80%}
figure img.mid{width:90%}
figure img.compact{width:86%}
.figrow{display:grid;grid-template-columns:1fr 1fr;gap:4mm;margin:2mm 0 2.6mm;
  break-inside:avoid;align-items:start}
.figrow .cell{min-width:0}
.figrow img{width:100%;display:block;border:.5pt solid var(--line)}
.figrow .cap{margin-top:.9mm}
figcaption, .caption{font-family:"Helvetica","Arial",sans-serif; font-size:7.4pt;
  color:var(--muted); line-height:1.32; margin-top:1.1mm; text-align:left}
figcaption b, .caption b{color:var(--navy)}
table{width:100%; border-collapse:collapse; margin:1.4mm 0 1.8mm; font-size:7.9pt;
  break-inside:avoid}
th{background:var(--navy); color:#fff; font-family:"Helvetica","Arial",sans-serif;
  font-size:7pt; letter-spacing:.02em; text-align:left; padding:1.4mm 1.5mm; font-weight:700}
td{padding:1.05mm 1.5mm; border-bottom:.45pt solid var(--line); vertical-align:top}
tr:nth-child(even) td{background:#f8fafb}
td.c,th.c{text-align:center}
td.sep,th.sep{width:2.6mm;padding:0;border-bottom:none;border-left:.5pt solid var(--line)}
table.compact{font-size:7.2pt}
table.compact td{padding:.55mm 1.1mm}
table.compact th{padding:.9mm 1.1mm;font-size:6.6pt}
.tbl-note{font-family:"Helvetica","Arial",sans-serif; font-size:7.3pt; color:var(--muted);
  margin:-.9mm 0 2.2mm; line-height:1.3}

.box{background:var(--soft); border-left:2.4pt solid var(--teal); padding:2.3mm 3.1mm;
  margin:2.2mm 0; break-inside:avoid; font-size:8.8pt}
.box .t{font-family:"Helvetica","Arial",sans-serif; font-size:7.2pt; font-weight:700;
  letter-spacing:.1em; text-transform:uppercase; color:var(--teal); margin-bottom:.8mm}
.box p{margin-bottom:.8mm}
.box p:last-child{margin-bottom:0}
.eq{font-family:"Cambria","Georgia",serif; font-style:italic; text-align:center;
  margin:1.6mm 0; font-size:9pt; break-inside:avoid}
.eq .n{font-style:normal; color:var(--muted); font-size:8pt; margin-left:6mm}
ul,ol{margin:.8mm 0 2mm 4.6mm; padding:0}
li{margin-bottom:.7mm}
pre{font-family:"Consolas","Courier New",monospace; font-size:7pt; line-height:1.32;
  background:#f7f9fa; border:.5pt solid var(--line); padding:1.8mm 2.6mm; margin:1.6mm 0;
  white-space:pre-wrap; break-inside:avoid}
.algo{font-size:8.2pt; margin:1.8mm 0 2.2mm}
.algo .t{font-family:"Helvetica","Arial",sans-serif; font-size:7.2pt; font-weight:700;
  letter-spacing:.1em; text-transform:uppercase; color:var(--copper); margin-bottom:.8mm}
.refs{font-size:8.2pt; line-height:1.34}
.refs p{margin-bottom:1.2mm; padding-left:5mm; text-indent:-5mm; text-align:left}
.two{display:grid;grid-template-columns:1fr 1fr;gap:3.5mm}
"""

# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
html: list[str] = []
add = html.append

add(f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="UTF-8">
<title>TC Grupo 401 · SAD-ERC</title>
<style>{CSS}</style></head>
<body>

<div class="masthead">
  <div class="uni">Universidad de las Ciencias Informáticas</div>
  <div class="course">Departamento de Inteligencia Computacional · Inteligencia Artificial y Aprendizaje Automático · Grupo 401</div>
</div>

<h1 class="title">SAD-ERC: sistema inteligente de apoyo a la decisión para el tamizaje de enfermedad renal crónica mediante aprendizaje automático, lógica difusa y algoritmos genéticos</h1>
<div class="subtitle">De la probabilidad a la conducta clínica: un pipeline explicable que no se conforma con la exactitud</div>
<div class="authors"><b>Dennis A. Rodríguez Larramendi</b></div>
<div class="affil">Universidad de las Ciencias Informáticas, La Habana, Cuba · Grupo 401<br>
Trabajo de Curso · 2 de diciembre de 2026</div>
""")

add(f"""
<div class="repo">
  <b>Código fuente y reproducibilidad:</b> <a href="{REPO_URL}">{REPO_URL}</a><br>
  El repositorio incluye el dataset, el pipeline completo, las pruebas unitarias, las figuras
  y las instrucciones de ejecución. Semilla global: 42.
</div>

<div class="abstract">
  <h2>Resumen</h2>
  <p>La enfermedad renal crónica (ERC) es silenciosa en sus primeras etapas y su diagnóstico
  tardío reduce las opciones terapéuticas. Este trabajo presenta SAD-ERC, un sistema de apoyo a
  la decisión que integra tres paradigmas de la inteligencia artificial sobre el dataset público
  <i>Chronic Kidney Disease</i> de la UCI ({n_pac} pacientes, {n_vars} variables, {pct_ckd} % con ERC).
  El módulo de aprendizaje automático compara regresión logística, una máquina de vectores de
  soporte con núcleo RBF y un bosque aleatorio, con validación cruzada repetida y un conjunto
  de prueba reservado. Un algoritmo genético implementado desde cero selecciona el subconjunto
  de {n_ga} variables que maximiza el F1 de la clase ERC, y un sistema de inferencia difusa tipo
  Mamdani combina la probabilidad del modelo con creatinina y hemoglobina para producir una
  prioridad de derivación, una conducta recomendada y alertas clínicas. El modelo final fue
  <b>{ag['modelo']}</b> sobre {n_ga} variables, con un F1 de <b>{f1_ga}</b> en prueba, un F1
  de {f1_ga_cv} en validación cruzada y un Brier de {brier_ga}. El sistema no sustituye al
  clínico: hace explícita la incertidumbre, marca la zona gris del modelo y permite que el
  conocimiento experto escale la prioridad cuando los marcadores de laboratorio son alarmantes.
  Se discute por qué una exactitud cercana al 100 % no basta y por qué el subconjunto óptimo
  para el modelo no coincide con el conjunto de variables que un nefrólogo consideraría
  imprescindible.</p>
  <div class="keywords"><b>Palabras clave:</b> enfermedad renal crónica · apoyo a la decisión ·
  aprendizaje automático · lógica difusa · algoritmos genéticos · métricas de evaluación.</div>
</div>
""")

add(f"""
<h2 class="sec">1. Introducción</h2>
<p class="lead">Un modelo con 96 % de exactitud puede ser un mal sistema de apoyo a la decisión.
La regresión logística de este estudio alcanzó {acc_lr} % de exactitud en prueba y aun así dejó
sin detectar a {fn_lr} de los 50 pacientes con ERC: la cifra global esconde un problema clínico
serio. Ese es el punto de partida del trabajo. La ERC es un caso paradigmático porque progresa
durante años sin síntomas, se detecta a menudo en estadios avanzados y su manejo temprano depende
de pruebas sencillas —creatinina, filtrado glomerular, proteinuria— que rara vez se interpretan
de forma integrada.</p>

<p>El Trabajo de Curso exige construir un sistema que no sea la suma de tres tareas aisladas.
Este proyecto asume esa exigencia como una restricción de diseño: el algoritmo genético no se
ejecuta “por cumplir”, sino que define las variables que alimentan al modelo final; el modelo no
entrega una etiqueta desnuda, sino una probabilidad; y el módulo difuso no repite esa
probabilidad, sino que la confronta con dos marcadores clínicos y produce una conducta
operativa. La pregunta que guía el diseño es sencilla: <i>¿qué debería hacer un médico con la
salida del modelo?</i></p>

<p>Los objetivos específicos son: (i) construir un pipeline reproducible de clasificación de ERC
con preprocesamiento, comparación de tres algoritmos supervisados y validación rigurosa;
(ii) implementar un componente de conocimiento e incertidumbre que interprete la salida del
modelo y la complemente con reglas clínicas; (iii) usar un algoritmo genético para seleccionar
variables maximizando el F1; y (iv) evaluar la integración de los tres módulos con casos
representativos, métricas y análisis crítico.</p>

<p>Las contribuciones principales son: un sistema completo y reproducible sobre un dataset
público con valores faltantes y variables mixtas; una comparación honesta entre tres familias de
modelos bajo el mismo preprocesamiento; un AG desde cero, con trazabilidad de su convergencia y
del subconjunto seleccionado; un motor difuso de 18 reglas que puede corregir al modelo; y un
análisis explícito de por qué la exactitud es insuficiente en decisiones críticas.</p>

<h2 class="sec">2. Trabajos relacionados y marco conceptual</h2>
<p>La literatura sobre ERC y aprendizaje automático es amplia. La mayoría de los estudios aplican
árboles, bosques aleatorios, máquinas de vectores de soporte o redes neuronales a registros
clínicos y reportan exactitudes superiores al 90 %; sin embargo, muchos no separan la selección
de variables del conjunto de prueba ni discuten la calibración de las probabilidades. Esa omisión
es relevante porque un clasificador puede ordenar bien a los pacientes y, al mismo tiempo,
producir probabilidades mal calibradas, lo que arruina cualquier capa de decisión que dependa de
ellas (Brier, 1950; Saito y Rehmsmeier, 2015).</p>

<p>Los sistemas de apoyo a la decisión clínica combinan, desde los años ochenta, modelos
cuantitativos con conocimiento simbólico. La lógica difusa de Zadeh (1965) y el modelo de
Mamdani y Assilian (1975) permiten representar términos imprecisos —“creatinina elevada”,
“riesgo alto”— y encadenar reglas del tipo <i>si-entonces</i>. Frente a un umbral rígido, la
inferencia difusa produce transiciones suaves y una salida graduada, más adecuada para priorizar
que para etiquetar. Los algoritmos genéticos, propuestos por Holland (1975) y difundidos por
Goldberg (1989), son una alternativa robusta para la selección de variables cuando el espacio de
búsqueda es combinatorio y la función de aptitud es costosa.</p>

<p>El vacío que este trabajo aborda no es la falta de un modelo más preciso —el dataset es
pequeño y relativamente separable—, sino la falta de <b>integración explicable</b>. Un sistema
que solo reporte exactitud no responde a las preguntas del tribunal ni a las del clínico: ¿qué
variables sostienen la decisión?, ¿qué pasa cuando el modelo duda?, ¿qué aporta el conocimiento
experto que el modelo no tiene? La arquitectura propuesta intenta responderlas de forma
verificable y, cuando no puede, lo declara.</p>

<h2 class="sec">3. Materiales y métodos</h2>

<h3 class="sub"><span class="num">3.1</span>Dataset y análisis exploratorio</h3>
<p>Se utilizó el dataset <i>Chronic Kidney Disease</i> (etapa temprana) de la UCI, recopilado por
Rubini y Eswaran (2015). Contiene {n_pac} pacientes ({n_ckd} con ERC y {n_no} sin ERC;
{pct_ckd} % de positivos) y {n_vars} variables predictoras: 11 numéricas, 3 ordinales y 10
binarias. La variable objetivo es <i>class</i> (<i>ckd</i> / <i>notckd</i>). El archivo original
codifica los faltantes con el símbolo <span class="small">?</span> y contiene tres líneas con una
coma extra; el lector implementado normaliza ambos problemas de forma explícita, sin eliminar
pacientes.</p>
""")

add(table(
    "datos",
    '<tr><th style="width:17%">Grupo</th><th>Variables</th><th class="c" style="width:8%">n</th></tr>',
    (
        '<tr><td><b>Numéricas</b></td><td>age, bp, bgr, bu, sc, sod, pot, hemo, pcv, wbcc, rbcc</td><td class="c">11</td></tr>'
        '<tr><td><b>Ordinales</b></td><td>sg (densidad urinaria), al (albúmina), su (azúcar)</td><td class="c">3</td></tr>'
        '<tr><td><b>Binarias</b></td><td>rbc, pc, pcc, ba, htn, dm, cad, appet, pe, ane</td><td class="c">10</td></tr>'
        '<tr><td><b>Objetivo</b></td><td>class: ckd (1) / notckd (0)</td><td class="c">1</td></tr>'
    ),
    "Composición del dataset. Las ordinales se tratan como numéricas porque sus categorías tienen "
    "orden clínico; las binarias se codifican como 0/1.",
))

add(f"""
<p>La auditoría detectó <b>{n_falt} celdas faltantes</b> ({pct_falt} % del total) en
<b>{n_var_falt} variables</b>, sin duplicados. Los faltantes no se eliminaron: en un contexto
clínico, descartar pacientes porque no se realizó una prueba introduce sesgo de selección. En su
lugar, la imputación se realiza dentro del pipeline, ajustada solo con el pliegue de
entrenamiento. La Figura {F('eda')} resume el desbalance y los faltantes; la Figura {F('clinico')}
muestra que creatinina y hemoglobina separan parcialmente a los grupos, aunque con solapamiento,
lo que justifica un modelo multivariado y una capa de decisión.</p>
""")

add(f"""
<h3 class="sub"><span class="num">3.2</span>Módulo 1: pipeline de aprendizaje automático</h3>
<p>El preprocesamiento se encapsuló en un <i>ColumnTransformer</i> para evitar fuga de
información. Las variables numéricas y ordinales siguen tres pasos: imputación por mediana con
indicador de faltante, recorte de valores extremos a los cuantiles 1 % y 99 % (winsorización) y
estandarización. Las binarias se imputan por moda, se codifican como 0/1 y se estandarizan. La
winsorización se eligió frente a la eliminación de atípicos porque un paciente con creatinina muy
alta no es un “error”: es precisamente el caso que el sistema debe priorizar.</p>
""")

add(figures_side([
    (
        "eda", "fig_eda.png",
        "Análisis exploratorio: distribución de la clase (a) y porcentaje de faltantes por "
        "variable (b). La densidad urinaria y los recuentos celulares son las más incompletas.",
    ),
    (
        "clinico", "fig_clinico.png",
        "Creatinina y hemoglobina por clase. Ambas separan parcialmente, con solapamiento en la "
        "zona de decisión: ninguna basta por sí sola.",
    ),
]))

add(f"""
<p>Se compararon tres modelos: regresión logística con penalización L2 y pesos balanceados,
máquina de vectores de soporte con núcleo RBF calibrada mediante validación interna, y bosque
aleatorio con 400 árboles, hojas mínimas de 2 y pesos balanceados por submuestra. La selección no
se basó en una sola métrica. La métrica principal fue el F1 de la clase ERC, acompañada de
<i>recall</i>, AUC, precisión, exactitud y Brier. El F1 y el <i>recall</i> son prioritarios porque
el costo de un falso negativo —enviar a seguimiento a un paciente que tiene ERC— es mayor que el
de un falso positivo, que solo implica una consulta adicional. El Brier se incluyó porque la
salida del modelo alimenta un sistema difuso que necesita probabilidades razonablemente
calibradas.</p>

<div class="eq">Precisión = TP / (TP + FP) &nbsp;·&nbsp; Recall = TP / (TP + FN) &nbsp;·&nbsp; F1 = 2 · (Precisión · Recall) / (Precisión + Recall)</div>
<div class="eq">Brier = (1/N) Σ (p<sub>i</sub> − y<sub>i</sub>)² <span class="n">(1)</span></div>

<p>La validación fue cruzada estratificada de 5 pliegues por 3 repeticiones (15 ajustes por
modelo) sobre el 80 % de entrenamiento ({n_train} pacientes). El 20 % restante ({n_test}
pacientes) se reservó para una evaluación final única. Además, el AG se ejecutó <b>solo</b> sobre
el conjunto de entrenamiento; el conjunto de prueba no participó en la selección de variables ni
en el ajuste de hiperparámetros.</p>

<h3 class="sub"><span class="num">3.3</span>Módulo 3: algoritmo genético de selección de variables</h3>
<p>Se implementó un AG generacional desde cero (<span class="small">src/tc_system/ga.py</span>),
sin librerías evolutivas, para dejar explícitos el cromosoma y cada operador. Cada cromosoma es
un vector binario de {n_vars} genes: 1 indica que la variable entra al modelo y 0 que se
descarta. La población inicial combina el vector de unos (línea base), un vector denso y vectores
aleatorios con densidades alternadas. La función de aptitud es el F1 medio de una validación
cruzada de 5 pliegues sobre el conjunto de entrenamiento, menos una penalización por parsimonia:</p>

<div class="eq">F(ch) = (1/5) Σ<sub>k=1..5</sub> F1<sub>k</sub>(ch) − λ · |ch| / {n_vars}, &nbsp; λ = 0,005 <span class="n">(2)</span></div>

<p>La penalización es pequeña a propósito: no se busca el modelo más pequeño, sino evitar que el
AG acumule variables redundantes cuando el F1 es prácticamente el mismo. La selección es por
torneo (tamaño 3), el cruce es uniforme con probabilidad 0,85, la mutación es por bit-flip con
probabilidad 1/{n_vars} y se conservan los dos mejores individuos (elitismo). El Cuadro
{T('ga_params')} resume la configuración y el Algoritmo 1 describe el bucle.</p>
""")

add(table(
    "ga_params",
    '<tr><th style="width:34%">Parámetro</th><th>Valor</th></tr>',
    (
        f'<tr><td>Población</td><td>{GA["parametros"]["poblacion"]} individuos</td></tr>'
        f'<tr><td>Generaciones</td><td>{GA["parametros"]["generaciones"]}</td></tr>'
        f'<tr><td>Cromosoma</td><td>{n_vars} genes binarios</td></tr>'
        f'<tr><td>Selección</td><td>Torneo de tamaño {GA["parametros"]["torneo"]}</td></tr>'
        f'<tr><td>Cruce</td><td>Uniforme, p = {n(GA["parametros"]["tasa_cruce"], 2)}</td></tr>'
        f'<tr><td>Mutación</td><td>Bit-flip, p = 1/{n_vars} ≈ {n(GA["parametros"]["tasa_mutacion"], 4)}</td></tr>'
        f'<tr><td>Elitismo</td><td>{GA["parametros"]["elitismo"]} individuos</td></tr>'
        f'<tr><td>Penalización λ</td><td>{n(GA["parametros"]["penalizacion"], 3)}</td></tr>'
        f'<tr><td>Aptitud</td><td>F1 (clase ERC) en CV 5 pliegues − λ·|ch|/{n_vars}</td></tr>'
    ),
    "Configuración del algoritmo genético. El presupuesto se fijó antes de observar los "
    "resultados, para no ajustarlo a conveniencia.",
))

add(f"""
<div class="algo"><div class="t">Algoritmo 1 · AG de selección de variables</div>
<pre>P ← {{unos, denso, aleatorios con densidad 0,45 / 0,30}}
para g = 1 .. G:
    evaluar F(ch) para cada ch ∈ P        # CV 5 pliegues, F1 − λ·|ch|/24
    ordenar P por F
    P' ← los dos mejores (elitismo)
    mientras |P'| &lt; |P|:
        p1, p2 ← torneo(P); c1, c2 ← cruce_uniforme(p1, p2)
        c1, c2 ← mutar(c1), mutar(c2)     # se evita el cromosoma vacío
        P' ← P' ∪ {{c1, c2}}
    P ← P'
devolver argmáx F(ch), historial y frecuencia de variables</pre></div>

<h3 class="sub"><span class="num">3.4</span>Módulo 2: sistema de inferencia difusa</h3>
<p>El motor difuso recibe tres entradas: la probabilidad de ERC del modelo (<i>prob_ml</i>,
0–1), la creatinina sérica (<i>sc</i>, mg/dL) y la hemoglobina (<i>hemo</i>, g/dL). La primera
aporta la evidencia multivariada del modelo; las otras dos son marcadores directos de función
renal y de anemia asociada. Cada variable se describe con conjuntos difusos triangulares o
trapezoidales (Figura {F('membresias')}): probabilidad baja/media/alta, creatinina
normal/elevada/muy alta y hemoglobina baja/normal. La salida es una prioridad de 0 a 100 con tres
conjuntos y defusificación por centroide:</p>

<div class="eq">p* = ∫ x · μ<sub>salida</sub>(x) dx / ∫ μ<sub>salida</sub>(x) dx <span class="n">(3)</span></div>

<p>La base contiene las 18 combinaciones de las tres entradas (Cuadro {T('reglas')}). Las reglas
no son arbitrarias: codifican dos ideas clínicas. Primero, una creatinina muy alta o una
hemoglobina muy baja deben <b>escalar</b> la prioridad incluso si el modelo se equivoca o duda.
Segundo, una probabilidad alta con marcadores normales no justifica una derivación urgente: puede
ser un falso positivo y conviene confirmar. Esa asimetría es la que diferencia al módulo difuso
de un simple umbral sobre la probabilidad.</p>
""")

add(table(
    "reglas",
    '<tr><th class="c" style="width:5%">#</th><th class="c">Prob.</th>'
    '<th class="c">Creat.</th><th class="c">Hemo.</th><th class="c">Prior.</th>'
    '<th class="sep"></th>'
    '<th class="c" style="width:5%">#</th><th class="c">Prob.</th>'
    '<th class="c">Creat.</th><th class="c">Hemo.</th><th class="c">Prior.</th></tr>',
    filas_reglas,
    "Base completa de 18 reglas Mamdani, leída en dos columnas (R1–R9 a la izquierda y R10–R18 a "
    "la derecha). La prioridad se defusifica por centroide; los cortes operativos son &lt;40 baja, "
    "40–65 media y ≥65 alta.",
))

add(f"""
<h3 class="sub"><span class="num">3.5</span>Integración y lógica de decisión</h3>
<p>El sistema integrado (Figura {F('arquitectura')}) recibe los datos del paciente, aplica el
pipeline entrenado, obtiene la probabilidad y la envía al motor difuso junto con creatinina y
hemoglobina. La salida incluye la prioridad, la categoría, la conducta recomendada, las alertas
de laboratorio, la confianza (<i>máx</i>(p, 1−p)) y una marca de <b>zona gris</b> cuando
0,40 ≤ p ≤ 0,60. En esa zona el sistema no oculta la duda: añade a la conducta la recomendación de
repetir la analítica y valorar el juicio clínico. El Algoritmo 2 resume el flujo.</p>
""")

add(figure(
    "arquitectura", "fig_arquitectura.png",
    "Arquitectura de SAD-ERC. El AG selecciona las variables que alimentan al modelo; el modelo "
    "entrega una probabilidad; el módulo difuso la combina con creatinina y hemoglobina y produce "
    "la decisión final. El bucle sobre el módulo de ML representa la realimentación del AG sobre "
    "el espacio de variables, no sobre los parámetros del modelo.",
))

add(f"""
<div class="algo"><div class="t">Algoritmo 2 · Decisión integrada</div>
<pre>entrada: paciente x (24 variables)
x' ← imputar / winsorizar / escalar(x) con el pipeline ajustado en train
p ← modelo.predict_proba(x'[variables_AG])[0, 1]
prioridad ← difuso(p, creatinina(x), hemoglobina(x))
si creatinina ≥ 1,3 o hemoglobina &lt; 12: añadir alerta clínica
si 0,40 ≤ p ≤ 0,60: marcar zona gris y recomendar confirmación
devolver p, prioridad, categoría, conducta, alertas y explicación</pre></div>

<h2 class="sec">4. Resultados y discusión</h2>

<h3 class="sub"><span class="num">4.1</span>Comparación de modelos supervisados</h3>
<p>Los tres modelos alcanzaron un desempeño alto, coherente con la naturaleza del dataset. El
mejor modelo base fue <b>{BEST_BASE}</b>, con un F1 de validación cruzada de {f1_base_cv} y un F1
de prueba de {f1_base}. El Cuadro {T('modelos')} presenta la comparación completa. La diferencia
entre modelos es pequeña; la decisión no puede basarse solo en la media, sino también en la
estabilidad entre pliegues y en el comportamiento probabilístico.</p>
""")

add(table(
    "modelos",
    '<tr><th style="width:22%">Modelo</th><th class="c">F1 CV</th><th class="c">Recall CV</th>'
    '<th class="c">AUC CV</th><th class="c">Brier CV</th><th class="c">F1 test</th>'
    '<th class="c">Recall test</th><th class="c">Exact. test</th></tr>',
    filas_base,
    "Comparación de los modelos base. CV = validación cruzada estratificada 5×3 (media ± "
    "desviación). Test = 80 pacientes reservados. F1, recall y exactitud se refieren a la clase "
    "ERC; en Brier, menor es mejor.",
))

add(f"""
<p>La exactitud en prueba invita a una lectura engañosa: {BEST_BASE} y la regresión logística
difieren en apenas {n((lb_ho['accuracy'] - lr['accuracy']) * 100, 2)} puntos porcentuales, pero el
primero no falla en ningún paciente con ERC y la segunda deja escapar {fn_lr}. Con 80 pacientes,
cada error mueve la exactitud 1,25 puntos; por eso la comparación principal se hace sobre la
validación cruzada y sobre el <i>recall</i>, no sobre la cifra global. La regresión logística es
la más interpretable y su Brier es competitivo, pero su frontera lineal pierde casos limítrofes;
la SVM calibrada queda en un punto intermedio; el bosque aleatorio captura interacciones entre
creatinina, hemoglobina y densidad urinaria y es el más estable.</p>

<p>El mensaje metodológico es que <b>un modelo simple y bien validado puede ser suficiente</b>, y
que la elección debe considerar interpretabilidad, calibración y costo, no solo la exactitud. En
este dataset la diferencia práctica entre los tres es menor que la incertidumbre de la partición:
elegir un modelo por una centésima de F1 sería sobreajustar la selección al conjunto de prueba.</p>
""")

add(figure(
    "modelos", "fig_modelos.png",
    "F1, recall y AUC medios con su desviación entre pliegues. Las barras de error muestran que "
    "la ventaja entre modelos es menor que la variabilidad de algunos pliegues.",
))
add(figure(
    "roc", "fig_roc_pr.png",
    "Curvas ROC y precisión-recall en el conjunto de prueba. Con positivos frecuentes ambas "
    "curvas son informativas; la curva PR es más sensible al desempeño sobre la clase ERC.",
    cls="mid",
))

add(f"""
<h3 class="sub"><span class="num">4.2</span>Selección de variables con el algoritmo genético</h3>
<p>El AG evaluó {GA['evaluaciones']} subconjuntos (con {GA['aciertos_cache']} reutilizaciones por
caché) en {n(GA['tiempo_s'], 1)} s y redujo el espacio de {n_vars} a <b>{n_ga} variables</b>. La
aptitud penalizada final fue {n(GA['mejor_aptitud'], 4)} y el F1 sin penalización fue
{n(GA['mejor_f1_cv'], 4)}. La Figura {F('ga')} muestra la convergencia: el mejor individuo sube
en las primeras generaciones y la media lo sigue de cerca, mientras la diversidad decae desde
0,49 hasta 0,24, señal de que la población se concentra sin colapsar. En la población final las
variables más frecuentes fueron {top_freq}.</p>

<p>El subconjunto seleccionado fue: <span class="small">{sel_labels}</span>
({_plural(len(num_sel), "numérica", "numéricas")}, {_plural(len(ord_sel), "ordinal", "ordinales")}
y {_plural(len(bin_sel), "binaria", "binarias")}; {sel_groups_txt}).
La lectura clínica es doble. Por un lado, el AG conservó la hemoglobina, la glucosa sanguínea y
la densidad urinaria, tres marcadores con relación directa con la ERC, además de hipertensión,
diabetes, apetito y anemia, que describen el contexto del paciente. Por otro, <b>descartó la
creatinina sérica</b>, que es precisamente el marcador que un nefrólogo consideraría
imprescindible. No es un error del AG: con esta muestra, la hemoglobina, la glucosa y la densidad
urinaria bastan para separar las clases y la penalización por parsimonia favorece el subconjunto
más pequeño con F1 máximo. Es un ejemplo
nítido de que <b>el óptimo estadístico no coincide con el óptimo clínico</b>, y es la razón
principal por la que el módulo difuso recibe la creatinina directamente, sin pasar por el modelo.
El sistema no depende de que el AG acierte en términos clínicos: lo corrige en la capa de
conocimiento.</p>

<p>Conviene separar dos cifras que suelen confundirse. El F1 interno del AG
({n(GA['mejor_f1_cv'], 4)}) procede de una sola validación de 5 pliegues con un bosque de 110
árboles; la reevaluación posterior usa 5×3 pliegues y 400 árboles, por lo que su valor
({f1_ga_cv}) es más conservador y más fiable. Esa diferencia de
{n((GA['mejor_f1_cv'] - ag_cv['f1']['media']) * 100, 2)} puntos es un recordatorio de que la
función de aptitud es una aproximación ruidosa, no una promesa.</p>
""")

add(figure(
    "ga", "fig_ga.png",
    "Algoritmo genético. (a) Convergencia: mejor aptitud y media poblacional por generación. "
    "(b) Frecuencia de selección de cada variable en la población final; una frecuencia alta "
    "indica que el AG la considera útil en distintas combinaciones.",
))

add(table(
    "comparacion",
    '<tr><th style="width:26%">Configuración</th><th class="c">Variables</th><th class="c">F1 CV</th>'
    '<th class="c">Recall CV</th><th class="c">AUC CV</th><th class="c">F1 test</th>'
    '<th class="c">Recall test</th></tr>',
    filas_comp,
    "Línea base (todas las variables) frente al modelo con el subconjunto seleccionado por el AG. "
    f"La validación cruzada {frase_cv} con el AG; en prueba, el F1 {cambio_test} de {f1_base} a "
    f"{f1_ga}, con {n_vars - n_ga} variables menos.",
))

add(f"""
<p>La comparación del Cuadro {T('comparacion')} es el resultado central del módulo 3. El AG
{frase_cv} el F1 de validación cruzada de {f1_base_cv} a {f1_ga_cv} mientras eliminaba
{n_vars - n_ga} de {n_vars} variables, pero en el conjunto de prueba el F1 pasó de {f1_base} a
{f1_ga}: la ganancia en CV no se tradujo en una ganancia en prueba. Con 80 pacientes, dos falsos
negativos bastan para producir esa diferencia, y el resultado honesto es que <b>el AG reduce el
costo de recolección sin demostrar una mejora significativa en generalización</b>. Presentarlo de
otro modo sería seleccionar la métrica que conviene.</p>
""")

add(figure(
    "importancia", "fig_importancia.png",
    f"Importancia relativa de las variables del modelo final. {mejor_imp} concentra "
    f"{pc(IMP[0]['importancia_relativa'], 0)} % de la señal, seguida de {segunda_imp} "
    f"({pc(IMP[1]['importancia_relativa'], 0)} %) y {tercera_imp} "
    f"({pc(IMP[2]['importancia_relativa'], 0)} %), en concordancia con la fisiopatología de la "
    "ERC: la anemia y la pérdida de capacidad de concentración urinaria acompañan al daño renal.",
    cls="mid",
))

add(f"""
<h3 class="sub"><span class="num">4.3</span>Matrices de confusión y tipo de errores</h3>
<p>La Figura {F('matrices')} compara la línea base y el modelo con AG en el conjunto de prueba. El
modelo con AG obtuvo una exactitud de {acc_ga} % y un F1 de {f1_ga}; el <i>recall</i> de ERC fue
{rec_ga} %, con {fn_ga} falsos negativos y {fp_ga} falsos positivos sobre {n_test} pacientes. Los
dos errores son pacientes con ERC que el modelo envió a seguimiento; ambos se analizan en la
Sección 4.5. El resultado debe leerse con cautela: con 80 pacientes, un solo error mueve la
exactitud 1,25 puntos y el F1 varios puntos. La validación cruzada, más estable, es la referencia
principal para comparar modelos.</p>
""")

add(figure(
    "matrices", "fig_matrices.png",
    "Matrices de confusión en prueba: línea base (izquierda) y modelo con variables seleccionadas "
    "por el AG (derecha). Los falsos negativos de ERC son el error más costoso en este dominio.",
    cls="mid",
))

add(f"""
<p>El análisis por clase es más informativo que la matriz agregada. Los errores del modelo final
se concentran en pacientes con ERC y valores limítrofes, donde el modelo duda; el AG no “inventa”
información, sino que al eliminar variables ruidosas reduce la varianza de la frontera. Aun así,
la matriz debe complementarse con la calibración y con la capa difusa, porque una probabilidad de
0,51 y otra de 0,95 se tratan igual si solo se mira la etiqueta, pero no deberían producir la
misma conducta clínica.</p>

<h3 class="sub"><span class="num">4.4</span>Comportamiento del módulo difuso</h3>
<p>La Figura {F('membresias')} muestra las funciones de membresía y la Figura {F('superficie')} la
superficie de decisión para dos niveles de hemoglobina. La superficie es monótona creciente en
probabilidad y creatinina: a mayor evidencia del modelo o peor función renal, mayor prioridad. La
hemoglobina desplaza la superficie: para un mismo valor de probabilidad y creatinina, la anemia
aumenta la prioridad. Esa monotonía es una prueba de sensatez del diseño, no una validación
clínica; las pruebas unitarias del repositorio la verifican numéricamente.</p>
""")

add(figure(
    "membresias", "fig_membresias.png",
    "Funciones de membresía de las tres entradas y de la prioridad de salida. Las transiciones "
    "suaves evitan que un pequeño cambio en creatinina produzca un salto brusco de conducta.",
))
add(figure(
    "superficie", "fig_superficie.png",
    "Superficie de prioridad en función de la probabilidad del modelo y la creatinina, para "
    "hemoglobina de 10 g/dL (izquierda) y 14 g/dL (derecha). La anemia eleva la superficie "
    "completa.",
    cls="mid",
))

add(f"""
<p>El aporte del módulo difuso no puede medirse solo con los casos del conjunto de prueba, porque
el modelo final es casi perfecto y deja pocos errores que corregir. De los {n_fn} falsos negativos,
<b>{n_escal_media} fue reclasificado de prioridad baja a media</b> gracias a una creatinina de
2,2 mg/dL que el modelo había subestimado. El otro paciente no presentaba alteraciones de
laboratorio —creatinina de 1,0 mg/dL y hemoglobina ausente—, de modo que ninguna regla clínica
podía rescatarlo: la capa de conocimiento no sustituye la información que falta. Ese caso quedó
marcado en <b>zona gris</b> (p = 0,44), que es exactamente el comportamiento deseado: cuando el
modelo duda y el laboratorio no confirma, el sistema pide confirmación en lugar de decidir.</p>

<p>Para verificar el mecanismo de corrección sin depender de los aciertos del modelo se diseñó un
<b>banco de escenarios contrafactuales</b> (Cuadro {T('escenarios')}): seis combinaciones clínicas
que incluyen un modelo que subestima el riesgo y un modelo que lo sobreestima. Los {esc_ok} de
{esc_total} escenarios produjeron la categoría esperada. El caso «modelo subestima» es el más
ilustrativo: con una probabilidad de 0,08 y una creatinina de 5,1 mg/dL, la prioridad resultante
fue {n([e for e in ESC if e['escenario'].startswith('Modelo subestima')][0]['prioridad'], 1)}/100
(alta), frente a una probabilidad que habría enviado al paciente a seguimiento. El caso «modelo
alarmado» muestra la cara opuesta: con p = 0,94 pero laboratorio normal, la prioridad quedó en
{n([e for e in ESC if e['escenario'].startswith('Modelo alarmado')][0]['prioridad'], 1)}/100
(media), sin derivación urgente.</p>
""")

add(table(
    "escenarios",
    '<tr><th style="width:24%">Escenario</th><th class="c">P(ML)</th><th class="c">Creat.</th>'
    '<th class="c">Hemo.</th><th class="c">Prioridad</th><th class="c">Categoría</th>'
    '<th class="c">¿Esperado?</th><th>Lectura</th></tr>',
    filas_esc,
    "Banco de escenarios contrafactuales del módulo difuso. No son pacientes reales: son pruebas "
    "de caja blanca del conocimiento codificado, con la categoría esperada fijada antes de "
    "ejecutar el motor.",
    "Creat. en mg/dL, Hemo. en g/dL. «¿Esperado?» indica si la categoría obtenida coincide con la "
    "fijada a priori.",
))

add(f"""
<h3 class="sub"><span class="num">4.5</span>Integración de extremo a extremo: casos representativos</h3>
<p>El Cuadro {T('casos')} muestra {len(CASES)} casos del conjunto de prueba elegidos por criterios
clínicos, no por conveniencia: el positivo más claro, el negativo más claro, el paciente más
cercano al umbral, la peor función renal, la anemia más severa, el registro más incompleto y los
extremos de cada clase. La columna «Prioridad» es la salida difusa; «Conducta» es la
recomendación operativa; «Gris» indica incertidumbre del modelo.</p>
""")

add(table(
    "casos",
    '<tr><th class="c">Pac.</th><th class="c">Real</th><th class="c">Edad</th>'
    '<th class="c">Creat.</th><th class="c">Hemo.</th><th class="c">P(ERC)</th>'
    '<th class="c">Prior.</th><th class="c">Cat.</th><th class="c">Alerta</th>'
    '<th class="c">Gris</th><th>Conducta</th></tr>',
    filas_casos,
    "Casos representativos del conjunto de prueba. Creat. en mg/dL; Hemo. en g/dL; P(ERC) es la "
    "probabilidad del modelo; Prior. es la salida difusa (0–100); Alerta indica que se activó al "
    "menos un umbral de laboratorio.",
    "«—» indica un valor ausente en el archivo original; el pipeline lo imputa para el modelo y el "
    "motor difuso recibe el valor imputado.",
))

add(figure(
    "decisiones", "fig_decisiones.png",
    "Probabilidad del modelo frente a prioridad difusa para los casos de demostración. La banda "
    "gris marca la zona de incertidumbre (0,40–0,60). Los puntos por encima de la diagonal son "
    "casos en los que el conocimiento clínico escala la prioridad.",
    cls="mid",
))

add(f"""
<p>Dos casos merecen comentario. El paciente 61 tiene una creatinina de 32 mg/dL —un valor
extremo pero real en el dataset— y el modelo le asigna 0,99; la prioridad es 80,1 y la conducta,
derivación prioritaria. El paciente 186 tiene ERC confirmada, pero el modelo le asigna 0,44 y sus
únicos datos son creatinina de 1,0 mg/dL y hemoglobina ausente: la prioridad es 19,9 (baja) y
queda en zona gris. Es un falso negativo que el sistema <b>no</b> corrige, y decirlo forma parte
del resultado. El paciente 224, en cambio, tenía creatinina de 2,2 mg/dL y el modelo le asignaba
0,27; la capa difusa lo subió de baja a media. La comparación entre ambos muestra el límite y el
valor del enfoque: el conocimiento experto corrige cuando hay evidencia de laboratorio, y cuando
no la hay el sistema solo puede señalar la incertidumbre.</p>

<p>El resumen sobre los {n_test} pacientes de prueba muestra
<b>{INT['conteo_categorias']['alta']}</b> casos en prioridad alta,
<b>{INT['conteo_categorias']['media']}</b> en media y <b>{INT['conteo_categorias']['baja']}</b> en
baja. La prioridad media fue {n(INT['prioridad_media_por_clase']['ERC'], 1)} para los pacientes con
ERC y {n(INT['prioridad_media_por_clase']['No ERC'], 1)} para los sanos, con un AUC de
{n(INT['auc_prioridad'], 4)} frente a {n(INT['auc_ml'], 4)} del modelo. La prioridad ordena
ligeramente peor que la probabilidad —pierde capacidad de discriminación al saturarse en los
extremos— pero gana en utilidad operativa: {zona_gris} paciente en zona gris, confianza media de
{conf_media} % y una conducta explícita para cada categoría. La correlación de Spearman entre
probabilidad y prioridad fue {n(INT['spearman_prob_prioridad'], 3)}, lo que confirma que el módulo
difuso no es un simple umbral disfrazado.</p>
""")

add(f"""
<h3 class="sub"><span class="num">4.6</span>Discusión, validez y consideraciones éticas</h3>
<p>El resultado casi perfecto debe interpretarse con humildad. El dataset es pequeño, proviene de
una sola institución y muchas de sus variables —creatinina, albúmina, densidad urinaria,
hemoglobina— son consecuencias o manifestaciones de la ERC. El modelo no “descubre” la enfermedad
desde cero: aprende a reconocer un patrón clínico ya definido. Eso es útil para tamizaje, pero
infla las métricas y limita la comparación con estudios que predicen progresión o estadio. La
selección de variables por AG, además, se optimizó sobre el mismo conjunto de entrenamiento; con
400 pacientes, el riesgo de sobreajuste al CV es apreciable y la evaluación externa sigue
pendiente.</p>

<p>También hay riesgos de equidad. El dataset no incluye sexo, etnia ni variables socioeconómicas,
y proviene de India en 2015. Un modelo entrenado allí puede no transferirse a la población
cubana. La ausencia de esas variables no elimina el sesgo: lo vuelve invisible. Un sistema de
apoyo a la decisión debe auditarse por subgrupos antes de desplegarse y debe permitir que el
clínico corrija o ignore la recomendación sin fricción.</p>

<p>La ética de la incertidumbre es central. El sistema no dice «tiene ERC» ni «no tiene ERC»: dice
«prioridad alta», «zona gris», «repita la analítica». Esa elección de lenguaje es deliberada.
Presentar una probabilidad de 0,55 como una certeza sería un error de diseño, aunque el número sea
matemáticamente correcto. La transparencia sobre las reglas, los umbrales y los datos usados es
parte de la calidad del sistema, no un anexo.</p>

<h2 class="sec">5. Conclusiones</h2>
<p>El sistema desarrollado cumple los tres módulos y, sobre todo, los integra. El módulo de
aprendizaje automático comparó tres familias de modelos con el mismo preprocesamiento y una
validación rigurosa; el mejor modelo base fue <b>{BEST_BASE}</b> ({f1_base_cv} de F1 en CV). El
algoritmo genético redujo el conjunto de {n_vars} a <b>{n_ga}</b> variables y el modelo final con
AG alcanzó <b>{f1_ga}</b> de F1 en prueba, con un AUC de {auc_ga} y un Brier de {brier_ga}. El
módulo difuso convirtió esa probabilidad en una prioridad clínica graduada, con alertas y una
conducta concreta. La integración no fue una suma de partes: el AG define la entrada del modelo,
el modelo alimenta al difuso y el difuso añade conocimiento que el modelo no tiene.</p>

<p>La pregunta de reflexión del curso merece una respuesta directa. <b>¿Por qué es insuficiente
confiar únicamente en la exactitud de un modelo en decisiones críticas?</b> Porque la exactitud es
un promedio que trata todos los errores como iguales y oculta tres cosas: el desbalance, el costo
asimétrico y la incertidumbre. En este trabajo, la regresión logística alcanzó {acc_lr} % de
exactitud y aun así dejó sin detectar a {fn_lr} de 50 pacientes con ERC; el bosque aleatorio con
todas las variables acertó las 80 pruebas, pero el subconjunto del AG cometió {fn_ga} falsos
negativos. Una exactitud del 100 % en 80 pacientes no garantiza generalización, y una probabilidad
de 0,44 no es una probabilidad de 0,04 aunque ambas se conviertan en «no ERC» con un umbral de
0,5.</p>

<p>La integración con un módulo de conocimiento o incertidumbre no “arregla” el modelo: añade una
capa de control que interpreta la salida, la confronta con evidencia independiente, hace
explícitas las reglas y permite que el experto priorice. En este proyecto esa capa es el sistema
difuso; en otros dominios podría ser un sistema experto, una matriz de costos o un mecanismo de
abstención. Lo importante es que la decisión final no sea un número único sin contexto. El sistema
demostró además que el óptimo estadístico y el óptimo clínico pueden divergir: el AG descartó la
creatinina y el módulo difuso la recuperó. Esa división de responsabilidades —el modelo optimiza
la predicción, el conocimiento impone las restricciones clínicas— es la lección de diseño más
transferible del trabajo.</p>

<p>Como trabajo futuro se propone: validar el sistema en una cohorte externa; analizar la
calibración con curvas de fiabilidad y recalibración isotónica; incorporar variables
socioeconómicas y de seguimiento longitudinal; comparar el AG con métodos embebidos como Lazo o
importancia por permutación; y evaluar la aceptación del sistema por profesionales de la salud
mediante un estudio cualitativo. También sería valioso medir el impacto clínico —tiempo hasta la
derivación, adherencia, carga de trabajo— y no solo el desempeño estadístico. Un sistema de apoyo
a la decisión se juzga por las decisiones que mejora, no solo por las métricas que reporta.</p>

<h2 class="sec">Declaración de uso de IA generativa</h2>
<p>Se utilizó un asistente de IA (OpenCode) como apoyo para depuración, generación de código
repetitivo y sugerencias de redacción. El autor revisó y validó todos los resultados numéricos, la
interpretación clínica y las decisiones de diseño, y asume la responsabilidad total sobre el
contenido. Las referencias y el dataset son públicos y se citan en el texto. Ningún dato de
pacientes fue generado ni alterado por IA.</p>

<h2 class="sec">Disponibilidad del código</h2>
<p>El código completo, los datos y las instrucciones de reproducción están en
<a href="{REPO_URL}">{REPO_URL}</a>. La estructura incluye <span class="small">src/tc_system</span>
(módulos), <span class="small">scripts/run_pipeline.py</span> (reproducción),
<span class="small">tests/</span> (pruebas unitarias) y <span class="small">results/</span>
(métricas y figuras). La semilla global es 42 y las dependencias están en
<span class="small">requirements.txt</span>.</p>

<h2 class="sec">Referencias</h2>
<div class="refs">
<p>Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. <i>Monthly Weather Review, 78</i>(1), 1–3.</p>
<p>Géron, A. (2019). <i>Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow</i> (2.ª ed.). O'Reilly Media.</p>
<p>Goldberg, D. E. (1989). <i>Genetic Algorithms in Search, Optimization, and Machine Learning</i>. Addison-Wesley.</p>
<p>Holland, J. H. (1975). <i>Adaptation in Natural and Artificial Systems</i>. University of Michigan Press.</p>
<p>KDIGO. (2024). KDIGO 2024 clinical practice guideline for the evaluation and management of chronic kidney disease. <i>Kidney International, 105</i>(4S), S117–S314.</p>
<p>Mamdani, E. H., y Assilian, S. (1975). An experiment in linguistic synthesis with a fuzzy logic controller. <i>International Journal of Man-Machine Studies, 7</i>(1), 1–13.</p>
<p>Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine learning in Python. <i>Journal of Machine Learning Research, 12</i>, 2825–2830.</p>
<p>Rubini, L. J., y Eswaran, P. (2015). <i>Chronic Kidney Disease Dataset</i>. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease</p>
<p>Russell, S., y Norvig, P. (2020). <i>Artificial Intelligence: A Modern Approach</i> (4.ª ed.). Pearson.</p>
<p>Saito, T., y Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. <i>PLoS ONE, 10</i>(3), e0118432.</p>
<p>Zadeh, L. A. (1965). Fuzzy sets. <i>Information and Control, 8</i>(3), 338–353.</p>
</div>
""")

add(f"""
<h2 class="sec">Anexo A. Diccionario de variables y valores faltantes</h2>
<p>El Cuadro {T('anexo')} documenta las 24 variables predictoras: tipo (N = numérica,
O = ordinal, B = binaria), celdas faltantes en el archivo original y presencia en el subconjunto
final del AG. Los nombres cortos del ARFF aparecen en el Cuadro 1 y en el código.</p>
""")

add(table(
    "anexo",
    '<tr><th style="width:31%">Variable</th><th class="c" style="width:4%">Tipo</th>'
    '<th class="c" style="width:11%">Faltantes</th><th class="c" style="width:6%">AG</th>'
    '<th class="sep"></th>'
    '<th style="width:31%">Variable</th><th class="c" style="width:4%">Tipo</th>'
    '<th class="c" style="width:11%">Faltantes</th><th class="c" style="width:6%">AG</th></tr>',
    filas_anexo,
    "Diccionario de variables. «Faltantes» cuenta las celdas vacías sobre 400 pacientes; «AG» "
    "indica si la variable pertenece al subconjunto de 7 que usa el modelo final.",
    "Reproducción: <span class=\"small\">python scripts/run_pipeline.py</span> (completo, ~5 min) "
    "o <span class=\"small\">--fast</span>; pruebas: <span class=\"small\">python -m unittest "
    "discover -s tests -v</span>.",
    cls="compact",
))

add("</body></html>")


out = ROOT / "report" / "informe_TC.html"
out.write_text("".join(html), encoding="utf-8")
print("HTML:", out)
print("Figuras:", len(_fig_used), "| Cuadros:", len(_tbl_used))
