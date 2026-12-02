# -*- coding: utf-8 -*-
"""Genera las diapositivas de la defensa (16:9) y el guion de exposición.

Salida:
    defensa/defensa_TC.html
    defensa/TC_Grupo401_Defensa.pdf  (tras render_defensa.py)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tc_system.config import FEATURE_LABELS  # noqa: E402

D = json.loads((ROOT / "results" / "resultados_tc.json").read_text(encoding="utf-8"))
DS, BASE, GA, COMP = D["dataset"], D["modelos_base"], D["ga"], D["comparacion"]
INT, FUZZY, IMP = D["integracion"], D["fuzzy"], D["importancias"]
CASES, ESC = FUZZY["casos"], FUZZY["escenarios"]
REPO_URL = os.environ.get(
    "TC_REPO_URL", "https://github.com/Dennis970811/TC_Grupo401_Nefrologia"
)


def n(x, d=2):
    return f"{float(x):.{d}f}".replace(".", ",")


def pc(x, d=1):
    return f"{float(x) * 100:.{d}f}".replace(".", ",")


LABEL = lambda v: FEATURE_LABELS.get(v, v)  # noqa: E731

lb, ag = COMP["linea_base"], COMP["con_ag"]
sel = GA["variables"]

CSS = r"""
@page{ size:338mm 190mm; margin:0 }
*{box-sizing:border-box;margin:0;padding:0}
html,body{background:#fff}
body{font-family:"Helvetica","Arial",sans-serif;color:#1b2733}
.slide{
  width:338mm;height:190mm;position:relative;overflow:hidden;background:#fff;
  padding:13mm 15mm 12mm;break-after:page;display:flex;flex-direction:column;
}
.slide:last-child{break-after:auto}
.slide::before{content:"";position:absolute;left:0;top:0;width:100%;height:3.2mm;
  background:linear-gradient(90deg,#12324a 0%,#12324a 62%,#1f6f6b 62%,#1f6f6b 82%,#b06a3b 82%,#b06a3b 100%)}
.kicker{font-size:10.5pt;letter-spacing:.16em;text-transform:uppercase;color:#1f6f6b;font-weight:700}
h1{font-size:26pt;color:#12324a;line-height:1.15;margin-top:2mm;font-weight:700}
h2.rule{font-size:25pt;color:#12324a;line-height:1.16;margin:1.5mm 0 1mm;font-weight:700}
.sub{font-size:13pt;color:#5d6b78;margin-top:1.5mm;line-height:1.3}
.body{flex:1;display:flex;gap:9mm;margin-top:6mm;min-height:0}
.col{flex:1;min-width:0;display:flex;flex-direction:column}
.col.wide{flex:1.25}
ul{list-style:none;margin:0}
li{position:relative;padding-left:6.5mm;margin-bottom:4.2mm;font-size:14.2pt;line-height:1.32}
li::before{content:"";position:absolute;left:0;top:2.1mm;width:2.6mm;height:2.6mm;
  background:#1f6f6b;border-radius:.6mm}
li b{color:#12324a}
li .hl{background:#fdf1e7;padding:0 1mm;border-radius:.8mm;color:#8a4b1f;font-weight:700}
.small li{font-size:12.6pt;margin-bottom:3.2mm}
.fig{flex:1;display:flex;align-items:center;justify-content:center;min-height:0}
.fig img{max-width:100%;max-height:100%;object-fit:contain;border:.4pt solid #d5dee5}
.cap{font-size:9.6pt;color:#5d6b78;margin-top:2.4mm;line-height:1.28}
.kpis{display:flex;gap:5mm;margin-top:4mm}
.kpi{flex:1;border-left:2.6mm solid #1f6f6b;background:#f2f7f9;padding:4mm 4.5mm}
.kpi .v{font-size:25pt;font-weight:700;color:#12324a;line-height:1}
.kpi .l{font-size:10.2pt;color:#5d6b78;margin-top:1.6mm;line-height:1.24}
.kpi.c{border-left-color:#b06a3b}
.kpi.n{border-left-color:#12324a}
table{width:100%;border-collapse:collapse;font-size:11.6pt}
th{background:#12324a;color:#fff;text-align:left;padding:2.4mm 2.6mm;font-size:10.2pt;font-weight:700}
td{padding:1.8mm 2.6mm;border-bottom:.4pt solid #d5dee5;vertical-align:top}
tr:nth-child(even) td{background:#f8fafb}
td.c,th.c{text-align:center}
.strong{font-weight:700;color:#12324a}
.note{background:#f2f7f9;border-left:2.6mm solid #b06a3b;padding:3.6mm 4.4mm;font-size:12.4pt;
  line-height:1.34;color:#1b2733;margin-top:5mm}
.note b{color:#12324a}
.pnum{position:absolute;right:13mm;bottom:6mm;font-size:9.4pt;color:#8a9aa8}
.tag{display:inline-block;background:#12324a;color:#fff;font-size:9.6pt;padding:1mm 2.4mm;
  border-radius:1mm;margin-right:2mm;letter-spacing:.04em}
.tag.t{background:#1f6f6b}.tag.c{background:#b06a3b}
.cover{justify-content:center;padding:0 26mm}
.cover h1{font-size:33pt;max-width:250mm}
.cover .sub{font-size:15pt;max-width:210mm}
.cover .meta{margin-top:14mm;font-size:12.4pt;color:#5d6b78;line-height:1.55}
.cover .repo{margin-top:7mm;background:#f2f7f9;border-left:2.6mm solid #1f6f5f;
  padding:3.4mm 4.2mm;font-size:11pt;color:#12324a}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:7mm;flex:1}
.card{background:#f2f7f9;border-top:2.2mm solid #1f6f6b;padding:4mm 4.6mm}
.card h3{font-size:13.4pt;color:#12324a;margin-bottom:2mm}
.card p{font-size:11.6pt;line-height:1.34;color:#3c4a57}
.card.c{border-top-color:#b06a3b}
.card.n{border-top-color:#12324a}
.flow{display:flex;align-items:center;gap:3mm;margin-top:4mm}
.flow .step{flex:1;background:#f2f7f9;border-left:2mm solid #1f6f6b;padding:3mm;font-size:10.8pt;line-height:1.28}
.flow .step b{display:block;color:#12324a;font-size:11.6pt;margin-bottom:1mm}
.flow .arr{color:#b06a3b;font-size:15pt;font-weight:700}
"""

slides: list[str] = []


def slide(num: int, kicker: str, title: str, body: str, cls: str = "") -> None:
    slides.append(
        f'<section class="slide {cls}"><div class="kicker">{kicker}</div>'
        f'<h2 class="rule">{title}</h2>{body}'
        f'<div class="pnum">{num}</div></section>'
    )


def fig(src: str, cap: str = "") -> str:
    cap_html = f'<div class="cap">{cap}</div>' if cap else ""
    return f'<div class="fig"><img src="../results/figures/{src}" alt=""></div>{cap_html}'


# 1 -------------------------------------------------------------------------
slides.append(f"""<section class="slide cover">
<div class="kicker">Trabajo de Curso · Inteligencia Artificial y Aprendizaje Automático · Grupo 401</div>
<h1>SAD-ERC: sistema inteligente de apoyo a la decisión para el tamizaje de enfermedad renal crónica</h1>
<div class="sub">Integración de aprendizaje automático, lógica difusa y algoritmos genéticos</div>
<div class="meta"><b>Dennis A. Rodríguez Larramendi</b><br>
Universidad de las Ciencias Informáticas · 2 de diciembre de 2026<br>
<span style="font-size:11pt">15 minutos de exposición + 5 de preguntas</span></div>
<div class="repo"><b>Repositorio:</b> {REPO_URL}<br>
<span style="font-size:10pt;color:#5d6b78">Pipeline reproducible · semilla 42 · pruebas unitarias incluidas</span></div>
<div class="pnum">1</div></section>""")

# 2 -------------------------------------------------------------------------
slide(2, "El problema", "Una exactitud alta puede esconder pacientes perdidos", f"""
<div class="body"><div class="col wide"><ul>
<li>La ERC es <b>asintomática durante años</b> y se detecta tarde.</li>
<li>Un umbral sobre la probabilidad trata igual <b>0,51 y 0,95</b>.</li>
<li>Un falso negativo y un falso positivo <b>no cuestan lo mismo</b>.</li>
<li>Pregunta de diseño: <span class="hl">¿qué debería hacer un médico con la salida del modelo?</span></li>
</ul>
<div class="kpis">
  <div class="kpi"><div class="v">96,25 %</div><div class="l">exactitud de la regresión logística</div></div>
  <div class="kpi c"><div class="v">3</div><div class="l">pacientes con ERC no detectados</div></div>
  <div class="kpi n"><div class="v">24 → 7</div><div class="l">variables tras el algoritmo genético</div></div>
</div></div>
<div class="col"><div class="note"><b>La cifra global no es el problema.</b> Es el resumen que oculta
el desbalance, el costo asimétrico de los errores y la incertidumbre del modelo.</div>
<div class="note" style="border-left-color:#1f6f6b"><b>Respuesta del proyecto:</b> separar
predicción (ML), priorización clínica (difuso) y selección de variables (AG), y hacer explícita
la incertidumbre en cada paso.</div></div></div>""")

# 3 -------------------------------------------------------------------------
slide(3, "Objetivos", "Tres módulos, un solo sistema", f"""
<div class="body"><div class="grid2">
<div class="card n"><h3>Módulo 1 · Aprendizaje automático</h3><p>Preprocesamiento sin fuga de
información, tres modelos supervisados, validación cruzada repetida y conjunto de prueba
reservado. Métrica principal: <b>F1 de la clase ERC</b>.</p></div>
<div class="card"><h3>Módulo 3 · Búsqueda y optimización</h3><p>Algoritmo genético desde cero
para seleccionar variables maximizando el F1 con penalización por parsimonia.</p></div>
<div class="card c"><h3>Módulo 2 · Conocimiento e incertidumbre</h3><p>Sistema Mamdani de 18
reglas que combina la probabilidad con creatinina y hemoglobina y produce prioridad, conducta y
alertas.</p></div>
<div class="card"><h3>Integración</h3><p>El AG define la entrada del modelo, el modelo alimenta
al difuso y el difuso añade conocimiento clínico. La salida es una <b>recomendación
explicable</b>, no una etiqueta.</p></div>
</div></div>""")

# 4 -------------------------------------------------------------------------
slide(4, "Datos", f"{DS['n_pacientes']} pacientes, 24 variables, 10 % de celdas faltantes", f"""
<div class="body"><div class="col"><ul class="small">
<li><b>Fuente:</b> UCI <i>Chronic Kidney Disease</i> (Rubini y Eswaran, 2015).</li>
<li><b>Clases:</b> {DS['n_ckd']} con ERC y {DS['n_no_ckd']} sin ERC ({pc(DS['pct_ckd'])} % positivos).</li>
<li><b>Variables:</b> 11 numéricas, 3 ordinales y 10 binarias.</li>
<li><b>Calidad:</b> {DS['celdas_faltantes']} celdas faltantes en {DS['variables_con_faltantes']} variables; sin duplicados.</li>
<li><b>Decisión:</b> imputar dentro del pipeline, nunca antes de partir. Eliminar pacientes
introduce sesgo de selección.</li>
<li><b>Particiones:</b> 320 entrenamiento / 80 prueba, estratificadas.</li>
</ul>
<div class="note" style="margin-top:2mm">Los faltantes se tratan como información: el
<i>ColumnTransformer</i> añade un indicador de ausencia por variable.</div></div>
<div class="col">{fig("fig_clinico.png", "Creatinina y hemoglobina separan parcialmente las clases: hay solapamiento en la zona de decisión.")}</div></div>""")

# 5 -------------------------------------------------------------------------
slide(5, "Arquitectura", "El flujo completo, de la analítica a la conducta", f"""
<div class="body" style="flex-direction:column">
<div class="fig" style="flex:1">{'<img src="../results/figures/fig_arquitectura.png" alt="">'}</div>
<div class="cap">El AG no es un experimento aparte: define las variables del modelo final. El
modelo entrega una probabilidad y el módulo difuso la convierte en prioridad y conducta.</div>
</div>""")

# 6 -------------------------------------------------------------------------
rows = "".join(
    f"<tr><td>{k}</td><td class='c'>{n(v['cv']['f1']['media'], 4)} ± {n(v['cv']['f1']['std'], 4)}</td>"
    f"<td class='c'>{n(v['cv']['recall']['media'], 4)}</td><td class='c'>{n(v['cv']['roc_auc']['media'], 4)}</td>"
    f"<td class='c strong'>{pc(v['holdout']['f1'])} %</td></tr>"
    for k, v in BASE.items()
)
slide(6, "Módulo 1 · Resultados", "Tres familias de modelos, la misma disciplina de validación", f"""
<div class="body"><div class="col wide">
<table><thead><tr><th>Modelo</th><th class="c">F1 CV (5×3)</th><th class="c">Recall CV</th>
<th class="c">AUC CV</th><th class="c">F1 test</th></tr></thead><tbody>{rows}</tbody></table>
<div class="cap">CV = validación cruzada estratificada 5×3 sobre 320 pacientes. Test = 80
pacientes reservados, evaluados una sola vez.</div>
<div class="note"><b>Lectura:</b> el bosque aleatorio es el mejor en CV y perfecto en prueba,
pero la diferencia con la SVM es menor que la incertidumbre de la partición. La elección no se
hace por una centésima de F1.</div></div>
<div class="col">{fig("fig_roc_pr.png", "ROC y precisión-recall. La curva PR es más sensible al desempeño sobre la clase ERC.")}</div></div>""")

# 7 -------------------------------------------------------------------------
slide(7, "Módulo 3 · Algoritmo genético", f"De 24 a {GA['n_variables']} variables con F1 comparable", f"""
<div class="body"><div class="col wide">{fig("fig_ga.png", "Convergencia y frecuencia de selección por variable en la población final.")}</div>
<div class="col"><ul class="small">
<li>Cromosoma binario de 24 genes; torneo, cruce uniforme (0,85), mutación 1/24, elitismo 2.</li>
<li>Aptitud: F1 en CV de 5 pliegues <b>− 0,005 · |ch|/24</b>.</li>
<li>{GA['evaluaciones']} evaluaciones en {n(GA['tiempo_s'], 0)} s con caché.</li>
<li>Seleccionadas: <b>{", ".join(LABEL(v) for v in sel)}</b>.</li>
<li class="hl">El AG descartó la creatinina: con esta muestra, hemoglobina y densidad urinaria bastan.</li>
</ul></div></div>""")

# 8 -------------------------------------------------------------------------
slide(8, "Módulo 3 · Honestidad de los resultados", "Mejor en validación cruzada, no en prueba", f"""
<div class="body"><div class="col wide">
<table><thead><tr><th>Configuración</th><th class="c">Var.</th><th class="c">F1 CV</th>
<th class="c">AUC CV</th><th class="c">F1 test</th><th class="c">Recall test</th></tr></thead><tbody>
<tr><td>Random Forest · línea base</td><td class="c">24</td><td class="c">{n(lb['cv']['f1']['media'], 4)}</td>
<td class="c">{n(lb['cv']['roc_auc']['media'], 4)}</td><td class="c strong">{pc(lb['holdout']['f1'], 2)} %</td>
<td class="c">{pc(lb['holdout']['recall'], 2)} %</td></tr>
<tr><td>Random Forest · con AG</td><td class="c strong">{ag['n_variables']}</td>
<td class="c">{n(ag['cv']['f1']['media'], 4)}</td><td class="c">{n(ag['cv']['roc_auc']['media'], 4)}</td>
<td class="c strong">{pc(ag['holdout']['f1'], 2)} %</td><td class="c">{pc(ag['holdout']['recall'], 2)} %</td></tr>
</tbody></table>
<div class="note"><b>El AG sube el F1 de CV (0,9926 → 0,9976) pero baja el F1 de prueba
(100 % → 97,96 %).</b> Con 80 pacientes, dos falsos negativos bastan. Se reporta tal cual: el AG
reduce el costo de recolección, no demuestra mejor generalización.</div></div>
<div class="col">{fig("fig_matrices.png", "Matrices de confusión: línea base (izquierda) y modelo con AG (derecha).")}</div></div>""")

# 9 -------------------------------------------------------------------------
slide(9, "Módulo 2 · Sistema difuso", "La probabilidad no es la decisión", f"""
<div class="body"><div class="col wide">{fig("fig_membresias.png", "Funciones de membresía: probabilidad, creatinina, hemoglobina y prioridad.")}</div>
<div class="col"><ul class="small">
<li>Entradas: <b>P(ERC)</b>, <b>creatinina</b> (mg/dL) y <b>hemoglobina</b> (g/dL).</li>
<li>18 reglas Mamdani; defusificación por centroide.</li>
<li>Salida: prioridad 0–100 → <b>baja &lt; 40</b>, <b>media 40–65</b>, <b>alta ≥ 65</b>.</li>
<li>Dos ideas clínicas: la creatinina muy alta o la anemia <b>escalan</b>; la probabilidad alta con
laboratorio normal <b>no urgente</b>.</li>
</ul></div></div>""")

# 10 ------------------------------------------------------------------------
slide(10, "Módulo 2 · Superficie de decisión", "Monótona en riesgo, sensata en los extremos", f"""
<div class="body" style="flex-direction:column">
<div class="fig" style="flex:1"><img src="../results/figures/fig_superficie.png" alt=""></div>
<div class="cap">La prioridad crece con la probabilidad y con la creatinina. La anemia (izquierda,
10 g/dL) eleva toda la superficie respecto a la hemoglobina normal (derecha, 14 g/dL).</div>
</div>""")

# 11 ------------------------------------------------------------------------
slide(11, "Integración", "Cuatro casos que muestran el valor y el límite", f"""
<div class="body"><div class="col wide">
<table><thead><tr><th class="c">Pac.</th><th class="c">Real</th><th class="c">Creat.</th>
<th class="c">Hemo.</th><th class="c">P(ERC)</th><th class="c">Prior.</th><th class="c">Categoría</th><th>Conducta</th></tr></thead><tbody>
<tr><td class="c">61</td><td class="c">ERC</td><td class="c">32,0</td><td class="c">—</td><td class="c">99 %</td><td class="c strong">80,1</td><td class="c">alta</td><td>Derivación prioritaria</td></tr>
<tr><td class="c">224</td><td class="c">ERC</td><td class="c">2,2</td><td class="c">—</td><td class="c">27 %</td><td class="c strong">50,0</td><td class="c">media</td><td>Consulta no urgente</td></tr>
<tr><td class="c">186</td><td class="c">ERC</td><td class="c">1,0</td><td class="c">—</td><td class="c">44 %</td><td class="c strong">19,9</td><td class="c">baja · gris</td><td>Repetir analítica</td></tr>
<tr><td class="c">270</td><td class="c">No ERC</td><td class="c">1,1</td><td class="c">14,3</td><td class="c">0,2 %</td><td class="c strong">22,7</td><td class="c">baja</td><td>Seguimiento primario</td></tr>
</tbody></table>
<div class="cap">El paciente 224 fue rescatado de «baja» a «media» por la creatinina. El 186 no
tenía alteraciones de laboratorio: el sistema lo marca en zona gris, no lo inventa.</div></div>
<div class="col">{fig("fig_decisiones.png", "Probabilidad frente a prioridad. La banda gris es la zona de incertidumbre (0,40–0,60).")}</div></div>""")

# 12 ------------------------------------------------------------------------
esc_rows = "".join(
    f"<tr><td>{e['escenario']}</td><td class='c'>{pc(e['prob_ml'])}</td>"
    f"<td class='c'>{n(e['creatinina'], 1)}</td><td class='c'>{n(e['hemoglobina'], 1)}</td>"
    f"<td class='c strong'>{n(e['prioridad'], 1)}</td><td class='c'>{e['categoria']}</td>"
    f"<td class='c'>{'sí' if e['cumple'] else 'no'}</td></tr>"
    for e in ESC
)
slide(12, "Validación del conocimiento", "Escenarios contrafactuales: 6 de 6", f"""
<div class="body"><div class="col wide">
<table><thead><tr><th>Escenario diseñado</th><th class="c">P(ML)</th><th class="c">Creat.</th>
<th class="c">Hemo.</th><th class="c">Prior.</th><th class="c">Categoría</th><th class="c">¿Esperado?</th></tr></thead>
<tbody>{esc_rows}</tbody></table>
<div class="cap">No son pacientes reales: son pruebas de caja blanca del conocimiento codificado,
con la categoría esperada fijada antes de ejecutar el motor.</div></div>
<div class="col"><div class="note"><b>El caso clave:</b> con P(ML) = 8 % y creatinina de 5,1 mg/dL,
la prioridad es 80,4/100 (alta). El conocimiento clínico corrige al modelo.</div>
<div class="note" style="border-left-color:#1f6f6b"><b>Y al revés:</b> con P(ML) = 94 % pero
laboratorio normal, la prioridad queda en 50/100 (media): no se deriva de urgencia sin
confirmación.</div></div></div>""")

# 13 ------------------------------------------------------------------------
slide(13, "Limitaciones", "Lo que el sistema no puede hacer", f"""
<div class="body"><div class="grid2">
<div class="card c"><h3>Muestra pequeña y única</h3><p>400 pacientes de una sola institución
(India, 2015). Las métricas cercanas al 100 % no son extrapolables a otra población.</p></div>
<div class="card c"><h3>Variables que son consecuencia</h3><p>Creatinina, albúmina o hemoglobina
son manifestaciones de la ERC: el modelo reconoce un patrón, no descubre la enfermedad.</p></div>
<div class="card c"><h3>Sesgo invisible</h3><p>Sin sexo, etnia ni nivel socioeconómico. La
ausencia de esas variables no elimina el sesgo: lo oculta.</p></div>
<div class="card c"><h3>Sin validación externa</h3><p>Antes de cualquier uso real se requiere
cohorte externa, aprobación ética y auditoría de equidad por subgrupos.</p></div>
</div></div>""")

# 14 ------------------------------------------------------------------------
slide(14, "Conclusiones", "Por qué la exactitud no basta", f"""
<div class="body"><div class="col wide"><ul>
<li>La exactitud <b>promedia errores que no son equivalentes</b>: un falso negativo de ERC pesa
más que un falso positivo.</li>
<li>Oculta el <b>desbalance</b>, el <b>costo asimétrico</b> y la <b>incertidumbre</b>: 0,44 y 0,04
producen la misma etiqueta con umbral 0,5, pero no la misma conducta.</li>
<li>El módulo de conocimiento <b>no arregla el modelo</b>: añade una capa de control que interpreta
la salida, la confronta con evidencia independiente y hace explícitas las reglas.</li>
<li>El sistema también demostró que <b>el óptimo estadístico no es el óptimo clínico</b>: el AG
descartó la creatinina y el módulo difuso la recuperó.</li>
</ul></div>
<div class="col"><div class="kpi n" style="margin-bottom:5mm"><div class="v">{n(ag['cv']['f1']['media'], 4)}</div>
<div class="l">F1 medio en validación cruzada del modelo final (7 variables)</div></div>
<div class="kpi"><div class="v">{n(INT['auc_prioridad'], 3)}</div><div class="l">AUC de la prioridad difusa como ordenador de riesgo</div></div>
<div class="kpi c"><div class="v">6 / 6</div><div class="l">escenarios contrafactuales con la categoría esperada</div></div></div></div>""")

# 15 ------------------------------------------------------------------------
slide(15, "Cierre", "Aportes y trabajo futuro", f"""
<div class="body"><div class="col wide"><ul class="small">
<li><b>Aporte 1:</b> pipeline reproducible y probado (14 pruebas unitarias) con validación
cruzada repetida y hold-out intacto.</li>
<li><b>Aporte 2:</b> AG desde cero con trazabilidad de convergencia, diversidad y frecuencia de
variables.</li>
<li><b>Aporte 3:</b> módulo difuso de 18 reglas que convierte probabilidades en conductas y
declara la incertidumbre.</li>
<li><b>Aporte 4:</b> análisis crítico de los resultados, incluidos los que no favorecen al sistema.</li>
<li><b>Trabajo futuro:</b> cohorte externa, curvas de calibración, variables socioeconómicas y
evaluación de aceptación clínica.</li>
</ul></div>
<div class="col"><div class="note" style="border-left-color:#12324a"><b>Repositorio público</b><br>
<span style="font-size:11pt">{REPO_URL}</span><br><br>
<code style="font-size:10pt">python scripts/run_pipeline.py</code><br>
<code style="font-size:10pt">python scripts/demo_sistema.py</code></div>
<div class="note" style="border-left-color:#b06a3b;font-size:13pt"><b>Gracias.</b> Preguntas del
tribunal.</div></div></div>""")

out = ROOT / "defensa" / "defensa_TC.html"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(
    '<!DOCTYPE html><html lang="es"><head><meta charset="UTF-8">'
    f"<title>Defensa TC · SAD-ERC</title><style>{CSS}</style></head><body>"
    + "".join(slides) + "</body></html>",
    encoding="utf-8",
)
print("HTML:", out, "| diapositivas:", len(slides))
