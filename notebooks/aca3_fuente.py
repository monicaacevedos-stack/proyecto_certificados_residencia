# %% [markdown]
# # Certificados de residencia: evaluación final, explicabilidad y datos del tablero (ACA 3, v1.0)
#
# **Especialización en Analítica de Datos, CUN.** Integrantes: Mónica Acevedo Sánchez e Ingrid Vanessa López Tautiva.
#
# Este cuaderno cierra el objetivo 3 y prepara el objetivo 4:
#
# 1. Comparación estadística de los doce modelos con `results/tables/metricas_por_particion.csv` (ACA 2): Friedman, Nemenyi y Wilcoxon con corrección de Holm.
# 2. Revisión del umbral de decisión: la búsqueda se repite sin el umbral y este se elige después, solo con validación.
# 3. Intervalos de confianza del 95 %, ablación y prueba estadística de la ablación por grupos.
# 4. Explicabilidad con SHAP, contraste con importancia por permutación y análisis de errores.
# 5. Datos del tablero y validación de totales contra la fuente original.
#
# **Cómo correrlo:** *Entorno de ejecución > Ejecutar todo* (unos minutos en CPU). La búsqueda de Optuna del ACA 3 ya está guardada en `results/tables/optuna_trials_aca3.csv`; para repetirla, ejecuta `python scripts/busqueda_sin_umbral.py`.

# %%
import json, os, platform, subprocess, sys, time, warnings
from importlib.metadata import version
from pathlib import Path

REPO_URL = 'https://github.com/monicaacevedos-stack/proyecto_certificados_residencia.git'
if Path('/content').exists() and not Path('proyecto_certificados_residencia').exists():
    subprocess.run(['git', 'clone', REPO_URL], check=True)
if Path('proyecto_certificados_residencia').exists():
    os.chdir('proyecto_certificados_residencia')
if Path.cwd().name == 'notebooks':
    os.chdir('..')
if Path('/content').exists():
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], check=True)
BASE = Path.cwd()
sys.path.insert(0, str(BASE/'src'))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score

from certificados.caracteristicas import GRUPOS, NUMERICAS, TimeSeriesSplitPorDia, construir_base
from certificados.evaluacion import (REJILLA_UMBRAL, bootstrap_dias, friedman_nemenyi, grupos_sin_diferencia, holm, ic_t, mejor_umbral,
                                     puntajes_cv, umbral_progresivo, wilcoxon_holm)
from certificados.modelado import AJUSTABLES, MODELOS, SIN_AJUSTE, ajustar, evaluar_cv, metricas, pipeline_modelo, puntaje

warnings.filterwarnings('ignore')
SEMILLA, ALFA, N_BOOT = 42, .05, 5000
TAB, FIG = BASE/'results/tables', BASE/'results/figures'
AZUL, NARANJA, AGUA, TINTA, TINTA2, REJILLA, GRIS = '#2a78d6', '#eb6834', '#1baf7a', '#0b0b0b', '#52514e', '#e4e3df', '#a3a29a'
plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 200, 'savefig.bbox': 'tight', 'savefig.facecolor': 'white', 'font.family': 'DejaVu Sans', 'font.size': 10,
                     'text.color': TINTA, 'axes.labelcolor': TINTA2, 'axes.edgecolor': REJILLA, 'axes.grid': True, 'axes.axisbelow': True, 'grid.color': REJILLA, 'grid.linewidth': .7,
                     'xtick.color': TINTA2, 'ytick.color': TINTA2, 'xtick.bottom': False, 'ytick.left': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlelocation': 'left', 'axes.titlesize': 11, 'axes.titleweight': 'bold', 'legend.frameon': False})
RES = {}
def guardar(t, nombre, titulo):
    t.to_csv(TAB/f'{nombre}.csv', index=False, encoding='utf-8-sig'); print(titulo)
    try: display(t)
    except NameError: print(t.to_string())
def figura(fig, nombre):
    fig.savefig(FIG/f'{nombre}.png'); plt.show(); plt.close(fig)
def ds(s, d=3): return f'{np.mean(s):.{d}f} ± {np.std(s, ddof=1):.{d}f}'
def ic(a, b, d=3): return f'[{a:.{d}f}; {b:.{d}f}]'

# %% [markdown]
# ## 1. Datos y partición
# Las mismas del ACA 2: la prueba final son las solicitudes desde el 2026-01-06 y la validación son 10 cortes temporales por días completos.

# %%
base = construir_base(pd.read_csv(BASE/'data/processed/cartagena_limpio.csv', parse_dates=['fecha_ingreso']))
CORTE = base['fecha_ingreso'].iloc[int(len(base)*.8)].normalize()
ent = base[base['fecha_ingreso'] < CORTE].reset_index(drop=True)
pru = base[base['fecha_ingreso'] >= CORTE].reset_index(drop=True)
y_ent, y_pru, F = ent['rechazo'], pru['rechazo'], ent['fecha_ingreso']
cv = TimeSeriesSplitPorDia(10)
sel = pd.read_csv(TAB/'tabla_seleccion_variables.csv', encoding='utf-8-sig')
SELECCION, TODAS = sel.loc[sel['Decisión'].eq('Se conserva'), 'Variable'].tolist(), sel['Variable'].tolist()
def mejores(archivo, col):
    t = pd.read_csv(TAB/archivo, encoding='utf-8-sig')
    return {m: json.loads(g.sort_values(col, ascending=False, kind='stable').iloc[0]['Parámetros']) for m, g in t.groupby('Modelo')}
P2 = mejores('optuna_trials.csv', 'F1-macro medio (validación)')
P3 = mejores('optuna_trials_aca3.csv', 'F1-macro medio (validación, umbral 0,5)')
print(CORTE.date(), len(ent), len(pru), len(SELECCION), 'variables')

# %% [markdown]
# ## 2. Comparación estadística de la batería (particiones del ACA 2)
# Friedman pregunta si todos los modelos rinden igual. Si se rechaza, Nemenyi dice qué pares difieren (diferencia crítica) y Wilcoxon con Holm compara cada modelo con la mejor línea base.

# %%
mpp = pd.read_csv(TAB/'metricas_por_particion.csv', encoding='utf-8-sig')
mpp = mpp[mpp['Modelo'].isin(MODELOS)]
REF = 'Base estratificada'
FR, WX = {}, {}
for met in ('F1-macro', 'AUC-ROC'):
    ancho = mpp.pivot(index='Partición', columns='Modelo', values=met)[list(MODELOS)]
    FR[met], WX[met] = friedman_nemenyi(ancho, ALFA), wilcoxon_holm(ancho, REF)

def diagrama_dc(ax, r, titulo):
    rg, dc, k = r['rangos'], r['DC'], len(r['rangos'])
    ax.axis('off'); ax.set_title(titulo, pad=14)
    medio = (k + 1)//2
    ax.set_xlim(-2.6, k + 3.6); ax.set_ylim(-(medio + 1.2), 1.9)
    ax.plot([1, k], [0, 0], color=TINTA, lw=1.2)
    for t in range(1, k + 1):
        ax.plot([t, t], [0, .12], color=TINTA, lw=1); ax.text(t, .2, str(t), ha='center', va='bottom', fontsize=8, color=TINTA2)
    ax.plot([1, 1 + dc], [1.25, 1.25], color=NARANJA, lw=2.5); ax.text(1 + dc/2, 1.35, f'Diferencia crítica = {dc:.2f}'.replace('.', ','), ha='center', va='bottom', fontsize=8.5, color=NARANJA)
    tramos = grupos_sin_diferencia(rg, dc)
    for i, (a, b) in enumerate(tramos):
        y = -.3 - .22*i
        ax.plot([rg.iloc[a] - .06, rg.iloc[b] + .06], [y, y], color=AZUL, lw=4, solid_capstyle='butt')
    y0 = -.3 - .22*len(tramos) - .35
    for i, (m, v) in enumerate(rg.items()):
        izq = i < medio
        y = y0 - .62*(i if izq else k - 1 - i)
        x = .4 if izq else k + .6
        ax.plot([v, v, x], [0, y, y], color=GRIS, lw=.9)
        ax.text(x + (-.1 if izq else .1), y, f'{m} ({v:.2f})'.replace('.', ','), ha='right' if izq else 'left', va='center', fontsize=8.5, color=NARANJA if m.startswith('Base') else TINTA)
    ax.set_ylim(y0 - .62*medio, 2)

fig, axs = plt.subplots(2, 1, figsize=(9.6, 7.4))
diagrama_dc(axs[0], FR['F1-macro'], 'a) F1-macro (métrica principal)')
diagrama_dc(axs[1], FR['AUC-ROC'], 'b) AUC-ROC (capacidad de ordenar)')
fig.subplots_adjust(hspace=.18)
figura(fig, 'fig12_diferencia_critica')

# %%
def fila_friedman(nombre, r): return {'Comparación': nombre, 'Modelos': len(r['rangos']), 'Cortes': 10, 'χ² de Friedman': round(r['chi2'], 2), 'Grados de libertad': r['gl'], 'p': r['p'], 'W de Kendall': round(r['W'], 3), 'Diferencia crítica (Nemenyi)': round(r['DC'], 2),
                                      'Mejor rango': f"{r['rangos'].index[0]} ({r['rangos'].iloc[0]:.2f})", 'Modelos ajustados mejores que la base (Nemenyi)': int((r['rangos'][REF] - r['rangos'].drop([m for m in SIN_AJUSTE if m in r['rangos'].index]) > r['DC']).sum())}
sin_ingenuas = mpp[~mpp['Modelo'].isin(['Base mayoritaria', 'Base tasa previa'])].pivot(index='Partición', columns='Modelo', values='F1-macro')
FR['F1 sin bases ingenuas'] = friedman_nemenyi(sin_ingenuas, ALFA)
tw = WX['F1-macro'].merge(WX['AUC-ROC'], on='Modelo', suffixes=(' F1', ' AUC'))
guardar(tw.round(5), 'tabla_wilcoxon_base', 'Wilcoxon con Holm: cada modelo frente a la base estratificada')

# %% [markdown]
# ## 3. Revisión del umbral de decisión
# En el ACA 2 el umbral se buscó dentro de Optuna. Aquí la búsqueda se hizo con la predicción por defecto y el umbral se elige después con la curva de precisión y exhaustividad de validación.
# En cada corte se usa el umbral elegido **solo con los cortes anteriores** (0,5 en el primero), de modo que la métrica no conoce sus propias respuestas. Para la prueba se usa el umbral de los 10 cortes juntos.

# %%
filas, part3, OOF, UMB = [], [], {}, {}
for m in AJUSTABLES:
    # a) parámetros del ACA 2: cuánto del F1-macro dependía de haber elegido el umbral con las mismas particiones
    o2 = puntajes_cv(m, SELECCION, P2[m], ent, y_ent, F, cv, SEMILLA); u2 = umbral_progresivo(o2)
    f2 = [f1_score(g['y'], g['score'] >= u2[k], average='macro') for k, g in o2.groupby('corte')]
    # b) estrategia revisada: parámetros buscados sin umbral + umbral posterior
    o3 = puntajes_cv(m, SELECCION, P3[m], ent, y_ent, F, cv, SEMILLA); u3 = umbral_progresivo(o3)
    for k, g in o3.groupby('corte'):
        part3.append({'Modelo': m, 'Partición': k, 'Umbral': u3[k], **metricas(g['y'], (g['score'] >= u3[k]).astype(int), g['score'])})
    OOF[m], UMB[m] = o3, mejor_umbral(o3['y'], o3['score'])
    pipe = pipeline_modelo(m, SELECCION, P3[m], SEMILLA); t0 = time.perf_counter(); ajustar(pipe, m, ent, y_ent); seg = time.perf_counter() - t0
    s = puntaje(pipe, pru); mt = metricas(y_pru, (s >= UMB[m]).astype(int), s)
    a2 = mpp[mpp['Modelo'].eq(m)]['F1-macro']; a3 = [x['F1-macro'] for x in part3 if x['Modelo'] == m]
    filas.append({'Modelo': m, 'F1 ACA 2 (umbral en Optuna)': a2.mean(), 'F1 ACA 2 con umbral honesto': np.mean(f2), 'Optimismo del umbral': a2.mean() - np.mean(f2),
                  'F1 estrategia revisada': np.mean(a3), 'sd': np.std(a3, ddof=1), 'AUC-ROC validación': np.mean([x['AUC-ROC'] for x in part3 if x['Modelo'] == m]), 'Umbral final': UMB[m], 'F1 prueba': mt['F1-macro'], 'AUC-ROC prueba': mt['AUC-ROC'], 'Tiempo (s)': seg})
for m in SIN_AJUSTE:
    part3 += [{'Modelo': m, 'Partición': int(r['Partición']), 'Umbral': np.nan, **{c: r[c] for c in ('F1-macro', 'AUC-ROC', 'AUC-PR', 'MCC', 'Sensibilidad rechazo', 'Precisión rechazo')}} for _, r in mpp[mpp['Modelo'].eq(m)].iterrows()]
mpp3 = pd.DataFrame(part3); mpp3.round(5).to_csv(TAB/'metricas_por_particion_aca3.csv', index=False, encoding='utf-8-sig')
rev = pd.DataFrame(filas).sort_values('F1 estrategia revisada', ascending=False).reset_index(drop=True)
guardar(rev.round(4), 'tabla_revision_umbral', 'Efecto de sacar el umbral de la búsqueda')
ancho3 = mpp3.pivot(index='Partición', columns='Modelo', values='F1-macro')[list(MODELOS)]
FR['F1 revisada'], WX['F1 revisada'] = friedman_nemenyi(ancho3, ALFA), wilcoxon_holm(ancho3, REF)
fr = pd.DataFrame([fila_friedman('F1-macro, doce modelos', FR['F1-macro']), fila_friedman('F1-macro, sin las dos bases ingenuas', FR['F1 sin bases ingenuas']), fila_friedman('AUC-ROC, doce modelos', FR['AUC-ROC']), fila_friedman('F1-macro, estrategia revisada', FR['F1 revisada'])])
guardar(fr, 'tabla_friedman', 'Prueba de Friedman y diferencia crítica de Nemenyi')
guardar(WX['F1 revisada'].round(5), 'tabla_wilcoxon_base_aca3', 'Wilcoxon con Holm, estrategia revisada')
MEJOR = rev.loc[0, 'Modelo']  # regla del protocolo: mayor F1-macro medio en validación
PM, UM = P3[MEJOR], UMB[MEJOR]
print('Modelo final:', MEJOR, PM, 'umbral', UM)

# %%
o = OOF[MEJOR]
pr, rc, th = precision_recall_curve(o['y'], o['score'])
f1s = [f1_score(o['y'], o['score'] >= u, average='macro') for u in REJILLA_UMBRAL]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].plot(rc[:-1], pr[:-1], color=AZUL, lw=1.8); ax[0].axhline(o['y'].mean(), color=GRIS, ls='--', lw=1.2)
ax[0].text(.98, o['y'].mean() + .012, 'azar', color=TINTA2, fontsize=8.5, ha='right')
j = np.searchsorted(th, UM); ax[0].plot(rc[j], pr[j], 'o', color=NARANJA, ms=8); ax[0].annotate(f'umbral {UM:.2f}'.replace('.', ','), (rc[j], pr[j]), xytext=(8, 10), textcoords='offset points', color=NARANJA, fontsize=9)
ax[0].set(xlabel='Exhaustividad (rechazos detectados)', ylabel='Precisión', ylim=(0, .6), title='a) Precisión y exhaustividad en validación')
ax[1].plot(REJILLA_UMBRAL, f1s, color=AZUL, lw=1.8); ax[1].axvline(UM, color=NARANJA, lw=1.5); ax[1].axvline(.5, color=GRIS, ls='--', lw=1.2)
ax[1].set(xlabel='Umbral de decisión', ylabel='F1-macro', title='b) F1-macro según el umbral'); ax[1].text(.5 - .01, min(f1s) + .01, 'por defecto', rotation=90, fontsize=8, color=TINTA2, ha='right')
fig.tight_layout(); figura(fig, 'fig13_umbral_posterior')
RES['pr'] = {'precision': float(pr[j]), 'exhaustividad': float(rc[j]), 'ap': float(average_precision_score(o['y'], o['score'])), 'tasa': float(o['y'].mean()), 'f1_05': float(f1s[45]), 'f1_u': float(max(f1s))}

# %% [markdown]
# ## 4. Intervalos de confianza del 95 %
# En validación, t de Student sobre los 10 cortes. En la prueba, bootstrap por días completos con 5.000 remuestreos: las solicitudes de un mismo día comparten carga y criterio, así que no se remuestrean por separado.

# %%
final = pipeline_modelo(MEJOR, SELECCION, PM, SEMILLA); ajustar(final, MEJOR, ent, y_ent)
s_pru = puntaje(final, pru); pred = (s_pru >= UM).astype(int)
bases = {m: pipeline_modelo(m, SELECCION, None, SEMILLA).fit(ent, y_ent) for m in SIN_AJUSTE}
preds = {MEJOR: pred, **{m: b.predict(pru) for m, b in bases.items()}}
bt = bootstrap_dias(y_pru, pru['fecha_ingreso'].dt.normalize(), preds, N_BOOT, SEMILLA)
q = lambda x: np.percentile(x, [2.5, 97.5])
filas = []
for m in [MEJOR, REF, 'Base mayoritaria', 'Base tasa previa']:
    v = ancho3[m]
    filas.append({'Modelo': m, 'F1-macro validación': round(v.mean(), 3), 'IC 95 % validación': ic(*ic_t(v)), 'F1-macro prueba': round(f1_score(y_pru, preds[m], average='macro'), 3), 'IC 95 % prueba': ic(*q(bt[m]))})
dv, db = ancho3[MEJOR] - ancho3[REF], bt[MEJOR] - bt[REF]
filas.append({'Modelo': f'Diferencia: {MEJOR} − {REF}', 'F1-macro validación': round(dv.mean(), 3), 'IC 95 % validación': ic(*ic_t(dv)), 'F1-macro prueba': round(filas[0]['F1-macro prueba'] - filas[1]['F1-macro prueba'], 3), 'IC 95 % prueba': ic(*q(db))})
guardar(pd.DataFrame(filas), 'tabla_intervalos', 'Intervalos de confianza del 95 %')
# La base estratificada predice al azar: su valor con una sola semilla es un sorteo. Se muestra su distribución con 200 semillas.
rng = [np.random.default_rng(s) for s in range(200)]
az = [f1_score(y_pru, r.random(len(y_pru)) < y_ent.mean(), average='macro') for r in rng]
RES['base_200_semillas'] = {'media': float(np.mean(az)), 'p2.5': float(q(az)[0]), 'p97.5': float(q(az)[1])}
RES['wilcoxon_final'] = WX['F1 revisada'].set_index('Modelo').loc[MEJOR].to_dict()
mt = metricas(y_pru, pred, s_pru)
cm = {'VP': int(((pred == 1) & (y_pru == 1)).sum()), 'FP': int(((pred == 1) & (y_pru == 0)).sum()), 'FN': int(((pred == 0) & (y_pru == 1)).sum()), 'VN': int(((pred == 0) & (y_pru == 0)).sum())}
RES.update({'mejor': MEJOR, 'params': PM, 'umbral': UM, 'prueba': mt, 'cm': cm, 'dif_val': [float(dv.mean()), *map(float, ic_t(dv))], 'dif_pru': [float(f1_score(y_pru, pred, average='macro') - f1_score(y_pru, preds[REF], average='macro')), *map(float, q(db))]})
print(RES['base_200_semillas'], mt, cm)

# %% [markdown]
# ## 5. Ablación del modelo final
# Se quita una decisión a la vez, con los mismos cortes. El umbral se vuelve a elegir en cada variante con la misma regla, porque quitar el balanceo cambia la escala de las probabilidades.

# %%
SIN_FE = ['tiempo_residencia_anios', 'tipo_documento', 'calidad_solicitante', 'barrio_onehot', 'juramento']
def sin_balanceo(nombre, variables, p, semilla):
    pipe = pipeline_modelo(nombre, variables, p, semilla); est = pipe.named_steps['modelo']
    if 'class_weight' in est.get_params(): est.set_params(class_weight=None)
    return pipe
def variante(variables, p, construir=None, fijo=None):
    n, bal = MEJOR, construir is not sin_balanceo  # en XGBoost y MLP el balanceo entra como pesos de muestra al ajustar
    o = puntajes_cv(n, variables, p, ent, y_ent, F, cv, SEMILLA, construir, bal); u = umbral_progresivo(o)
    f = np.array([f1_score(g['y'], g['score'] >= (fijo or u[k]), average='macro') for k, g in o.groupby('corte')])
    a = np.array([roc_auc_score(g['y'], g['score']) for _, g in o.groupby('corte')])
    pipe = (construir or pipeline_modelo)(n, variables, p, SEMILLA); ajustar(pipe, n, ent, y_ent, bal); s = puntaje(pipe, pru)
    return f, a, f1_score(y_pru, s >= (fijo or mejor_umbral(o['y'], o['score'])), average='macro')
VAR = {'Modelo completo': (SELECCION, PM), 'Sin variables creadas (solo las de la fuente)': (SIN_FE, PM), 'Sin selección de variables (30 candidatas)': (TODAS, PM),
       'Sin balanceo de clases': (SELECCION, PM, sin_balanceo), 'Sin optimización (hiperparámetros por defecto)': (SELECCION, {}), 'Sin ajuste del umbral (0,5)': (SELECCION, PM, None, .5)}
R = {k: variante(*v) for k, v in VAR.items()}
f0, a0 = R['Modelo completo'][:2]
abl = pd.DataFrame([{'Variante': k, 'Variables': len(VAR[k][0]), 'F1-macro (validación)': f.mean(), 'IC inferior': ic_t(f)[0], 'IC superior': ic_t(f)[1], 'Cambio en F1-macro': (f - f0).mean(), 'p Wilcoxon': np.nan if k == 'Modelo completo' else stats.wilcoxon(f, f0).pvalue,
                     'AUC-ROC (validación)': a.mean(), 'Cambio en AUC-ROC': (a - a0).mean(), 'F1-macro (prueba)': t} for k, (f, a, t) in R.items()])
abl.loc[1:, 'p (Holm)'] = holm(abl.loc[1:, 'p Wilcoxon'])
guardar(abl.round(4), 'ablacion', f'Ablación del modelo final ({MEJOR})')

# %% [markdown]
# ## 6. ¿La caída al quitar un grupo de variables supera el ruido?
# Prueba estadística sobre la Tabla 34 del ACA 2: LightGBM con sus parámetros de entonces, corte a corte.

# %%
r0 = evaluar_cv('LightGBM', SELECCION, P2['LightGBM'], ent, y_ent, F, cv, SEMILLA)
filas = []
for g, vs in GRUPOS.items():
    r = evaluar_cv('LightGBM', [v for v in SELECCION if v not in vs], P2['LightGBM'], ent, y_ent, F, cv, SEMILLA)
    fila = {'Grupo retirado': g}
    for met in ('F1-macro', 'AUC-ROC'):
        d = (r[met] - r0[met]).to_numpy()
        fila |= {f'Cambio {met}': d.mean(), f'IC inf {met}': ic_t(d)[0], f'IC sup {met}': ic_t(d)[1], f'Cortes que empeoran {met}': int((d < 0).sum()), f'p {met}': stats.wilcoxon(d).pvalue}
    filas.append(fila)
gr = pd.DataFrame(filas)
for met in ('F1-macro', 'AUC-ROC'): gr[f'p Holm {met}'] = holm(gr[f'p {met}'])
guardar(gr.sort_values('Cambio AUC-ROC').round(4), 'tabla_ablacion_grupos_prueba', 'Prueba estadística de la ablación por grupos')

# %% [markdown]
# ## 7. Explicabilidad con SHAP
# Valores SHAP del modelo final sobre la prueba (en log-odds para los modelos de árboles y lineales). Un valor positivo empuja hacia el rechazo.

# %%
prep, est = final[:-1], final.named_steps['modelo']
nombres = [{'barrio': 'barrio_te'}.get(str(n), str(n)) for n in prep.get_feature_names_out()]
XT, XE = pd.DataFrame(prep.transform(pru), columns=nombres), pd.DataFrame(prep.transform(ent), columns=nombres)
esc = prep.named_steps['prep'].named_transformers_['num'].named_steps['standardscaler']
num = [v for v in NUMERICAS if v in SELECCION]
def legible(X):  # deshace el escalado para mostrar años, solicitudes y proporciones
    Z = X.copy()
    for i, c in enumerate(num): Z[c] = X[c]*esc.scale_[i] + esc.mean_[i]
    return Z
ZT = legible(XT)
def explicar(X):
    if MEJOR in ('Regresión logística', 'Lasso logístico (L1)'): e = shap.LinearExplainer(est, XE)
    elif MEJOR in ('LightGBM', 'XGBoost', 'Random Forest', 'Árbol de decisión'): e = shap.TreeExplainer(est)
    else: e = shap.Explainer(lambda z: est.predict_proba(z)[:, 1], shap.sample(XE, 200, random_state=SEMILLA))
    v = e(X); 
    return v[..., 1] if v.values.ndim == 3 else v
SV = explicar(XT); SV.data = ZT.to_numpy(); SV.feature_names = nombres
imp = pd.Series(np.abs(SV.values).mean(0), nombres).sort_values(ascending=False)
sv_ent = explicar(XE); imp_ent = pd.Series(np.abs(sv_ent.values).mean(0), nombres)
RES['shap_rho_ent_pru'] = float(stats.spearmanr(imp, imp_ent[imp.index])[0]); RES['shap_base'] = float(np.ravel(SV.base_values)[0])
RES['shap_media_ent'], RES['shap_media_pru'] = float(sv_ent.values.sum(1).mean()), float(SV.values.sum(1).mean())
plt.figure(); shap.summary_plot(SV.values, ZT, max_display=12, show=False, plot_size=(8.6, 5), color_bar_label='Valor de la variable')
ax = plt.gca(); ax.set_xlabel('Valor SHAP: a la derecha, empuja hacia el rechazo'); fig = plt.gcf()
fig.axes[-1].set_yticklabels(['Bajo', 'Alto']); figura(fig, 'fig14_shap_resumen')

# %%
TOP3 = imp.index[:3].tolist()
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
for ax, v in zip(axs, TOP3):
    x, s = ZT[v].to_numpy(), SV.values[:, nombres.index(v)]
    ax.scatter(x, s, s=7, color=AZUL, alpha=.3, lw=0); ax.axhline(0, color=GRIS, lw=1)
    c = pd.qcut(x, 12, duplicates='drop'); m = pd.DataFrame({'x': x, 's': s}).groupby(c, observed=True).median(); ax.plot(m['x'], m['s'], color=NARANJA, lw=2, marker='o', ms=4)
    ax.set_title(v, fontsize=9.5); ax.set_xlabel('Valor de la variable')
axs[0].set_ylabel('Valor SHAP'); fig.tight_layout(); figura(fig, 'fig15_shap_dependencia')
RES['dependencia'] = {v: pd.DataFrame({'x': ZT[v], 's': SV.values[:, nombres.index(v)]}).groupby(pd.qcut(ZT[v], 5, duplicates='drop'), observed=True).agg({'x': ['min', 'median', 'max'], 's': 'median'}).round(3).to_numpy().tolist() for v in TOP3}

# %%
# Tres casos: un acierto, una alerta falsa y un rechazo no detectado. Se eligen por regla, no a mano.
vp, fp, fn = (np.flatnonzero((pred == a) & (y_pru == b)) for a, b in ((1, 1), (1, 0), (0, 1)))
casos = {'Rechazo anticipado': vp[np.argmax(s_pru[vp])], 'Alerta falsa': fp[np.argmax(s_pru[fp])], 'Rechazo no detectado': fn[np.argmin(s_pru[fn])]}
fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.9)); RES['casos'] = {}
for ax, (t, i) in zip(axs, casos.items()):
    v = pd.Series(SV.values[i], nombres); top = v.abs().nlargest(6).index; w = v[top][::-1]
    ax.barh([f'{n} = {ZT.loc[i, n]:.2f}'.replace('.', ',') for n in w.index], w, color=[NARANJA if z > 0 else AZUL for z in w]); ax.axvline(0, color=TINTA2, lw=.8); ax.grid(axis='y', visible=False)
    ax.set_title(f'{t}\npuntaje {s_pru[i]:.2f}'.replace('.', ','), fontsize=9.5); ax.tick_params(axis='y', labelsize=7.8); ax.set_xlabel('Valor SHAP')
    RES['casos'][t] = {'puntaje': float(s_pru[i]), 'mes': str(pru.loc[i, 'fecha_ingreso'])[:7], 'top': {n: [round(float(ZT.loc[i, n]), 3), round(float(v[n]), 3)] for n in top}}
fig.tight_layout(); figura(fig, 'fig16_shap_casos')

# %%
# Contraste: importancia por permutación en la prueba (caída del AUC-ROC al desordenar cada variable transformada)
pi = permutation_importance(est, XT.to_numpy() if not hasattr(est, 'feature_names_in_') else XT.set_axis(est.feature_names_in_, axis=1), y_pru, scoring='roc_auc', n_repeats=30, random_state=SEMILLA)
ip = pd.DataFrame({'Variable': nombres, 'Importancia SHAP': [imp[n] for n in nombres], 'Importancia SHAP (entrenamiento)': [imp_ent[n] for n in nombres], 'Caída del AUC-ROC': pi.importances_mean, 'sd': pi.importances_std})
ip['Posición SHAP'] = ip['Importancia SHAP'].rank(ascending=False).astype(int); ip['Posición permutación'] = ip['Caída del AUC-ROC'].rank(ascending=False, method='first').astype(int)
g_de = {v: g for g, vs in GRUPOS.items() for v in vs}; ip.insert(1, 'Grupo', ip['Variable'].map(g_de))
RES['rho_shap_perm'] = float(stats.spearmanr(ip['Importancia SHAP'], ip['Caída del AUC-ROC'])[0])
RES['shap_grupo'] = (ip.groupby('Grupo')['Importancia SHAP'].sum()/ip['Importancia SHAP'].sum()*100).round(1).sort_values(ascending=False).to_dict()
guardar(ip.sort_values('Posición SHAP').round(4), 'tabla_importancia', 'Importancia SHAP e importancia por permutación')

# %%
# Lectura en el dominio: ¿el modelo conocía estos valores? ¿Se repiten las relaciones en 2026?
vm = ent['volumen_30d_previo'].max()
filas = []
for etiqueta, a, b in (('0 años', 0, 0), ('Más de 0 y menos de 5', .001, 4.999), ('5 a 20', 5, 20), ('Más de 20', 20.001, 200)):
    e, p = ent['tiempo_residencia_anios'].between(a, b), pru['tiempo_residencia_anios'].between(a, b)
    filas.append({'Tiempo de residencia (años)': etiqueta, 'Solicitudes entrenamiento': int(e.sum()), '% rechazo entrenamiento': y_ent[e].mean()*100, 'Solicitudes prueba': int(p.sum()), '% rechazo prueba': y_pru[p].mean()*100})
guardar(pd.DataFrame(filas).round(1), 'tabla_tiempo_residencia_rechazo', 'Rechazo según el tiempo de residencia declarado, en entrenamiento y en prueba')
RES['extrapolacion'] = {'max_volumen30_ent': float(vm), 'pct_prueba_sobre_max': float((pru['volumen_30d_previo'] > vm).mean()*100), 'dias_prueba': int(pru['fecha_ingreso'].dt.normalize().nunique())}
print(RES['extrapolacion'])

# %% [markdown]
# ## 8. ¿Se sostiene? Semillas y errores por subgrupo

# %%
sem = []
for s in range(10):
    p = pipeline_modelo(MEJOR, SELECCION, PM, s); ajustar(p, MEJOR, ent, y_ent); z = puntaje(p, pru); sem.append((f1_score(y_pru, z >= UM, average='macro'), roc_auc_score(y_pru, z)))
sem = np.array(sem); RES['semillas'] = {'f1': [float(sem[:, 0].mean()), float(sem[:, 0].min()), float(sem[:, 0].max())], 'auc': [float(sem[:, 1].mean()), float(sem[:, 1].min()), float(sem[:, 1].max())]}
top_b = pru['barrio'].value_counts().index[:3]
sub = {('Mes', m): pru['fecha_ingreso'].dt.strftime('%Y-%m').eq(m) for m in sorted(pru['fecha_ingreso'].dt.strftime('%Y-%m').unique())}
sub |= {('Tipo de documento', d): pru['tipo_documento'].eq(d) for d in pru['tipo_documento'].value_counts().index if (pru['tipo_documento'] == d).sum() >= 30}
sub |= {('Barrio', b.title()): pru['barrio'].eq(b) for b in top_b} | {('Barrio', 'Otros'): ~pru['barrio'].isin(top_b)}
sub |= {('Tiempo de residencia', t): pru['tiempo_residencia_anios'].between(a, b) for t, a, b in (('Menos de 5 años', 0, 4.999), ('5 a 20 años', 5, 20), ('Más de 20 años', 20.001, 100))}
err = []
for (g, n), m in sub.items():
    y, p, s = y_pru[m], pred[m.to_numpy()], s_pru[m.to_numpy()]
    err.append({'Dimensión': g, 'Subgrupo': n, 'Solicitudes': int(m.sum()), '% rechazo real': y.mean()*100, '% alertas': p.mean()*100, 'Rechazos no detectados (%)': (1 - p[y == 1].mean())*100 if y.sum() else np.nan, 'Alertas falsas (%)': p[y == 0].mean()*100, 'F1-macro': f1_score(y, p, average='macro', zero_division=0), 'AUC-ROC': roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan})
guardar(pd.DataFrame(err).round(3), 'tabla_errores_subgrupo', 'Errores del modelo final por subgrupo de la prueba'); print(RES['semillas'])

# %% [markdown]
# ## 9. Datos del tablero y validación de totales contra la fuente
# El control cuenta la copia original con la librería estándar de Python, sin usar las reglas del proyecto.

# %%
print(subprocess.run([sys.executable, 'scripts/datos_tablero.py'], capture_output=True, text=True, check=True).stdout)

# %% [markdown]
# ## 10. Entorno de cómputo

# %%
RES['entorno'] = {'python': platform.python_version(), 'nucleos': os.cpu_count(), 'maquina': 'CPU (sin GPU)', **{p: version(p) for p in ('pandas', 'numpy', 'scipy', 'scikit-learn', 'xgboost', 'lightgbm', 'shap', 'optuna', 'imbalanced-learn')}}
RES['friedman'] = {k: {a: (b.to_dict() if hasattr(b, 'to_dict') else b) for a, b in v.items()} for k, v in FR.items()}
(BASE/'results/resultados_aca3.json').write_text(json.dumps(RES, ensure_ascii=False, indent=1, default=float), encoding='utf-8'); print(RES['entorno'])
