"""Vista de diseño de dos páginas del tablero, calculada con los mismos datos y fórmulas del modelo de Power BI.

No es una captura de Power BI: sirve para revisar el diseño y comparar cifras sin abrir la herramienta.
Uso: python scripts/vista_tablero.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

BASE = Path(__file__).resolve().parents[1]
D, FIG = BASE / "powerbi/datos", BASE / "results/figures"
AZUL, NARANJA, TINTA, TINTA2, REJ, FONDO = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#f7f6f3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "savefig.dpi": 200, "savefig.facecolor": FONDO, "axes.edgecolor": REJ, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.color": TINTA2, "ytick.color": TINTA2, "xtick.bottom": False, "ytick.left": False, "axes.titlelocation": "left", "axes.titlesize": 10, "axes.titleweight": "bold"})
es = lambda x, d=0: f"{x:,.{d}f}".replace(",", "·").replace(".", ",").replace("·", ".")
s, l, f, cal = (pd.read_csv(D / f"{n}.csv") for n in ("solicitudes", "calidad_lotes", "fallas", "calendario"))
s, l = s.merge(cal[["Fecha", "Mes", "Orden de mes"]], on="Fecha"), l.merge(cal[["Fecha", "Mes", "Orden de mes"]], on="Fecha")


def lienzo(titulo, sub):
    fig = plt.figure(figsize=(12.8, 7.2), facecolor=FONDO)
    fig.text(.015, .955, titulo, fontsize=17, fontweight="bold", va="center", color=TINTA); fig.text(.015, .912, sub, fontsize=9.5, va="center", color=TINTA2)
    return fig


def panel(fig, x, y, w, h):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.004", fc="white", ec=REJ, lw=1, transform=fig.transFigure, zorder=0))


def tarjeta(fig, x, w, titulo, valor, color=TINTA):
    panel(fig, x, .735, w, .14); fig.text(x + .01, .85, titulo, fontsize=9.5, fontweight="bold", va="center"); fig.text(x + w / 2, .785, valor, fontsize=23, ha="center", va="center", color=color)


def eje(fig, x, y, w, h, titulo, izq=.045, abajo=.075):
    panel(fig, x, y, w, h); ax = fig.add_axes([x + izq, y + abajo, w - izq - .02, h - abajo - .05]); ax.set_title(titulo, x=-izq / (w - izq - .02) + .015); ax.patch.set_alpha(0); return ax


def barras(ax, serie, color, fmt):
    ax.barh(serie.index, serie, color=color, height=.7); ax.invert_yaxis(); ax.set_xticks([]); ax.spines["bottom"].set_visible(False); ax.set_xlim(0, serie.max() * 1.15)
    for i, v in enumerate(serie): ax.text(v + serie.max() * .012, i, fmt(v), va="center", fontsize=8.5, color=TINTA)


fig = lienzo("Calidad de los registros", "Certificado de residencia: efecto de las reglas automáticas en cada lote mensual. Ciudad: todas")
conf = lambda g, c, n: (g[c] * g[n]).sum() / g[n].sum()
tarjeta(fig, .0125, .231, "Registros descargados", es(l["Registros entrada"].sum())); tarjeta(fig, .256, .231, "Duplicados retirados", es(l["Duplicados retirados"].sum()))
tarjeta(fig, .5, .231, "Conformidad tras las reglas (%)", es(conf(l, "Conformidad después", "Registros salida"), 1)); tarjeta(fig, .744, .244, "Datos personales detectados", es(f.loc[f["Característica"].eq("Confidencialidad"), "Casos"].sum()), NARANJA)
ax = eje(fig, .0125, .022, .578, .69, "Conformidad de la comuna o el barrio por mes (%)")
g = l.groupby(["Orden de mes", "Mes"]); a, d = g.apply(lambda t: conf(t, "Conformidad antes", "Registros entrada")), g.apply(lambda t: conf(t, "Conformidad después", "Registros salida"))
m = a.index.get_level_values(1); ax.plot(m, a, color=NARANJA, lw=2); ax.plot(m, d, color=AZUL, lw=2); ax.grid(axis="y", color=REJ); ax.set_xticks(range(0, len(m), 3), m[::3])
ax.text(.02, .08, "Antes de las reglas", color=NARANJA, transform=ax.transAxes, fontweight="bold"); ax.text(.02, .14, "Después de las reglas", color=AZUL, transform=ax.transAxes, fontweight="bold")
ax = eje(fig, .603, .022, .385, .69, "Fallas encontradas en la fuente (casos)", .185, .02); t = f.groupby("Falla")["Casos"].sum().sort_values(ascending=False)
t.index = [x if len(x) < 34 else x[:31] + "..." for x in t.index]; barras(ax, t, AZUL, es); ax.tick_params(axis="y", labelsize=8)
fig.savefig(FIG / "fig17_tablero_calidad.png"); plt.close(fig)

c = s[s["Ciudad"].eq("Cartagena")]
fig = lienzo("Rechazo en Cartagena", "Solo describe lo ocurrido. No muestra predicciones: ningún modelo superó el criterio de éxito del protocolo")
tarjeta(fig, .0125, .3125, "Tasa de rechazo", es(c["Rechazo"].mean() * 100, 1) + " %", NARANJA); tarjeta(fig, .3375, .3125, "Solicitudes rechazadas", es(c["Rechazo"].sum())); tarjeta(fig, .6625, .325, "Solicitudes con decisión final", es(len(c)))
ax = eje(fig, .0125, .378, .975, .335, "Tasa mensual de rechazo (%): el salto de 2026 debe confirmarse con la entidad antes de interpretarlo", .035, .06)
t = c.groupby(["Orden de mes", "Mes"])["Rechazo"].mean() * 100; m = t.index.get_level_values(1); ax.plot(m, t, color=NARANJA, lw=2); ax.set_ylim(0); ax.grid(axis="y", color=REJ); ax.set_xticks(range(0, len(m), 2), m[::2])
cien = lambda col: (lambda t: (t.loc[t["size"] >= 100, "mean"] * 100).sort_values(ascending=False))(c.groupby(col)["Rechazo"].agg(["mean", "size"]))
fp = lambda v: es(v, 1) + " %"
barras(eje(fig, .0125, .022, .39, .335, "Tasa por tipo de documento (100 casos o más)", .13, .02), cien("Tipo de documento"), NARANJA, fp)
barras(eje(fig, .4125, .022, .575, .335, "Tasa por barrio (100 casos o más): los ocho más altos", .19, .02), cien("Zona").head(8), NARANJA, fp)
fig.savefig(FIG / "fig18_tablero_rechazo.png"); plt.close(fig)
