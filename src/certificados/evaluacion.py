"""Evaluación estadística del ACA 3: comparación de modelos, umbral posterior e intervalos de confianza."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

from .modelado import _separar, ajustar, pipeline_modelo, puntaje

REJILLA_UMBRAL = np.round(np.arange(.05, .951, .01), 2)


# --- Comparación de modelos sobre las particiones -------------------------------------------------
def friedman_nemenyi(ancho: pd.DataFrame, alfa=.05) -> dict:
    """``ancho``: filas = particiones, columnas = modelos. Mayor valor = mejor."""
    n, k = ancho.shape
    est, p = stats.friedmanchisquare(*[ancho[c] for c in ancho])
    rangos = ancho.rank(axis=1, ascending=False).mean().sort_values()
    q = stats.studentized_range.ppf(1 - alfa, k, np.inf) / np.sqrt(2)
    return {"chi2": float(est), "gl": k - 1, "p": float(p), "W": float(est / (n * (k - 1))), "rangos": rangos, "DC": float(q * np.sqrt(k * (k + 1) / (6 * n)))}


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    orden, m = np.argsort(p), len(p)
    aj = np.empty(m)
    aj[orden] = np.minimum(1, np.maximum.accumulate(p[orden] * (m - np.arange(m))))
    return aj


def ic_t(d, conf=.95) -> tuple[float, float]:
    d = np.asarray(d, float)
    e = stats.sem(d)
    return tuple(d.mean() + np.array([-1, 1]) * stats.t.ppf((1 + conf) / 2, len(d) - 1) * e)


def wilcoxon_holm(ancho: pd.DataFrame, referencia: str) -> pd.DataFrame:
    filas = []
    for m in ancho.columns.drop(referencia):
        d = ancho[m] - ancho[referencia]
        w = stats.wilcoxon(d)
        li, ls = ic_t(d)
        filas.append({"Modelo": m, "Diferencia media": d.mean(), "IC inferior": li, "IC superior": ls, "Cortes a favor": int((d > 0).sum()), "W": w.statistic, "p": w.pvalue})
    t = pd.DataFrame(filas)
    t["p (Holm)"] = holm(t["p"])
    return t.sort_values("Diferencia media", ascending=False).reset_index(drop=True)


def grupos_sin_diferencia(rangos: pd.Series, dc: float) -> list[tuple[int, int]]:
    """Barras del diagrama de diferencia crítica: tramos máximos de rangos separados por menos de ``dc``."""
    r, tramos = rangos.to_numpy(), []
    for i in range(len(r)):
        j = np.flatnonzero(r - r[i] <= dc).max()
        if j > i and not any(a <= i and j <= b for a, b in tramos):
            tramos.append((i, int(j)))
    return tramos


# --- Umbral elegido después de la búsqueda ---------------------------------------------------------
def mejor_umbral(y, score) -> float:
    f1 = [f1_score(y, score >= u, average="macro", zero_division=0) for u in REJILLA_UMBRAL]
    return float(REJILLA_UMBRAL[int(np.argmax(f1))])


def puntajes_cv(nombre, variables, params, X, y, fechas, cv, semilla=42, construir=None, balancear=True) -> pd.DataFrame:
    """Puntaje de cada fila de validación, con el modelo ajustado solo con fechas anteriores."""
    p, _ = _separar(params)
    partes = []
    for k, (tr, va) in enumerate(cv.split(X, y, fechas=fechas), start=1):
        pipe = (construir or pipeline_modelo)(nombre, variables, p, semilla)
        ajustar(pipe, nombre, X.iloc[tr], y.iloc[tr], balancear)
        partes.append(pd.DataFrame({"fila": va, "corte": k, "y": y.iloc[va].to_numpy(), "score": puntaje(pipe, X.iloc[va])}))
    return pd.concat(partes, ignore_index=True)


def umbral_progresivo(oof: pd.DataFrame) -> pd.Series:
    """Umbral de cada corte elegido solo con los cortes anteriores (0,5 en el primero).

    Así la métrica de un corte no usa un umbral que ya vio sus propias respuestas."""
    u = {1: .5}
    for k in range(2, oof["corte"].max() + 1):
        prev = oof[oof["corte"] < k]
        u[k] = mejor_umbral(prev["y"], prev["score"])
    return pd.Series(u)


# --- Bootstrap sobre la prueba ----------------------------------------------------------------------
def bootstrap_dias(y, dias, preds: dict[str, np.ndarray], n=5000, semilla=42) -> dict[str, np.ndarray]:
    """F1-macro en ``n`` remuestreos de días completos (las solicitudes de un día no son independientes).

    Trabaja con la matriz de confusión de cada día, así que un remuestreo es una suma de conteos."""
    y, rng = np.asarray(y).astype(int), np.random.default_rng(semilla)
    cod, uni = pd.factorize(pd.Series(dias))
    idx = rng.integers(0, len(uni), (n, len(uni)))
    pesos = np.stack([np.bincount(f, minlength=len(uni)) for f in idx])
    out = {}
    for m, p in preds.items():
        p = np.asarray(p).astype(int)
        c = {(a, b): pesos @ np.bincount(cod, weights=(y == a) & (p == b), minlength=len(uni)) for a, b in itertools.product((0, 1), (0, 1))}
        f1 = lambda t, e1, e2: np.divide(2 * t, 2 * t + e1 + e2, out=np.zeros(n), where=(2 * t + e1 + e2) > 0)
        out[m] = (f1(c[1, 1], c[0, 1], c[1, 0]) + f1(c[0, 0], c[1, 0], c[0, 1])) / 2
    return out
