"""Pruebas de la evaluación estadística del ACA 3."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from certificados.evaluacion import bootstrap_dias, friedman_nemenyi, holm, umbral_progresivo


def test_holm_valores_conocidos():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_diferencia_critica_coincide_con_demsar():
    # Demšar (2006): q(0,05) = 2,569 para 4 modelos; DC = q * raíz(k(k+1)/6N)
    r = friedman_nemenyi(pd.DataFrame(np.random.default_rng(0).random((14, 4)), columns=list("abcd")))
    assert abs(r["DC"] - 2.569 * np.sqrt(4 * 5 / (6 * 14))) < 2e-3


def test_umbral_progresivo_no_mira_el_corte_actual():
    rng = np.random.default_rng(1)
    o = pd.DataFrame({"corte": np.repeat([1, 2, 3], 100), "y": rng.integers(0, 2, 300), "score": rng.random(300)})
    antes = umbral_progresivo(o)
    o.loc[o["corte"] == 3, "y"] = 1 - o.loc[o["corte"] == 3, "y"]
    assert antes.equals(umbral_progresivo(o))


def test_bootstrap_por_dias_centrado_en_la_metrica():
    rng = np.random.default_rng(2)
    y, p, dia = rng.integers(0, 2, 4000), rng.integers(0, 2, 4000), np.repeat(np.arange(200), 20)
    b = bootstrap_dias(y, dia, {"m": p}, n=800)["m"]
    assert abs(b.mean() - f1_score(y, p, average="macro")) < .005
