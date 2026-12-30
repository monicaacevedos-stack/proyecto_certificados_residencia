"""Búsqueda de hiperparámetros del ACA 3: Optuna optimiza el F1-macro con la predicción por defecto (0,5)
y el umbral de decisión NO entra en la búsqueda. El umbral se elige después, en el cuaderno del ACA 3.

Uso: python scripts/busqueda_sin_umbral.py   (unos 50 minutos con 2 núcleos; escribe results/tables/optuna_trials_aca3.csv)
"""
import json, sys, time, warnings
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))
import optuna
import pandas as pd
from certificados.caracteristicas import TimeSeriesSplitPorDia, construir_base
from certificados.modelado import AJUSTABLES, _sugerir_modelo, evaluar_cv

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
SEMILLA, N_PRUEBAS, SALIDA = 42, 30, BASE / "results/tables/optuna_trials_aca3.csv"


def main():
    base = construir_base(pd.read_csv(BASE / "data/processed/cartagena_limpio.csv", parse_dates=["fecha_ingreso"]))
    corte = base["fecha_ingreso"].iloc[int(len(base) * .8)].normalize()
    tr = base[base["fecha_ingreso"] < corte].reset_index(drop=True)
    sel = pd.read_csv(BASE / "results/tables/tabla_seleccion_variables.csv", encoding="utf-8-sig")
    variables = sel.loc[sel["Decisión"].eq("Se conserva"), "Variable"].tolist()
    filas = []
    for nombre in AJUSTABLES:
        def objetivo(trial):
            t0 = time.perf_counter()
            p = _sugerir_modelo(trial, nombre)
            m = evaluar_cv(nombre, variables, p, tr, tr["rechazo"], tr["fecha_ingreso"], TimeSeriesSplitPorDia(10), SEMILLA)["F1-macro"]
            filas.append({"Modelo": nombre, "Prueba": trial.number + 1, "F1-macro medio (validación, umbral 0,5)": m.mean(),
                          "F1-macro sd": m.std(), "Parámetros": json.dumps(p), "Segundos": round(time.perf_counter() - t0, 2)})
            return m.mean()
        estudio = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEMILLA))
        estudio.optimize(objetivo, n_trials=N_PRUEBAS)
        pd.DataFrame(filas).to_csv(SALIDA, index=False, encoding="utf-8-sig")
        print(nombre, round(estudio.best_value, 4), estudio.best_params, flush=True)


if __name__ == "__main__":
    main()
