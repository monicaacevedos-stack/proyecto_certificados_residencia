"""Prepara los datos del tablero (objetivo 4) y valida sus totales contra la copia original de la fuente.

Escribe powerbi/datos/*.csv, results/tables/tabla_validacion_totales.csv y tabla_validacion_mensual.csv.
El conteo de control NO usa el paquete del proyecto ni pandas: lee la copia original línea por línea con la
librería estándar, para que un error en las reglas no se repita en su propia comprobación.

Uso: python scripts/datos_tablero.py
"""
import csv
from collections import Counter
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RAW, PROC, TAB, OUT = BASE / "data/raw", BASE / "data/processed", BASE / "results/tables", BASE / "powerbi/datos"
FINALES, RECHAZOS = {"Aprobado", "Aprobado Parcial", "Rechazado", "Solicitud Rechazada"}, {"Rechazado", "Solicitud Rechazada"}
MIN_FINALIDAD = 100  # finalidades con menos casos se agrupan: baja el riesgo de reidentificación


def conteo_control(ciudad: str) -> tuple[dict, dict]:
    """Totales y conteos por mes leídos directamente de la copia original."""
    archivo = next(RAW.glob(f"{ciudad.lower()}_*_enmascarado.csv"))
    vistos, tot, mes = set(), Counter(), {}
    with open(archivo, encoding="utf-8-sig", newline="") as f:
        for fila in csv.DictReader(f):
            fecha = fila["fecha_ingreso"] if ciudad == "Cartagena" else fila["fecha_y_hora_de_la_solicitud"]
            m = mes.setdefault(fecha[:7], Counter())
            for c in (tot, m):
                c["Registros descargados"] += 1
            clave = tuple(v for k, v in fila.items() if k != "id")
            if clave in vistos:
                for c in (tot, m):
                    c["Duplicados retirados"] += 1
                continue
            vistos.add(clave)
            estado = fila["estado"] if ciudad == "Cartagena" else fila["tramite"]
            if ciudad == "Cartagena" and estado not in FINALES:
                for c in (tot, m):
                    c["Sin decisión final (excluidos)"] += 1
                continue
            for c in (tot, m):
                c["Solicitudes válidas"] += 1
                if ciudad == "Cartagena":
                    c["Rechazos"] += estado in RECHAZOS
                else:
                    c["Preaprobadas"] += estado == "Preaprobado"
    return tot, mes


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(PROC / "cartagena_limpio.csv", parse_dates=["fecha_ingreso"])
    v = pd.read_csv(PROC / "villavicencio_limpio.csv", parse_dates=["fecha_solicitud"])
    frec = v["finalidad"].value_counts()
    finalidad = v["finalidad"].where(v["finalidad"].map(frec) >= MIN_FINALIDAD, "OTRAS").str.capitalize()
    nombres = {"Septima brigada(porte de armas)": "Porte de armas", "Escrituracion predio": "Escrituración de predio", "En el exterior": "Trámite en el exterior"}
    sol = pd.concat([
        pd.DataFrame({"Ciudad": "Cartagena", "Fecha": c["fecha_ingreso"], "Zona": c["barrio"], "Estado": c["estado"], "Rechazo": c["rechazo"],
                      "Tipo de documento": c["tipo_documento"], "Finalidad": "No publicada"}),
        pd.DataFrame({"Ciudad": "Villavicencio", "Fecha": v["fecha_solicitud"].dt.normalize(), "Zona": v["comuna"], "Estado": v["estado"], "Rechazo": pd.NA,
                      "Tipo de documento": "No publicado", "Finalidad": finalidad.replace(nombres)})], ignore_index=True)
    sol["Fecha"] = sol["Fecha"].dt.strftime("%Y-%m-%d")
    sol.to_csv(OUT / "solicitudes.csv", index=False, encoding="utf-8")

    f = pd.date_range("2024-01-01", "2026-12-31")
    dias, meses = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"], ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
    pd.DataFrame({"Fecha": f.strftime("%Y-%m-%d"), "Año": f.year, "Mes": [f"{meses[m - 1]} {y}" for y, m in zip(f.year, f.month)], "Orden de mes": f.year * 100 + f.month,
                  "Semestre": [f"{y}-S{1 if m < 7 else 2}" for y, m in zip(f.year, f.month)], "Día de la semana": [dias[d] for d in f.dayofweek], "Orden de día": f.dayofweek + 1}
                 ).to_csv(OUT / "calendario.csv", index=False, encoding="utf-8")

    lotes = pd.read_csv(TAB / "tabla_calidad_por_lote.csv", encoding="utf-8-sig")
    lotes.insert(1, "Fecha", lotes.pop("Lote (mes)") + "-01")
    lotes = lotes.rename(columns=lambda x: x.replace(" (%)", ""))
    lotes.to_csv(OUT / "calidad_lotes.csv", index=False, encoding="utf-8")
    fallas = pd.read_csv(BASE / "reports/tables/tabla_fallas_calidad.csv", encoding="utf-8-sig")
    fallas.columns = ["Ciudad", "Falla", "Característica", "Casos", "Base", "Porcentaje"]
    fallas.to_csv(OUT / "fallas.csv", index=False, encoding="utf-8")

    # --- Validación: control independiente frente a los datos que carga el tablero ---
    filas, mensual = [], []
    for ciudad in ("Cartagena", "Villavicencio"):
        tot, mes = conteo_control(ciudad)
        s, l = sol[sol["Ciudad"].eq(ciudad)], lotes[lotes["Ciudad"].eq(ciudad)]
        tablero = {"Registros descargados": int(l["Registros entrada"].sum()), "Duplicados retirados": int(l["Duplicados retirados"].sum()),
                   "Sin decisión final (excluidos)": int((l["Registros entrada"] - l["Duplicados retirados"] - l["Registros salida"]).sum()),
                   "Solicitudes válidas": len(s), "Rechazos": int(s["Rechazo"].fillna(0).sum()), "Preaprobadas": int(s["Estado"].eq("Preaprobado").sum())}
        omitir = {"Preaprobadas"} if ciudad == "Cartagena" else {"Rechazos", "Sin decisión final (excluidos)"}
        filas += [{"Ciudad": ciudad, "Indicador": k, "Fuente original": tot[k], "Tablero": x, "Diferencia": x - tot[k]} for k, x in tablero.items() if k not in omitir]
        porm = s.groupby(s["Fecha"].str[:7])
        for m, ct in sorted(mes.items()):
            g = porm.get_group(m)
            ent = int(l.loc[l["Fecha"].eq(m + "-01"), "Registros entrada"].iloc[0])
            mensual.append({"Ciudad": ciudad, "Mes": m, "Descargados fuente": ct["Registros descargados"], "Descargados tablero": ent, "Válidas fuente": ct["Solicitudes válidas"],
                            "Válidas tablero": len(g), "Rechazos fuente": ct["Rechazos"] if ciudad == "Cartagena" else pd.NA, "Rechazos tablero": int(g["Rechazo"].sum()) if ciudad == "Cartagena" else pd.NA})
    val, men = pd.DataFrame(filas), pd.DataFrame(mensual)
    val.to_csv(TAB / "tabla_validacion_totales.csv", index=False, encoding="utf-8-sig")
    men.to_csv(TAB / "tabla_validacion_mensual.csv", index=False, encoding="utf-8-sig")
    val[["Ciudad", "Indicador", "Fuente original"]].to_csv(OUT / "control_fuente.csv", index=False, encoding="utf-8")
    difs = sum((men[f"{a} fuente"].fillna(-1) != men[f"{a} tablero"].fillna(-1)).sum() for a in ("Descargados", "Válidas", "Rechazos"))
    print(val.to_string(index=False)); print(f"Lotes mensuales comparados: {len(men)}; celdas mensuales con diferencia: {difs}")
    assert (val["Diferencia"] == 0).all() and difs == 0, "Los totales del tablero no coinciden con la fuente"


if __name__ == "__main__":
    main()
