"""Genera el proyecto de Power BI (PBIP) del tablero: modelo semántico en TMDL e informe en PBIR.

El tablero queda versionado como texto: cada medida y cada visual se puede revisar en GitHub.
Uso: python powerbi/generar_pbip.py --carpeta-datos "C:\\ruta\\powerbi\\datos"
"""
import argparse
import json
import shutil
from pathlib import Path

AQUI = Path(__file__).resolve().parent
N = "Tablero_Certificados"
SCH = "https://developer.microsoft.com/json-schemas/fabric/item/report/"
AZUL, NARANJA, AGUA, TINTA, TINTA2, FONDO, GRIS = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#f7f6f3", "#a3a29a"

# ---------------------------------------------------------------- modelo semántico
T = {  # tabla: (archivo, [(columna, tipo TMDL, tipo M)])
    "Solicitudes": ("solicitudes.csv", [("Ciudad", "string", "type text"), ("Fecha", "dateTime", "type date"), ("Zona", "string", "type text"), ("Estado", "string", "type text"),
                                        ("Rechazo", "int64", "Int64.Type"), ("Tipo de documento", "string", "type text"), ("Finalidad", "string", "type text")]),
    "Calendario": ("calendario.csv", [("Fecha", "dateTime", "type date"), ("Año", "int64", "Int64.Type"), ("Mes", "string", "type text"), ("Orden de mes", "int64", "Int64.Type"),
                                      ("Semestre", "string", "type text"), ("Día de la semana", "string", "type text"), ("Orden de día", "int64", "Int64.Type")]),
    "Calidad por lote": ("calidad_lotes.csv", [("Ciudad", "string", "type text"), ("Fecha", "dateTime", "type date"), ("Registros entrada", "int64", "Int64.Type"), ("Registros salida", "int64", "Int64.Type"),
                                               ("Duplicados retirados", "int64", "Int64.Type"), ("Conformidad antes", "double", "type number"), ("Conformidad después", "double", "type number"),
                                               ("Unicidad antes", "double", "type number"), ("Unicidad después", "double", "type number")]),
    "Fallas": ("fallas.csv", [("Ciudad", "string", "type text"), ("Falla", "string", "type text"), ("Característica", "string", "type text"), ("Casos", "int64", "Int64.Type"), ("Base", "int64", "Int64.Type"), ("Porcentaje", "double", "type number")]),
    "Control de la fuente": ("control_fuente.csv", [("Ciudad", "string", "type text"), ("Indicador", "string", "type text"), ("Fuente original", "int64", "Int64.Type")]),
}
ORDEN = {("Calendario", "Mes"): "Orden de mes", ("Calendario", "Día de la semana"): "Orden de día"}
CL, S = "'Calidad por lote'", "Solicitudes"
MEDIDAS = [
    ("Solicitudes válidas", f"COUNTROWS({S})", "#,0"),
    ("Registros descargados", f"SUM({CL}[Registros entrada])", "#,0"),
    ("Duplicados retirados", f"SUM({CL}[Duplicados retirados])", "#,0"),
    ("Sin decisión final", f"SUM({CL}[Registros entrada]) - SUM({CL}[Duplicados retirados]) - SUM({CL}[Registros salida])", "#,0"),
    ("Rechazos", f"SUM({S}[Rechazo]) + 0", "#,0"),
    ("Preaprobadas", f'CALCULATE(COUNTROWS({S}), {S}[Estado] = "Preaprobado") + 0', "#,0"),
    ("Tasa de rechazo", f"DIVIDE(SUM({S}[Rechazo]), COUNT({S}[Rechazo]))", "0.0%"),
    ("Tasa de rechazo (100 o más)", f"IF(COUNT({S}[Rechazo]) >= 100, [Tasa de rechazo])", "0.0%"),
    ("Conformidad antes (%)", f"DIVIDE(SUMX({CL}, {CL}[Conformidad antes] * {CL}[Registros entrada]), SUM({CL}[Registros entrada]))", "0.0"),
    ("Conformidad después (%)", f"DIVIDE(SUMX({CL}, {CL}[Conformidad después] * {CL}[Registros salida]), SUM({CL}[Registros salida]))", "0.0"),
    ("Casos de falla", "SUM(Fallas[Casos])", "#,0"),
    ("Datos personales detectados", 'CALCULATE(SUM(Fallas[Casos]), Fallas[Característica] = "Confidencialidad") + 0', "#,0"),
    ("% de las solicitudes", f"DIVIDE([Solicitudes válidas], CALCULATE([Solicitudes válidas], ALLSELECTED(Calendario[Día de la semana], Calendario[Orden de día])))", "0.0%"),
    ("Total en la fuente", "SUM('Control de la fuente'[Fuente original])", "#,0"),
    ("Total en el tablero", """SUMX(
    'Control de la fuente',
    VAR c = 'Control de la fuente'[Ciudad]
    RETURN CALCULATE(
        SWITCH(SELECTEDVALUE('Control de la fuente'[Indicador]),
            "Registros descargados", [Registros descargados],
            "Duplicados retirados", [Duplicados retirados],
            "Sin decisión final (excluidos)", [Sin decisión final],
            "Solicitudes válidas", [Solicitudes válidas],
            "Rechazos", [Rechazos],
            "Preaprobadas", [Preaprobadas]),
        Ciudades[Ciudad] = c)
)""", "#,0"),
    ("Diferencia", "[Total en el tablero] - [Total en la fuente]", "#,0"),
]


def q(n):
    return n if n.replace("_", "").isalnum() and n.isascii() else f"'{n}'"


def escribir(ruta: Path, texto):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(texto, ensure_ascii=False, indent=2) if isinstance(texto, dict) else texto, encoding="utf-8", newline="\r\n")


def modelo(raiz: Path, carpeta: str):
    d = raiz / f"{N}.SemanticModel"
    escribir(d / "definition.pbism", {"version": "4.2", "settings": {}})
    escribir(d / "definition/database.tmdl", "database\n\tcompatibilityLevel: 1567\n")
    tablas = [*T, "Ciudades", "Medidas"]
    escribir(d / "definition/model.tmdl", "model Model\n\tculture: es-CO\n\tdefaultPowerBIDataSourceVersion: powerBI_V3\n\tsourceQueryCulture: es-CO\n\tdataAccessOptions\n\t\tlegacyRedirects\n\t\treturnErrorValuesAsNull\n\n"
             "annotation __PBI_TimeIntelligenceEnabled = 0\n\n" + "".join(f"ref table {q(t)}\n" for t in tablas))
    escribir(d / "definition/expressions.tmdl", f'expression CarpetaDatos = "{carpeta}" meta [IsParameterQuery=true, Type="Text", IsParameterQueryRequired=true]\n\n\tannotation PBI_ResultType = Text\n')
    for t, (archivo, cols) in T.items():
        x = f"table {q(t)}\n\n"
        for c, tipo, _ in cols:
            oculta = c.startswith("Orden de") or t in ("Solicitudes", "Calidad por lote", "Fallas", "Control de la fuente") and c in ("Ciudad", "Fecha")
            x += f"\tcolumn {q(c)}\n\t\tdataType: {tipo}\n"
            x += "\t\tisHidden\n" if oculta else ""
            x += "\t\tformatString: yyyy-mm-dd\n" if tipo == "dateTime" else ""
            x += f"\t\tsummarizeBy: none\n\t\tsourceColumn: {c}\n"
            x += f"\t\tsortByColumn: {q(ORDEN[(t, c)])}\n" if (t, c) in ORDEN else ""
            x += "\n\t\tannotation SummarizationSetBy = User\n\n"
        nombres = ", ".join(f'"{c}"' for c, *_ in cols)
        tipos = ", ".join(f'{{"{c}", {m}}}' for c, _, m in cols)
        x += (f"\tpartition {q(t)} = m\n\t\tmode: import\n\t\tsource =\n\t\t\t\tlet\n"
              f'\t\t\t\t    Origen = Csv.Document(File.Contents(CarpetaDatos & "\\{archivo}"), [Delimiter=",", Encoding=65001, QuoteStyle=QuoteStyle.Csv]),\n'
              "\t\t\t\t    Encabezados = Table.PromoteHeaders(Origen, [PromoteAllScalars=true]),\n"
              f"\t\t\t\t    Columnas = Table.SelectColumns(Encabezados, {{{nombres}}}),\n"
              + ('\t\t\t\t    Vacios = Table.ReplaceValue(Columnas, "", null, Replacer.ReplaceValue, {"Rechazo"}),\n' if t == "Solicitudes" else "\t\t\t\t    Vacios = Columnas,\n")
              + f'\t\t\t\t    Tipos = Table.TransformColumnTypes(Vacios, {{{tipos}}}, "en-US")\n\t\t\t\tin\n\t\t\t\t    Tipos\n')
        escribir(d / f"definition/tables/{t}.tmdl", x)
    escribir(d / "definition/tables/Ciudades.tmdl", "table Ciudades\n\n\tcolumn Ciudad\n\t\tdataType: string\n\t\tsummarizeBy: none\n\t\tsourceColumn: Ciudad\n\n\tpartition Ciudades = m\n\t\tmode: import\n\t\tsource =\n"
             '\t\t\t\t#table(type table [Ciudad = text], {{"Cartagena"}, {"Villavicencio"}})\n')
    x = "table Medidas\n\n"
    for n, dax, fmt in MEDIDAS:
        lineas = dax.split("\n")
        x += f"\tmeasure {q(n)} = " + (lineas[0] if len(lineas) == 1 else "\n" + "\n".join("\t\t\t" + l for l in lineas)) + f"\n\t\tformatString: {fmt}\n\n"
    x += "\tcolumn Vacia\n\t\tdataType: string\n\t\tisHidden\n\t\tsummarizeBy: none\n\t\tsourceColumn: Vacia\n\n\tpartition Medidas = m\n\t\tmode: import\n\t\tsource =\n\t\t\t\t#table(type table [Vacia = text], {})\n"
    escribir(d / "definition/tables/Medidas.tmdl", x)
    rel = [("Solicitudes", "Fecha", "Calendario", "Fecha"), ("Calidad por lote", "Fecha", "Calendario", "Fecha")] + [(t, "Ciudad", "Ciudades", "Ciudad") for t in ("Solicitudes", "Calidad por lote", "Fallas", "Control de la fuente")]
    escribir(d / "definition/relationships.tmdl", "\n".join(f"relationship rel{i}\n\tfromColumn: {q(a)}.{q(b)}\n\ttoColumn: {q(c)}.{q(e)}\n" for i, (a, b, c, e) in enumerate(rel, 1)))


# ---------------------------------------------------------------- informe
def lit(v):
    return {"expr": {"Literal": {"Value": v}}}


def txt(s):
    return lit("'" + s.replace("'", "''") + "'")


def color(h):
    return {"solid": {"color": txt(h)}}


def col(t, c):
    return {"field": {"Column": {"Expression": {"SourceRef": {"Entity": t}}, "Property": c}}, "queryRef": f"{t}.{c}", "nativeQueryRef": c}


def med(m, nombre=None):
    r = {"field": {"Measure": {"Expression": {"SourceRef": {"Entity": "Medidas"}}, "Property": m}}, "queryRef": f"Medidas.{m}", "nativeQueryRef": m}
    return r | ({"displayName": nombre} if nombre else {})


def filtro(nombre, t, c, valores, es_num=False):
    campo = {"Column": {"Expression": {"SourceRef": {"Entity": t}}, "Property": c}}
    vals = [[{"Literal": {"Value": f"{v}L" if es_num else f"'{v}'"}}] for v in valores]
    return {"name": nombre, "field": campo, "type": "Categorical", "howCreated": "User",
            "filter": {"Version": 2, "From": [{"Name": "x", "Entity": t, "Type": 0}],
                       "Where": [{"Condition": {"In": {"Expressions": [{"Column": {"Expression": {"SourceRef": {"Source": "x"}}, "Property": c}}], "Values": vals}}}]}}


def visual(n, tipo, x, y, w, h, roles=None, titulo=None, objetos=None, orden=None, filtros=None, fondo=True):
    v = {"visualType": tipo, "drillFilterOtherVisuals": True}
    if roles:
        v["query"] = {"queryState": {r: {"projections": p} for r, p in roles.items()}}
        if orden:
            v["query"]["sortDefinition"] = {"sort": [{"field": orden[0]["field"], "direction": orden[1]}], "isDefaultSort": False}
    if objetos:
        v["objects"] = objetos
    vc = {"title": [{"properties": {"show": lit("true"), "text": txt(titulo), "fontSize": lit("12D"), "bold": lit("true"), "fontColor": color(TINTA)} if titulo else {"show": lit("false")}}],
          "background": [{"properties": {"show": lit("true" if fondo else "false"), "color": color("#ffffff"), "transparency": lit("0D")}}]}
    v["visualContainerObjects"] = vc
    r = {"$schema": SCH + "definition/visualContainer/1.0.0/schema.json", "name": n, "position": {"x": x, "y": y, "z": 1000, "width": w, "height": h, "tabOrder": int(y * 10 + x)}, "visual": v}
    return r | ({"filterConfig": {"filters": filtros}} if filtros else {})


def texto(n, x, y, w, h, parrafos):
    runs = [{"textRuns": [{"value": t, "textStyle": {"fontSize": f"{s}pt", "color": c, **({"fontWeight": "bold"} if b else {})}}]} for t, s, c, b in parrafos]
    return visual(n, "textbox", x, y, w, h, objetos={"general": [{"properties": {"paragraphs": runs}}]}, fondo=False)


def tarjeta(n, x, medida, titulo, w=296, c=TINTA):
    return visual(n, "card", x, 96, w, 104, {"Values": [med(medida)]}, titulo,
                  {"labels": [{"properties": {"fontSize": lit("26D"), "color": color(c), "labelDisplayUnits": lit("1D")}}], "categoryLabels": [{"properties": {"show": lit("false")}}]})


def segmentador(n, x, t, c, titulo, w=200):
    return visual(n, "slicer", x, 12, w, 72, {"Values": [col(t, c)]}, None,
                  {"data": [{"properties": {"mode": txt("Dropdown")}}], "header": [{"properties": {"show": lit("true"), "text": txt(titulo)}}]})


def colores(*pares):
    return [{"properties": {"fill": color(h)}, **({"selector": {"metadata": m}} if m else {})} for m, h in pares]


SIN_EJE = {"valueAxis": [{"properties": {"show": lit("false"), "showAxisTitle": lit("false")}}], "labels": [{"properties": {"show": lit("true"), "labelDisplayUnits": lit("1D")}}], "categoryAxis": [{"properties": {"showAxisTitle": lit("false"), "maxMarginFactor": lit("50L")}}]}
EJES = {"valueAxis": [{"properties": {"showAxisTitle": lit("false")}}], "categoryAxis": [{"properties": {"showAxisTitle": lit("false")}}]}


def encabezado(p, titulo, sub):
    return texto(f"{p}_titulo", 16, 8, 800, 80, [(titulo, 20, TINTA, True), (sub, 11, TINTA2, False)])


def paginas():
    mes, ciudad = col("Calendario", "Mes"), col("Ciudades", "Ciudad")
    p1 = [encabezado("cal", "Calidad de los registros", "Certificado de residencia: efecto de las reglas automáticas en cada lote mensual"),
          segmentador("cal_ciudad", 840, "Ciudades", "Ciudad", "Ciudad"), segmentador("cal_sem", 1056, "Calendario", "Semestre", "Semestre", 208),
          tarjeta("cal_k1", 16, "Registros descargados", "Registros descargados"), tarjeta("cal_k2", 328, "Duplicados retirados", "Duplicados retirados"),
          tarjeta("cal_k3", 640, "Conformidad después (%)", "Conformidad tras las reglas (%)"), tarjeta("cal_k4", 952, "Datos personales detectados", "Datos personales detectados", 312, NARANJA),
          visual("cal_lin", "lineChart", 16, 212, 740, 492, {"Category": [mes], "Y": [med("Conformidad antes (%)", "Antes de las reglas"), med("Conformidad después (%)", "Después de las reglas")]},
                 "Conformidad de la comuna o el barrio por mes (%)", {**EJES, "dataPoint": colores(("Medidas.Conformidad antes (%)", NARANJA), ("Medidas.Conformidad después (%)", AZUL))}, (mes, "Ascending")),
          visual("cal_fal", "clusteredBarChart", 772, 212, 492, 492, {"Category": [col("Fallas", "Falla")], "Y": [med("Casos de falla")]}, "Fallas encontradas en la fuente (casos, todo el periodo)",
                 {**SIN_EJE, "dataPoint": colores((None, AZUL))}, (med("Casos de falla"), "Descending"))]
    p2 = [encabezado("dem", "Demanda del trámite", "Solicitudes válidas por mes, día y zona"),
          segmentador("dem_ciudad", 840, "Ciudades", "Ciudad", "Ciudad"), segmentador("dem_sem", 1056, "Calendario", "Semestre", "Semestre", 208),
          visual("dem_mes", "clusteredColumnChart", 16, 96, 1248, 296, {"Category": [mes], "Y": [med("Solicitudes válidas")], "Series": [ciudad]}, "Solicitudes por mes",
                 {**EJES, "legend": [{"properties": {"show": lit("true"), "position": txt("Top")}}]}, (mes, "Ascending")),
          visual("dem_dia", "clusteredColumnChart", 16, 404, 404, 300, {"Category": [col("Calendario", "Día de la semana")], "Y": [med("% de las solicitudes")]}, "Distribución por día de la semana",
                 {**SIN_EJE, "dataPoint": colores((None, AZUL))}, (col("Calendario", "Día de la semana"), "Ascending")),
          visual("dem_zona", "clusteredBarChart", 432, 404, 420, 300, {"Category": [col("Solicitudes", "Zona")], "Y": [med("Solicitudes válidas")]}, "Solicitudes por barrio o comuna",
                 {**SIN_EJE, "dataPoint": colores((None, AZUL))}, (med("Solicitudes válidas"), "Descending")),
          visual("dem_fin", "clusteredBarChart", 864, 404, 400, 300, {"Category": [col("Solicitudes", "Finalidad")], "Y": [med("Solicitudes válidas")]}, "Finalidad (solo Villavicencio la publica)",
                 {**SIN_EJE, "dataPoint": colores((None, AGUA))}, (med("Solicitudes válidas"), "Descending"), [filtro("f_fin", "Ciudades", "Ciudad", ["Villavicencio"])])]
    p3 = [encabezado("rec", "Rechazo en Cartagena", "Solo describe lo ocurrido. No muestra predicciones: ningún modelo superó el criterio de éxito del protocolo"),
          segmentador("rec_sem", 1056, "Calendario", "Semestre", "Semestre", 208),
          tarjeta("rec_k1", 16, "Tasa de rechazo", "Tasa de rechazo", 400, NARANJA), tarjeta("rec_k2", 432, "Rechazos", "Solicitudes rechazadas", 400), tarjeta("rec_k3", 848, "Solicitudes válidas", "Solicitudes con decisión final", 416),
          visual("rec_lin", "lineChart", 16, 212, 1248, 236, {"Category": [mes], "Y": [med("Tasa de rechazo")]}, "Tasa mensual de rechazo: el salto de 2026 debe confirmarse con la entidad antes de interpretarlo",
                 {**EJES, "dataPoint": colores(("Medidas.Tasa de rechazo", NARANJA))}, (mes, "Ascending")),
          visual("rec_doc", "clusteredBarChart", 16, 460, 500, 244, {"Category": [col("Solicitudes", "Tipo de documento")], "Y": [med("Tasa de rechazo (100 o más)", "Tasa de rechazo")]}, "Tasa por tipo de documento (100 casos o más)",
                 {**SIN_EJE, "dataPoint": colores((None, NARANJA))}, (med("Tasa de rechazo (100 o más)"), "Descending")),
          visual("rec_bar", "clusteredBarChart", 528, 460, 736, 244, {"Category": [col("Solicitudes", "Zona")], "Y": [med("Tasa de rechazo (100 o más)", "Tasa de rechazo")]}, "Tasa por barrio (100 casos o más)",
                 {**SIN_EJE, "dataPoint": colores((None, NARANJA))}, (med("Tasa de rechazo (100 o más)"), "Descending"))]
    p4 = [encabezado("val", "Validación contra la fuente", "Conteo independiente de la copia original frente a las medidas de este tablero"),
          visual("val_tab", "tableEx", 16, 96, 820, 420, {"Values": [ciudad, col("Control de la fuente", "Indicador"), med("Total en la fuente"), med("Total en el tablero"), med("Diferencia")]}, "Totales de control",
                 {"total": [{"properties": {"totals": lit("false")}}], "grid": [{"properties": {"textSize": lit("12D"), "rowPadding": lit("5D")}}]}),
          texto("val_nota", 852, 96, 412, 420, [("Cómo leer esta página", 14, TINTA, True), ("La diferencia debe ser cero en todas las filas. Si no lo es, el lote no se debe publicar hasta encontrar la causa.", 12, TINTA2, False),
                                                 ("La fuente se cuenta sin usar las reglas del proyecto, para que un error en ellas no se oculte.", 12, TINTA2, False),
                                                 ("Datos: datos.gov.co, conjuntos 2muq-8ebv y 38t2-j7vd, descargados el 31 de octubre de 2026. Licencia CC BY-SA 4.0.", 11, TINTA2, False)])]
    solo_ctg = [filtro("f_ctg", "Ciudades", "Ciudad", ["Cartagena"])]
    return [("calidad", "Calidad", p1, None), ("demanda", "Demanda", p2, None), ("rechazo", "Rechazo", p3, solo_ctg), ("validacion", "Validación", p4, None)]


def informe(raiz: Path):
    d = raiz / f"{N}.Report"
    escribir(d / "definition.pbir", {"$schema": SCH + "definitionProperties/1.0.0/schema.json", "version": "4.0", "datasetReference": {"byPath": {"path": f"../{N}.SemanticModel"}}})
    escribir(d / "definition/version.json", {"$schema": SCH + "definition/versionMetadata/1.0.0/schema.json", "version": "2.0.0"})
    tema = {"name": "Certificados", "dataColors": [AZUL, NARANJA, AGUA, GRIS, "#1c4f8f", "#b8860b"], "background": "#FFFFFF", "foreground": TINTA, "tableAccent": AZUL}
    escribir(d / "StaticResources/RegisteredResources/Certificados.json", tema)
    base = d / "StaticResources/SharedResources/BaseThemes/CY24SU10.json"  # tema base de Microsoft que Power BI espera junto al informe
    base.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(AQUI / "tema_base/CY24SU10.json", base)
    escribir(d / "definition/report.json", {"$schema": SCH + "definition/report/1.3.0/schema.json", "layoutOptimization": "None",
             "themeCollection": {"baseTheme": {"name": "CY24SU10", "reportVersionAtImport": "5.61", "type": "SharedResources"}, "customTheme": {"name": "Certificados.json", "reportVersionAtImport": "5.64", "type": "RegisteredResources"}},
             "resourcePackages": [{"name": "SharedResources", "type": "SharedResources", "items": [{"name": "CY24SU10", "path": "BaseThemes/CY24SU10.json", "type": "BaseTheme"}]},
                                  {"name": "RegisteredResources", "type": "RegisteredResources", "items": [{"name": "Certificados.json", "path": "Certificados.json", "type": "CustomTheme"}]}],
             "settings": {"useStylableVisualContainerHeader": True, "exportDataMode": "AllowSummarized", "defaultDrillFilterOtherVisuals": True, "allowChangeFilterTypes": True, "useEnhancedTooltips": True}})
    pag = paginas()
    escribir(d / "definition/pages/pages.json", {"$schema": SCH + "definition/pagesMetadata/1.0.0/schema.json", "pageOrder": [p[0] for p in pag], "activePageName": pag[0][0]})
    for n, titulo, visuales, filtros in pag:
        pj = {"$schema": SCH + "definition/page/1.4.0/schema.json", "name": n, "displayName": titulo, "displayOption": "FitToPage", "height": 720, "width": 1280,
              "objects": {"background": [{"properties": {"color": color(FONDO), "transparency": lit("0D")}}]}}
        escribir(d / f"definition/pages/{n}/page.json", pj | ({"filterConfig": {"filters": filtros}} if filtros else {}))
        for v in visuales:
            escribir(d / f"definition/pages/{n}/visuals/{v['name']}/visual.json", v)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--carpeta-datos", required=True)
    a.add_argument("--salida", default=str(AQUI))
    o = a.parse_args()
    raiz = Path(o.salida)
    for s in ("Report", "SemanticModel"):
        shutil.rmtree(raiz / f"{N}.{s}", ignore_errors=True)
    modelo(raiz, o.carpeta_datos.rstrip("\\"))
    informe(raiz)
    escribir(raiz / f"{N}.pbip", {"version": "1.0", "artifacts": [{"report": {"path": f"{N}.Report"}}], "settings": {"enableAutoRecovery": True}})
    print("Proyecto PBIP escrito en", raiz)
