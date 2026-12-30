# Ficha del modelo final: rechazo del certificado de residencia

Sigue la estructura de Mitchell et al. (2019). Las cifras salen de `results/resultados_aca3.json` y `results/tables`.

> **No usar en producción.** El modelo no cumplió el criterio de éxito del protocolo. Se publica para que el resultado se pueda reproducir y discutir.

## Modelo
- XGBoost dentro de un Pipeline de scikit-learn (imputación, escalado y codificación del barrio ajustadas solo con entrenamiento). Versión v1.0, semilla 42.
- Hiperparámetros: `{"n_estimators": 150, "max_depth": 8, "learning_rate": 0.1396, "subsample": 0.9758, "colsample_bytree": 0.9474, "min_child_weight": 12, "reg_lambda": 4.8696}`. Umbral de decisión: 0,50, elegido en validación después de la búsqueda.
- Autoras: Mónica Acevedo Sánchez e Ingrid Vanessa López Tautiva, Especialización en Analítica de Datos, CUN.

## Datos
- Fuente: Certificados de Residencia, Alcaldía Local 3 de Cartagena ([2muq-8ebv](https://www.datos.gov.co/d/2muq-8ebv)), CC BY-SA 4.0, descargados el 2026-10-31.
- Entrenamiento: 11.907 solicitudes, del 2024-01-02 al 2026-01-05 (8,5 % de rechazo). Prueba: 2.995, del 2026-01-06 al 2026-03-31 (18,8 %).
- 26 variables: residencia, solicitante y documento, barrio, calendario y carga reciente. Se excluye el código del trámite porque revela el resultado.

## Uso previsto
- Previsto: docencia, reproducción del estudio y punto de partida para una evaluación con más variables.
- Fuera de alcance: decidir o priorizar solicitudes, señalar personas o barrios, y aplicarlo en Barbosa o en otra entidad.

## Métricas
| Métrica | Validación (10 cortes) | Prueba |
|---|---|---|
| F1-macro | 0,519, IC 95 % [0,502; 0,536] | 0,494, IC 95 % [0,474; 0,514] |
| F1-macro de la base estratificada | 0,505, IC 95 % [0,491; 0,520] | 0,480, IC 95 % [0,463; 0,497] |
| AUC-ROC | 0,570 | 0,562 |
| Sensibilidad del rechazo | | 0,069 (39 de 563) |
| Precisión del rechazo | | 0,258 (39 de 151) |

La diferencia con la base no es significativa (Wilcoxon, p = 0,193; ajustado por Holm, 1,000). El criterio exigía una mejora de 0,05.

## Límites y riesgos
- **Extrapolación.** 60,3 % de la prueba tiene una carga de oficina mayor que la máxima vista al entrenar (979 solicitudes en 30 días), y el modelo interpreta esa carga al revés.
- **Equidad.** El barrio aporta 28 % de la importancia SHAP y las alertas falsas se concentran en algunos barrios (10,3 % en Pasacaballos frente a 2,9 % en el grupo de otros).
- **Etiqueta.** El rechazo mezcla dos estados de la fuente cuya diferencia no está documentada.
- **Prueba ya consultada.** La prueba se había visto en el ACA 2; una confirmación limpia requiere datos posteriores a marzo de 2026.
