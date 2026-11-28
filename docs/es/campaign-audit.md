# Auditoría de la campaña APMK — resumen público saneado

## Cobertura e integridad

La campaña incluye 98 datasets, 14 métodos y cinco semillas de ejecución por método: 6.860 registros brutos. Se registran 6.845 ejecuciones `ok` y 15 estados `infeasible_cf_cap`. Los 15 casos pertenecen a las tres variantes BIRCH del dataset Covertype 100k; no se consideran ARI cero ni fallos de clustering evaluables.

| Bloque | Datasets | Registros | Función |
|---|---:|---:|---|
| A — Principal 2D | 60 | 4.200 | Incluye la condición confirmatoria |
| B — Dimensionalidad 10D | 20 | 1.400 | Apoyo exploratorio |
| C — Controles no convexos | 10 | 700 | Controles negativos |
| D — Escala 100k | 3 | 210 | Demostración de escala |
| E — Datos reales | 5 | 350 | Comparación descriptiva |

## Procedencia metodológica

Los bloques sintéticos A–D y el bloque real E se ejecutaron con árboles de código limpios. Para E se añadió el argumento explícito `parser="liac-arff"` a `fetch_openml`, necesario para la carga de Pendigits y Letter. La modificación fue localizada en la ingestión de datos; no cambió los módulos del núcleo APMK ni la lógica de métricas/temporización. Esta diferencia queda documentada sin publicar hashes de commit ni identificadores de entorno local.

## Resultado confirmatorio

En la condición `spherical_separated`, `N=20.000`, `d=2`, `K=32`, con diez datasets independientes, APMK-Lloyd ratio 2 empató con KMeans `n_init=10` en ARI en los diez pares. El tiempo total mostró un speedup pareado mediano de 2,0784× y p ajustado Holm de 0,007812. No se observó mejora de ARI ni se estableció formalmente no inferioridad.

## Certificado Adaptive

Las 980 comparaciones diagnósticas coincidieron exactamente con su referencia Lloyd emparejada, con diferencia SSE cero. Las reducciones de evaluaciones de distancia fueron importantes en escenarios separados y de baja dimensionalidad, pero no se trasladaron uniformemente al tiempo integral.

## Límites estadísticos

Las semillas de ejecución se resumieron dentro de cada dataset; no se trataron como datasets independientes. Los datos reales corresponden a instancias fijas y se describen, no se usan como réplicas poblacionales. Los p-valores exploratorios deben revalidarse bajo la versión bloqueada de SciPy 1.18.1 antes de sostener inferencias secundarias.

## Privacidad del release

El paquete público contiene resultados agregados, figuras y documentación. Se excluyen logs brutos, snapshots del entorno, identificadores de máquina, usuario/host y rutas locales. Esta omisión no altera las tablas científicas consolidadas ni los comandos de reproducción.
