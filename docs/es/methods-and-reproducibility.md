# Métodos y reproducibilidad

## Métodos comparados

La campaña compara 14 configuraciones: APMK-Ward, APMK-Lloyd, APMK-Adaptive y APMK-LloydMatched con ratios 2 y 5; KMeans `n_init=1`; KMeans `n_init=10`; MiniBatchKMeans; BIRCH nativo; BIRCH-PredictCF-Ward; y BIRCH-PredictCF-Ward-Lloyd. LloydMatched es un comparador diagnóstico emparejado, no el baseline inferencial principal.

BIRCH-PredictCF reconstruye estadísticos suficientes desde las asignaciones `Birch.predict` antes de aplicar Ward sobre los CF. La selección BIRCH evalúa seis multiplicadores de umbral y elige el primer candidato factible sin consultar etiquetas. El tiempo del pipeline BIRCH incluye esa búsqueda.

## Diseño de datos

- **A — Principal 2D:** `N=20.000`, `d=2`, `K∈{8,32}`; escenarios esféricos separados, esféricos solapados y separados anisotrópicos; diez semillas independientes (1101–1110); gamma objetivo 4,0 en separados y 1,5 en solapados.
- **B — Dimensionalidad 10D:** `N=20.000`, `d=10`, `K∈{8,32}`; escenarios esféricos separados y solapados; cinco semillas (2101–2105).
- **C — Controles:** `moons` y `circles`, `K=2`, cinco semillas de datos cada uno (3101–3105).
- **D — Escala:** `N=100.000`, `d=2`, `K=32`, mezcla esférica separada, tres semillas (4101–4103).
- **E — Datos reales:** Wine (178×13, K=3), Digits (1.797×64, K=10), Pendigits (10.992×16, K=10), Letter (20.000×16, K=26) y Covertype (muestra determinista de 100.000 desde 581.012, 54 variables, K=7). Las primeras cuatro tablas se estandarizan con `StandardScaler`; en Covertype, las diez variables continuas se estandarizan y las 44 binarias se mantienen sin escalar.

## Semillas y unidad estadística

Cada método se ejecutó con semillas 42–46. Las cinco ejecuciones se resumen mediante una mediana dentro de cada dataset–método. Los contrastes confirmatorios utilizan diez datasets independientes de la condición principal. En B y C hay cinco datasets por condición, en D tres. En E las semillas son repeticiones técnicas sobre una instancia fija, no réplicas independientes de datos.

## Configuración del driver

- `apmk_builder_max_iter=3`.
- `apmk_lloyd_max_iter=300`, tolerancia `1e-4`.
- `apmk_adaptive_max_iter=30`, tolerancia `1e-5`.
- `run_seeds=[42,43,44,45,46]`.
- BIRCH multipliers `[0.75,1.0,1.25,1.5,1.75,2.0]` y máximo 800 CF.
- Silhouette con una muestra fija de 2.000.
- Warm-up habilitado y límite de un thread.

## Métricas y análisis

Se registran ARI, AMI, homogeneidad, completitud, V-measure, SSE, silhouette, Calinski–Harabasz, Davies–Bouldin, tamaño de clusters, tiempo integral, throughput, RSS estimado, iteraciones, evaluaciones de distancia, fracciones certificadas/fallback y contadores APMK/BIRCH.

`fit_pipeline_seconds` es el tiempo integral comparado. No debe confundirse reducción de evaluaciones de distancia con aceleración total. La estadística resume primero las semillas algorítmicas por dataset; los contrastes pareados utilizan Wilcoxon y corrección Holm en la familia confirmatoria.

## Procedencia del código

Los bloques A–D usaron una versión limpia del driver. Para ejecutar E se añadió explícitamente `parser="liac-arff"` a `fetch_openml` para la carga OpenML de Pendigits y Letter. El cambio afectó a ingestión de datos y no modificó los módulos APMK ni la lógica de métricas o temporización.

## Entorno y privacidad

La campaña usó Python 3.12 y el conjunto de dependencias bloqueado por el proyecto. El release público no conserva información de sistema operativo, hardware, usuario, host, rutas absolutas ni snapshots de entorno local. Para reproducir, utiliza el `uv.lock` del repositorio y los comandos exactos de [`REPRODUCIBILITY.md`](../REPRODUCIBILITY.md).

## Nota estadística abierta

El entorno original registró SciPy 1.18.1. Una revalidación independiente con SciPy 1.17.0 encontró diferencias exactas en 93 de 1.144 p-valores exploratorios; los contrastes confirmatorios principales y el ajuste Holm de esa familia sí se reprodujeron. No elevar inferencias exploratorias a claims científicos hasta verificarlas con SciPy 1.18.1.
