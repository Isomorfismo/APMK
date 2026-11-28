# APMK — Protocolo final de evaluación experimental

**Versión:** 1.0
**Fecha:** 15 de noviembre de 2026
**Estado:** Propuesta congelable antes de ejecutar la campaña confirmatoria
**Objetivo:** cerrar la primera evaluación de investigación de APMK y producir resultados reproducibles para `APMK v0.1.0-alpha`.

---

## 1. Objetivo y alcance

La evaluación no busca demostrar que APMK sea un algoritmo de clustering universal ni que supere a todos los métodos existentes. Busca caracterizar de forma reproducible:

1. Si la inicialización progresiva mediante microclusters mejora la calidad de K-Means en escenarios donde los grupos son compactos, relativamente separados y el número de clusters es elevado.
2. Qué coste computacional y de memoria tiene esa mejora frente a K-Means, MiniBatchKMeans y BIRCH.
3. Si el certificado geométrico de APMK-Adaptive reduce evaluaciones de distancia sin cambiar la partición obtenida por Lloyd completo.
4. En qué condiciones APMK deja de ser competitivo y cuáles son sus limitaciones.

**Hipótesis principal (H1):** en Gaussian separados con `K=32`, APMK-Lloyd ratio 2 produce una mejora práctica de ARI frente a KMeans `n_init=10`, sin un coste de tiempo desproporcionado.

**Hipótesis secundaria (H2):** APMK-Adaptive reduce el número de evaluaciones exactas de distancia frente a Lloyd completo y conserva la misma partición, aunque esa reducción no necesariamente implica menor tiempo de pared.

**Hipótesis de eficiencia (H3):** en el escenario principal, APMK puede ofrecer un mejor compromiso calidad-tiempo que KMeans `n_init=10`. No se presupone que sea más rápido que MiniBatchKMeans ni que BIRCH.

Las hipótesis y los criterios de interpretación se fijan antes de ejecutar la campaña final. No se cambiarán parámetros tras inspeccionar ARI, AMI u otras métricas que utilicen las etiquetas.

## 2. Diseño general de la campaña

La campaña se divide en cuatro bloques:

| Bloque | Propósito | Uso inferencial |
|---|---|---|
| A. Sintético principal, 2D | Probar H1 y comparar calidad-tiempo | Confirmatorio |
| B. Sintético de dimensionalidad, 10D | Comprobar robustez frente a dimensión | Secundario/exploratorio |
| C. Datasets reales | Comprobar comportamiento fuera del generador sintético | Descriptivo |
| D. Controles no convexos y escalabilidad | Documentar límites y coste a mayor N | Exploratorio |

La unidad independiente de análisis para los experimentos sintéticos es **el dataset generado con una semilla de datos distinta**. Las semillas de ejecución de los algoritmos son repeticiones dentro de un mismo dataset; no se contarán como datasets independientes.

### 2.1 Bloque A: sintético principal (confirmatorio)

- `n_samples = 20_000` por dataset.
- `n_features = 2`.
- `K ∈ {8, 32}`.
- Escenarios:
  - `spherical_separated`.
  - `spherical_overlapping`.
  - `anisotropic_separated`.
- `10` semillas independientes de generación por combinación escenario/K.
- Total: `3 × 2 × 10 = 60` datasets independientes.

### 2.2 Bloque B: robustez de dimensionalidad

- `n_samples = 20_000`.
- `n_features = 10`.
- `K ∈ {8, 32}`.
- Escenarios `spherical_separated` y `spherical_overlapping`.
- `5` semillas independientes por combinación.
- Total: `2 × 2 × 5 = 20` datasets.

Este bloque no sustituye el resultado confirmatorio de 2D. Se analizará por separado.

### 2.3 Generador sintético especificado

Para hacer comparables los escenarios y reducir grados de libertad:

1. Los clusters tendrán tamaños equilibrados; `n_samples` se repartirá entre `K` grupos y los puntos se mezclarán con una permutación controlada por la semilla.
2. Se generarán `K` centros a partir de una distribución normal multivariada usando la semilla del dataset.
3. Se escalará el conjunto de centros para controlar la separación mínima. Definir:

   `gamma = min_{i != j} ||mu_i - mu_j|| / (2 * sigma_max)`

   donde `sigma_max` es la mayor desviación estándar principal de los clusters.
4. Se fijarán estos niveles:
   - Separado: `gamma = 4.0`.
   - Solapado: `gamma = 1.5`.
5. En `spherical_*`, cada cluster usa `Sigma_k = I`.
6. En `anisotropic_separated`, cada cluster usa una matriz de covarianza con número de condición de eigenvalores `10`; la orientación se genera independientemente por cluster con la semilla correspondiente y `sigma_max = 1`.
7. Se guardarán las semillas, centros, matrices de covarianza y tamaños exactos de los grupos en un manifiesto del dataset. No se regenerarán datasets para reemplazar resultados desfavorables.

La separación `gamma` se calculará y guardará en cada dataset; es una comprobación del generador, no una métrica usada para seleccionar resultados.

### 2.4 Bloque C: datasets reales

Se utilizarán los datos completos cuando el coste sea razonable. En Covertype se realizará primero una evaluación de 100 000 observaciones elegidas mediante muestreo aleatorio reproducible sin consultar las etiquetas; la ejecución completa de 581 012 observaciones será una prueba de escalabilidad separada.

| Dataset | N | Dimensiones | K de referencia | Uso |
|---|---:|---:|---:|---|
| Wine | 178 | 13 | 3 | Dataset pequeño; control de calidad, no de velocidad |
| Digits (`load_digits`) | 1 797 | 64 | 10 | Datos de imagen vectorizados |
| Pendigits | 10 992 | 16 | 10 | Dataset mediano de escritura |
| Letter Recognition | 20 000 | 16 | 26 | K relativamente alto |
| Covertype | 581 012 | 54 | 7 | Escalabilidad; muestra de 100k y prueba completa opcional |

Las etiquetas reales se usarán exclusivamente para métricas externas y para fijar `K` de referencia. No se usarán para entrenar, inicializar, seleccionar umbrales ni ajustar hiperparámetros.

**Preprocesamiento:** aplicar `StandardScaler` a las variables numéricas de Wine, Digits, Pendigits y Letter. Para Covertype, estandarizar las 10 variables cuantitativas y mantener las 44 variables indicadoras binarias en `{0,1}`. No aplicar PCA en la evaluación principal. Guardar el transformador y los parámetros usados.

Los resultados de datasets reales se describirán individualmente. Cinco datasets distintos no se tratarán como una muestra estadística homogénea para afirmar superioridad general.

### 2.5 Bloque D: controles y escalabilidad

- `moons` y `circles`, `K=2`, con cinco semillas cada uno: control negativo para documentar que APMK no está diseñado para recuperar geometrías no convexas.
- Escalabilidad sintética: `n_samples=100_000`, `K=32`, `d=2`, escenario `spherical_separated`, tres semillas de datos.
- Covertype completo: `N=581_012`, `K=7`, una ejecución por método en el conjunto completo, si la memoria disponible permite completar el benchmark sin swap excesivo.

Estos resultados no se mezclarán con el análisis confirmatorio principal.

## 3. Métodos comparados

### 3.1 Métodos principales

| Familia | Variante | Configuración congelada |
|---|---|---|
| APMK | `APMK-Ward-ratio2` | `M0=2K`, builder MiniBatchKMeans, `max_iter=3`, reducción Ward hasta K |
| APMK | `APMK-Ward-ratio5` | Igual, `M0=5K` |
| APMK | `APMK-Lloyd-ratio2` | Ward ratio 2 seguido de Lloyd completo |
| APMK | `APMK-Lloyd-ratio5` | Ward ratio 5 seguido de Lloyd completo |
| APMK | `APMK-Adaptive-ratio2` | Misma inicialización; asignación/refinamiento mediante certificado geométrico |
| APMK | `APMK-Adaptive-ratio5` | Igual, ratio 5 |
| K-Means | `KMeans-n_init1` | `k-means++`, `n_init=1`, `max_iter=300`, `tol=1e-4`, algoritmo Lloyd |
| K-Means | `KMeans-n_init10` | Igual, `n_init=10`; baseline clásico principal |
| MiniBatch | `MiniBatchKMeans` | `k-means++`, `n_init=10`, `batch_size=1024`, `max_iter=300`, `reassignment_ratio=0.01` |
| BIRCH | `BIRCH-native` | CF-Tree y etapa global nativa de sklearn con `n_clusters=K` |
| BIRCH | `BIRCH-PredictCF-Ward` | Ward ponderado sobre estadísticas reconstruidas desde `Birch.predict` |
| BIRCH | `BIRCH-PredictCF-Ward-Lloyd` | Variante anterior seguida de Lloyd completo; baseline BIRCH ponderado principal |

`KMeans-Elkan` puede conservarse como resultado suplementario de Step 10, pero no es necesario para la comparación confirmatoria.

**Control de corrección adicional del driver v1.0.3 (no es un competidor primario):**
`APMK-LloydMatched-ratio2` y `APMK-LloydMatched-ratio5` ejecutan asignación punto a punto completa desde los mismos centros Ward usados por Adaptive. Usan el mismo límite de iteraciones, la tolerancia absoluta de desplazamiento máximo de centroides y la política de retención de centroides vacíos de `adaptive_refinement`. Su propósito es aislar el efecto del certificado geométrico; no se incluyen en las pruebas Friedman/Wilcoxon ni en las figuras del leaderboard. `APMK-Lloyd-ratio{2,5}` permanece como comparación convencional con scikit-learn, que usa su propio criterio de convergencia.

### 3.2 Ablaciones APMK

Se informarán tres efectos por separado:

1. **Granularidad:** ratio 2 frente a ratio 5.
2. **Refinamiento:** Ward frente a Ward + Lloyd.
3. **Certificado:** Adaptive frente a Lloyd completo con la misma inicialización.

Para Adaptive se registrarán, además de calidad y tiempo:

- `certified_fraction`: fracción ponderada por puntos asignada mediante certificado;
- `certified_microcluster_fraction`: fracción de microclusters certificados (puede diferir si los tamaños son desiguales);
- `fallback_fraction`: fracción de puntos que requieren fallback a evaluación exacta;
- número de evaluaciones exactas de distancia instrumentadas por Adaptive;
- referencia teórica de asignación Lloyd completa para el mismo número de iteraciones (`N*K*iterations`), claramente diferenciada de un contador interno medido de scikit-learn;
- equivalencia de partición frente a Lloyd completo, mediante ARI entre ambas salidas y comparación de SSE. El control estricto es `APMK-LloydMatched`, con el mismo criterio de parada; scikit-learn Lloyd se conserva como comparador convencional.

### 3.3 Baseline BIRCH sin ambigüedad de pertenencia

El baseline ponderado confirmatorio será `BIRCH-PredictCF-Ward(-Lloyd)`:

1. Ajustar `Birch(n_clusters=None)` con el umbral seleccionado por la regla no supervisada de la sección 4.
2. Obtener la asignación final de cada observación con `Birch.predict(X)`.
3. Reconstruir para cada CF predicho `n_i`, `sum(x)`, `sum(||x||²)`, centroide, SSE y radio conservador usando **esas mismas asignaciones**.
4. Aplicar Ward ponderado por `n_i` a esos CF.
5. Mapear cada punto a la etiqueta Ward de su CF.
6. Para la variante `-Lloyd`, usar los centroides resultantes como inicialización de Lloyd sobre los puntos originales.

Así, las estadísticas que entran a Ward corresponden a la pertenencia CF que se utiliza para mapear los puntos. Esto evita mezclar estadísticas de inserción del CF-Tree con asignaciones posteriores de `Birch.predict`.

La variante antigua basada en estadísticas internas de inserción del CF-Tree puede conservarse como diagnóstico histórico, acompañada de `cf_prediction_count_tv`, pero no será el baseline confirmatorio principal.

## 4. Hiperparámetros y selección sin etiquetas

### 4.1 APMK

- Ratios fijados: `{2, 5}`.
- Builder: MiniBatchKMeans con `max_iter=3`.
- No probar nuevos ratios durante la campaña confirmatoria.
- No seleccionar entre ratio 2 y 5 por ARI. Se reportarán ambos.

### 4.2 BIRCH

Para evitar seleccionar el umbral con etiquetas, se utilizará una regla de capacidad fijada de antemano:

- `threshold = multiplier * sqrt(n_features)`.
- Multiplicadores candidatos, en orden: `[0.75, 1.0, 1.25, 1.5, 1.75, 2.0]`.
- `birch_max_cf = 800`.
- Elegir el primer multiplicador que satisfaga simultáneamente `K <= n_predicted_cf`, `K <= n_stored_cf` y `n_stored_cf <= 800`. `n_predicted_cf` es el número de etiquetas CF distintas devueltas por `Birch.predict(X)`; `n_stored_cf` es `len(birch.subcluster_centers_)`, que limita el tamaño de la etapa Ward de BIRCH-native. La condición `K <= n_stored_cf` es redundante cuando los IDs predichos son subconjunto de los CF almacenados, pero se comprueba explícitamente para detectar inconsistencias.
- Si ningún candidato cumple la condición, registrar el método como `infeasible_cf_cap`; no elegir el umbral mirando ARI, AMI o etiquetas.
- Evaluar todos los candidatos del grid ascendente, registrar ambos recuentos (`n_predicted_cf` y `n_stored_cf`) para cada candidato y seleccionar el primero que cumpla la regla. Los candidatos posteriores se conservan como análisis de sensibilidad y no pueden reemplazar al seleccionado, aunque tengan menos CF.
- El tiempo de selección incluye el ajuste y predicción de todos los candidatos del grid; se reportará también el tiempo de la etapa global una vez elegido el umbral. Esta regla permite auditar la sensibilidad sin ocultar el coste de búsqueda.
- La lista de multiplicadores debe ser estrictamente creciente y sin duplicados.

La selección del umbral se basa únicamente en K conocido, dimensión y presupuesto de CF. No utiliza las etiquetas reales o sintéticas.

Para transparencia, conservar también una tabla con todos los umbrales candidatos y sus resultados. La comparación de un único punto BIRCH seleccionado seguirá la regla de capacidad, no el mejor ARI.

### 4.3 K-Means y MiniBatchKMeans

Todos los métodos reciben la misma matriz `X`, el mismo `K`, el mismo orden de filas y el mismo tipo numérico. Usar `float64` para todos los métodos en la comparación principal. Los parámetros anteriores no se ajustan por dataset.

## 5. Repeticiones, aleatoriedad y unidad estadística

### 5.1 Experimentos sintéticos

- Cada combinación de escenario/K/dimensión genera 10 datasets independientes en el bloque principal y 5 en el bloque 10D.
- Cada método estocástico se ejecuta con cinco `run_seeds` fijas: `[42, 43, 44, 45, 46]`.
- Los resultados de las cinco ejecuciones de un método en el mismo dataset se condensan en la **mediana por dataset y método**.
- Los métodos deterministas pueden devolver la misma partición en cada repetición; se repiten las mediciones de tiempo, no se presentan como nuevas observaciones independientes.

### 5.2 Datasets reales

Ejecutar cinco semillas de algoritmo para métodos estocásticos y reportar mediana y dispersión. La variación entre semillas no se interpretará como variación entre datasets independientes.

### 5.3 Semillas y manifiesto

Usar listas explícitas de `data_seeds` y `run_seeds`; guardarlas en `manifest.json`. Cada fila raw debe identificar `dataset_id`, escenario, N, d, K, `data_seed`, `run_seed`, método, configuración y versión de código.

No reemplazar una semilla porque genere un resultado malo, lento o inesperado. Los fallos y los métodos que superen el presupuesto de recursos se registran como tales.

## 6. Métricas

### 6.1 Métricas primarias

1. **ARI:** calidad externa de la partición. Es la métrica primaria de calidad.
2. **Tiempo total de pipeline:** segundos de pared desde el inicio del ajuste hasta disponer de las etiquetas finales. Incluye construcción de microclusters, reducción Ward, asignación/refinamiento y, para BIRCH, la búsqueda del umbral definida en la sección 4.2. También se reportará por separado el tiempo del ajuste final una vez elegido el umbral.

### 6.2 Métricas secundarias

- AMI, homogeneidad, completitud y V-measure.
- SSE global y razón `SSE_method / SSE_KMeans_n_init10` dentro del mismo dataset.
- Silhouette sobre una muestra fija de hasta 2 000 observaciones, idéntica para todos los métodos del mismo dataset.
- Calinski-Harabasz y Davies-Bouldin.
- Número de clusters no vacíos, tamaños mínimo/mediano/máximo y coeficiente de variación de tamaños.
- Iteraciones, evaluaciones de distancia, throughput y pico de RSS.
- Para APMK, tiempos separados de construcción, Ward, mapping y refinamiento.
- Para Adaptive: tasa de certificación y fallback.
- Para BIRCH: número de CF, tiempo de creación del CF-Tree y tiempo de reducción global.

Las etiquetas de referencia nunca entran al ajuste; solo se utilizan después para calcular métricas externas.

### 6.3 Tiempo y memoria

- Ejecutar secuencialmente, sin otras cargas intensivas en la máquina.
- Limitar los hilos nativos a uno con `threadpoolctl` durante el benchmark principal.
- Hacer una ejecución de calentamiento no contabilizada por método en una entrada representativa pequeña; después medir las ejecuciones completas especificadas para cada dataset.
- Medir cinco ejecuciones por método/dataset, correspondientes a las cinco `run_seeds` de los métodos estocásticos, y guardar cada tiempo individual. En métodos deterministas, repetir cinco ajustes idénticos para estimar variabilidad temporal; esas repeticiones no cuentan como semillas independientes.
- Excluir de `fit_pipeline_seconds` la descarga de datasets, generación sintética, escalado y cálculo de métricas. Informar el preprocesamiento por separado.
- Medir memoria por proceso aislado cuando sea posible; de lo contrario, etiquetar explícitamente RSS como estimación y no comparar máximos acumulados del mismo proceso.
- Guardar SO, CPU, RAM, Python, NumPy, SciPy, scikit-learn, threadpoolctl y número de hilos.

## 7. Pruebas de corrección obligatorias antes del benchmark

No iniciar la campaña confirmatoria hasta que todas estas pruebas pasen:

1. **Conservación de población:** `sum(n_i) == N` en cada partición de microclusters.
2. **Conservación de suma:** `sum(n_i * mu_i)` coincide con `sum(X)` dentro de tolerancia numérica.
3. **Identidad de SSE:** la suma de SSE internos más la dispersión de centroides reproduce el SSE directo del conjunto.
4. **Ward:** el SSE de un merge coincide con el SSE calculado directamente sobre los puntos de los dos grupos.
5. **Radio:** para datasets de prueba pequeños, el radio conservador satisface `R_i >= max_x ||x - mu_i||`. Si se usa `sqrt(SSE_i)`, documentar que es una cota superior, no el radio geométrico exacto.
6. **Certificado Adaptive:** todo bloque certificado tiene la misma asignación que la evaluación punto a punto del centroide más cercano. Los casos ambiguos usan fallback.
7. **Equivalencia Adaptive/Lloyd:** en escenarios cubiertos por la implementación, comprobar particiones y SSE frente a Lloyd completo con la misma inicialización; cualquier discrepancia se registra, no se oculta.
8. **Salida:** exactamente N etiquetas, K clusters no vacíos cuando el método afirma producir K, sin NaN/Inf.
9. **Reproducibilidad:** mismas versiones/semillas producen los mismos resultados de calidad; cualquier diferencia de plataforma se documenta.
10. **Pruebas del paquete:** `pytest -q` (o suite equivalente) sin fallos.

Las tolerancias numéricas deben fijarse en los tests (por ejemplo, `rtol=1e-9`, `atol=1e-10` para identidades en float64, ajustándolas solo con justificación).

## 8. Análisis estadístico preespecificado

### 8.1 Agregación correcta

1. Para cada dataset y método, calcular la mediana de las repeticiones de algoritmo.
2. Todas las comparaciones pareadas se hacen entre métodos sobre el mismo `dataset_id`.
3. Nunca contar las cinco `run_seeds` como cinco datasets independientes.

### 8.2 Comparaciones confirmatorias

El escenario confirmatorio es `spherical_separated`, `K=32`, `d=2`, con diez datasets independientes.

Comparaciones principales:

- `APMK-Lloyd-ratio2` frente a `KMeans-n_init10`.
- `APMK-Lloyd-ratio2` frente a `BIRCH-PredictCF-Ward-Lloyd`.

Endpoints confirmatorios:

- ARI (mayor es mejor).
- Tiempo total de pipeline (menor es mejor).

Se informarán diferencia pareada, intervalo de confianza bootstrap del 95 %, Wilcoxon signed-rank bilateral, tamaño de efecto y victorias/empates/derrotas. Ajustar los cuatro contrastes confirmatorios con Holm.

### 8.3 Comparaciones secundarias

- Friedman por condición homogénea (no mezclar sin distinción escenarios, K o dimensiones) usando una fila por dataset independiente y una columna por método.
- Reportar estadístico, p-value, número de bloques completos y Kendall's W.
- Post-hoc pareado frente a los dos baselines principales, con corrección Holm por familia de métrica y escenario.
- Reportar medianas, IQR, diferencias pareadas y CIs; no depender exclusivamente de p-values.

El bloque 10D, las ablaciones, el resto de escenarios y los datasets reales se consideran secundarios/exploratorios.

### 8.4 Datasets reales

Presentar resultados por dataset y método, sin un Friedman global sobre cinco datasets heterogéneos. Las etiquetas de clase son una referencia externa, no necesariamente la estructura de clusters natural.

### 8.5 Interpretación de significancia

Friedman es una prueba ómnibus: una diferencia global significativa no demuestra por sí sola que un método específico sea superior. Las conclusiones de superioridad requieren contrastes pareados, corrección por comparaciones múltiples, tamaño de efecto e intervalos de confianza.

## 9. Criterios para las afirmaciones del artículo/README

Estos umbrales son reglas de interpretación predefinidas, no condiciones para impedir la publicación.

### Afirmación de mejora de calidad

Se podrá afirmar que APMK mejora ARI en el escenario confirmatorio solo si:

- la mejora mediana de ARI frente al baseline es al menos `+0.01`;
- el intervalo de confianza del 95 % de la diferencia pareada no incluye cero;
- el contraste conserva significancia después de Holm.

Si no se cumplen, describir la diferencia como tendencia exploratoria o ausencia de evidencia de mejora.

### Afirmación de eficiencia

Se podrá afirmar que APMK reduce tiempo frente a un baseline solo si:

- la mediana del speedup es al menos `1.20×`;
- el intervalo de confianza del 95 % del speedup queda por encima de `1.0×`;
- ARI es no inferior con margen predefinido de `-0.01`.

No afirmar superioridad en velocidad frente a MiniBatchKMeans o BIRCH salvo que los datos la demuestren explícitamente.

### Afirmación sobre Adaptive

Se podrá afirmar que Adaptive ahorra evaluaciones de distancia si disminuye esas evaluaciones y conserva la partición/SSE dentro de tolerancias. Solo se afirmará que acelera el tiempo de ejecución si el tiempo medido también mejora.

Si APMK no supera los umbrales anteriores, sigue siendo publicable como método experimental si se describen fielmente sus resultados, su coste y su dominio de aplicación.

## 10. Reglas de parada y control de cambios

La campaña se considera cerrada cuando:

- pasan todas las pruebas de corrección;
- se completa el bloque sintético principal o se documentan formalmente los datasets/métodos que no pudieron ejecutarse;
- se procesan los datasets reales previstos o se registran las razones de exclusión;
- se generan los CSV raw, resúmenes por dataset, pruebas estadísticas y figuras;
- cada resultado puede reproducirse a partir de configuración, semillas y versión de código.

Durante la campaña confirmatoria:

- No añadir algoritmos ni cambiar ratios por observar resultados.
- No ajustar hiperparámetros con etiquetas.
- No eliminar ejecuciones lentas o desfavorables sin registrar el motivo.
- Si se corrige un bug, incrementar la versión/commit, repetir los tests y volver a ejecutar todas las celdas afectadas. Si el bug puede afectar resultados previos, repetir toda la campaña afectada.
- Cualquier análisis nuevo no preespecificado se etiqueta como exploratorio.

## 11. Artefactos que deben producirse

```text
results/final/
├── manifest.json
├── raw_runs.csv
├── dataset_level_medians.csv
├── condition_summary.csv
├── paired_effects.csv
├── friedman_by_condition.csv
├── posthoc_wilcoxon_holm.csv
├── birch_threshold_selection.csv
├── adaptive_diagnostics.csv
├── adaptive_partition_comparison.csv
├── environment.txt
└── figures/
    ├── ari_by_condition.png
    ├── time_quality_pareto.png
    ├── sse_ratio_by_condition.png
    ├── adaptive_certification.png
    └── scalability.png
```

Además, conservar los datasets sintéticos o, como mínimo, el manifiesto completo para poder regenerarlos exactamente.

## 12. Requisitos mínimos para APMK v0.1.0-alpha

- Código fuente organizado en un paquete importable.
- API básica documentada: entrada `X`, `K`, parámetros y salida de etiquetas/centros/diagnósticos.
- Tests unitarios y de invariantes.
- README con instalación, ejemplo mínimo, resumen del algoritmo, límites conocidos y enlace a resultados.
- Documentación matemática de Ward, SSE y certificado Adaptive.
- Instrucciones exactas para reproducir los benchmarks.
- Versiones de dependencias y entorno registrados.
- Licencia elegida por los autores y atribución correcta de los datasets.
- No presentar APMK como sustituto general de DBSCAN, Spectral Clustering ni otros algoritmos diseñados para geometrías no convexas.

La publicación alpha no requiere demostrar superioridad universal ni completar optimizaciones futuras. Requiere que la implementación y los resultados publicados sean trazables, reproducibles y honestos.

## 13. Decisiones congeladas y puntos que requieren confirmación antes de correr

La propuesta fija los parámetros técnicos anteriores. Antes de iniciar la campaña final solo deben verificarse estos puntos operativos:

1. Confirmar que el generador sintético de Step 10 puede implementar exactamente los escenarios y el control `gamma` especificados; si no, crear un generador versionado y congelarlo antes del benchmark.
2. Implementar el baseline `BIRCH-PredictCF-Ward(-Lloyd)` con estadísticas reconstruidas desde `Birch.predict`, sin depender de atributos privados de scikit-learn.
3. Asegurar que el benchmark mide el tiempo completo de selección de umbral BIRCH y el tiempo final por separado.
4. Fijar el commit exacto de APMK y las versiones del entorno antes de la ejecución confirmatoria.

**Decisión recomendada:** después de resolver esos cuatro puntos y pasar los tests, no se harán más cambios algorítmicos antes de publicar la primera versión alpha, salvo correcciones de errores.

---

## Addendum de implementación — Driver v1.0.4

- El driver evalúa todos los seis umbrales BIRCH preespecificados, marca el
  primer candidato factible como `selected` y los candidatos factibles
  posteriores como `feasible_not_selected`.
- El tiempo completo de evaluación del grid se contabiliza en la selección de
  umbral y en el tiempo total del pipeline BIRCH.
- El manifiesto registra `git_commit` y `git_dirty`; `--require-clean-git`
  permite bloquear campañas confirmatorias sin commit o con árbol modificado.
- La identificación de CPU usa una alternativa de `/proc/cpuinfo` en Linux.

## Addendum de implementación — Driver v1.0.3

Este addendum aclara dos controles incorporados después del smoke test de
integración. No cambia la matriz de datasets ni los criterios confirmatorios
del protocolo:

1. **Lloyd equiparado para Adaptive.** Además del APMK-Lloyd convencional de
   scikit-learn, el driver ejecuta `APMK-LloydMatched`. Este control evalúa todos
   los puntos en cada iteración (`N*K` comparaciones por iteración), usa el
   mismo Ward inicial, el mismo límite de iteraciones y la misma regla de
   parada absoluta que Adaptive. Los resultados se guardan en
   `adaptive_partition_comparison.csv`; no entran como método independiente
   en Friedman, Wilcoxon/Holm ni en el leaderboard principal.
2. **Capacidad BIRCH para todas las variantes.** La selección limita los CF
   almacenados utilizados por BIRCH-native (`n_stored_cf`) y exige al menos K
   CF efectivamente predichos para las variantes PredictCF (`n_predicted_cf`).
   Ambos recuentos se registran por intento.

Las diferencias numéricas de acumulación de sumas en coma flotante pueden
existir entre la agregación de estadísticas suficientes de Adaptive y la suma
punto a punto del control Lloyd. Por ello se reportan tanto identidad exacta
de partición como ARI y diferencia de SSE; no se oculta una discrepancia.

---

## Fuentes de datasets

- [scikit-learn: `load_digits`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) — 1 797 observaciones, 64 características y 10 clases.
- [scikit-learn: `load_wine`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html) — 178 observaciones, 13 características y 3 clases.
- [UCI: Pen-Based Recognition of Handwritten Digits](https://doi.org/10.24432/C5MG6K) — 10 992 observaciones y 16 características.
- [UCI: Letter Recognition](https://archive.ics.uci.edu/dataset/59/letter) — 20 000 observaciones y 16 características; 26 letras.
- [scikit-learn: `fetch_covtype`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_covtype.html) — 581 012 observaciones, 54 características y 7 clases.
