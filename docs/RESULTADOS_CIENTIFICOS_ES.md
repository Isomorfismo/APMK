# Resultados científicos de APMK — campaña v1.0.4

**Protocolo:** 1.0 · **Driver:** 1.0.4 · **Fecha del análisis:** 25 de noviembre de 2026\
**Base de evidencia:** cinco bloques de benchmark, 98 datasets, 14 métodos, cinco semillas de ejecución por método y 6.860 filas brutas.

## 1. Resumen

La campaña muestra que APMK-Lloyd con ratio 2 puede ofrecer un compromiso competitivo entre calidad y tiempo frente a KMeans con múltiples inicializaciones en los escenarios gaussianos estudiados. En la condición confirmatoria principal (`N=20.000`, `d=2`, `K=32`, mezcla esférica separada), APMK-Lloyd ratio 2 y KMeans `n_init=10` obtuvieron exactamente el mismo ARI en los diez datasets independientes. El tiempo integral mediano fue 0,0678 s para APMK y 0,1405 s para KMeans, lo que corresponde a un speedup pareado mediano de 2,078× para APMK. La diferencia temporal fue significativa después de Holm (`p_ajustado=0,007812`), pero no hubo mejora de ARI (`p=1,0`). Además, el criterio registrado de no inferioridad de calidad no pasó; por tanto, el resultado debe describirse como igualdad observada en esta muestra, no como una demostración formal de no inferioridad.

El certificado adaptativo reprodujo exactamente la partición de su referencia Lloyd emparejada en 980/980 comparaciones. Cuando los microclusters fueron certificables, redujo fuertemente las evaluaciones de distancia; en dimensión 10 solapada y en varios datos reales la certificación fue escasa o nula, y el beneficio integral desapareció. Los controles `moons` y `circles` no respaldan un uso general del método para geometrías no convexas.

La conclusión global no es que APMK supere universalmente a KMeans, MiniBatchKMeans o BIRCH. La evidencia caracteriza **cuándo** la agregación por microclusters y el certificado adaptativo pueden ser útiles, así como las condiciones donde no ofrecen ventaja.

## 2. Diseño y unidades de análisis

| Bloque | Diseño | Datasets independientes | Filas brutas |
|---|---|---:|---:|
| A | 3 escenarios 2D × K 8/32 × 10 semillas de datos | 60 | 4.200 |
| B | 2 escenarios 10D × K 8/32 × 5 semillas | 20 | 1.400 |
| C | `moons` y `circles` × 5 semillas | 10 | 700 |
| D | N=100.000, d=2, K=32 × 3 semillas | 3 | 210 |
| E | Wine, Digits, Pendigits, Letter y muestra Covertype 100k | 5 | 350 |
| **Total** | | **98** | **6.860** |

Cada método se ejecutó con cinco semillas (`42–46`). En los bloques sintéticos A–D, las semillas de datos generan instancias independientes según el diseño descrito en el protocolo. Las cinco semillas algorítmicas se resumen primero mediante una mediana por dataset y método; las comparaciones pareadas inferenciales utilizan el dataset como unidad estadística. No se cuentan las cinco ejecuciones algorítmicas como cinco datasets independientes.

En E, cada dataset real es una instancia fija. Las cinco semillas son repeticiones de inicialización sobre esa misma instancia; los resultados reales se interpretan descriptivamente.

## 3. Resultado confirmatorio principal

Condición: mezcla gaussiana esférica separada, `N=20.000`, `d=2`, `K=32`, diez semillas de datos independientes. Contraste primario: `APMK-Lloyd-ratio2` frente a `KMeans-n_init10`.

| Métrica | APMK-Lloyd r2 | KMeans n_init=10 | Contraste pareado |
|---|---:|---:|---|
| ARI mediano | 1,000 | 1,000 | Diferencia mediana 0; 10/10 empates; Wilcoxon p=1,000 |
| Tiempo integral mediano | 0,067804 s | 0,140475 s | Diferencia mediana −0,072299 s; IC95% [−0,074207; −0,065422] |
| Speedup pareado mediano | — | — | 2,078× a favor de APMK; IC95% [1,898; 2,124] |

El contraste temporal tiene `p=0,001953` antes de corrección y `p_ajustado=0,007812` en la familia confirmatoria Holm de cuatro contrastes. La calidad presenta igualdad observada en los diez pares, pero no evidencia de mejora (`p=1,0`). El campo de no inferioridad de calidad del análisis registrado es `False`; no debe afirmarse una prueba formal de no inferioridad.

En esta condición, MiniBatchKMeans (0,063672 s) y KMeans `n_init=1` (0,017792 s) fueron más rápidos que APMK. Por tanto, la conclusión confirmatoria es específica: APMK-Lloyd ratio 2 reduce el tiempo frente a KMeans `n_init=10` en esta condición manteniendo el mismo ARI observado, pero no es el método más rápido entre todos los comparadores.

Frente a `BIRCH-PredictCF-Ward-Lloyd`, APMK tuvo speedup mediano de 19,624× (p ajustado Holm 0,007812), pero esa comparación incluye el tiempo de evaluación de la rejilla de seis umbrales BIRCH. Debe presentarse con esa salvedad.

## 4. Bloque principal 2D: solapamiento y anisotropía

### 4.1 Mezclas esféricas solapadas

Para `K=8`, APMK-Lloyd ratio 2 obtuvo ARI mediano 0,937683 frente a 0,937871 de KMeans `n_init=10`; los resultados de calidad son muy próximos. El tiempo mediano fue 0,029815 s frente a 0,048161 s, pero KMeans `n_init=1` (0,008511 s) y MiniBatch (0,027096 s) fueron más rápidos.

Para `K=32`, APMK-Lloyd ratio 2 obtuvo ARI 0,991137, frente a 0,991211 de KMeans `n_init=10`. El tiempo fue 0,070059 s frente a 0,146189 s. MiniBatch (0,063392 s) y KMeans `n_init=1` (0,018402 s) fueron más rápidos, aunque con ARI menor en esta condición (0,974385 y 0,960513, respectivamente).

APMK-Ward ratio 2 obtuvo ARI 0,915966 en `K=8`, por debajo de APMK-Lloyd y de los KMeans comparadores. Esto confirma que la etapa de refinamiento afecta materialmente la calidad final.

### 4.2 Mezclas separadas y anisotrópicas

En las condiciones separadas, las medianas de ARI se situaron en 1,0 para todos los métodos en 2D. En esos casos no existe margen empírico para demostrar superioridad de calidad y la comparación se reduce principalmente al coste temporal. KMeans `n_init=1` fue el más rápido en múltiples condiciones; MiniBatch también compitió fuertemente.

### 4.3 Ratio 2 frente a ratio 5

En el bloque principal, ratio 5 incrementó sustancialmente los tiempos para APMK-Lloyd (por ejemplo, aproximadamente 0,20 s frente a 0,07 s en `K=32`) sin aportar una mejora consistente de ARI en las mezclas sintéticas. La evidencia de esta campaña favorece ratio 2 como configuración de coste–calidad; no demuestra que ratio 2 sea óptimo para todos los problemas.

## 5. Dimensionalidad 10D

El bloque B contiene cinco semillas independientes por condición y se considera evidencia exploratoria/descriptiva, no confirmatoria.

- **Separado, K=32:** APMK-Lloyd ratio 2 obtuvo ARI 1,0 y tiempo 0,086730 s; KMeans `n_init=10` obtuvo ARI 1,0 y 0,252453 s. MiniBatch fue más rápido (0,073129 s), así como KMeans `n_init=1` (0,028569 s).
- **Solapado, K=8:** ARI 0,842720 para APMK-Lloyd ratio 2 y 0,842693 para KMeans `n_init=10`; tiempos 0,043600 s y 0,115240 s. KMeans `n_init=1` y MiniBatch fueron más rápidos.
- **Solapado, K=32:** APMK-Lloyd ratio 2 alcanzó ARI 0,964042 y 0,088999 s; KMeans `n_init=10`, ARI 0,950688 y 0,425088 s. Sin embargo, MiniBatch (0,076729 s) y KMeans `n_init=1` (0,050216 s) siguieron siendo más rápidos.

En la condición 10D solapada, la fracción mediana certificada fue 0 para ambos ratios. Al agregar los escenarios separados y solapados del bloque B, la mediana global del bloque es aproximadamente 3,4% para ratio 2 y 12,5% para ratio 5. La agregación global no debe confundirse con el resultado específico del escenario solapado. En esta geometría, la escasa certificación limita la poda de distancias y reduce el rendimiento de Adaptive.

## 6. Controles geométricos no convexos

En `circles`, los ARI medianos de los métodos se situaron alrededor de cero (por ejemplo, APMK-Lloyd ratio 2: −0,000047). Ninguno recuperó la estructura circular. En `moons`, los métodos se situaron alrededor de 0,48; APMK no mostró una ventaja clara. APMK-Ward ratio 5 descendió a ARI 0,433729.

Estos controles son evidencia explícita de alcance: APMK pertenece a la familia K-means y no debe describirse como un algoritmo general para clusters no convexos o de forma arbitraria.

## 7. Escala a 100.000 puntos

El bloque D incluye tres semillas de datos, por lo que documenta una demostración de escala y no una inferencia poblacional.

Todos los métodos evaluables obtuvieron ARI mediano 1,0, salvo diferencias marginales de BIRCH nativo y BIRCH CF-Ward (0,999979). Los tiempos medianos fueron:

| Método | ARI mediano | Tiempo integral mediano |
|---|---:|---:|
| APMK-Adaptive ratio 2 | 1,000 | 0,177322 s |
| APMK-Lloyd ratio 2 | 1,000 | 0,197006 s |
| KMeans n_init=10 | 1,000 | 0,828844 s |
| MiniBatchKMeans | 1,000 | 0,148313 s |
| KMeans n_init=1 | 1,000 | 0,092625 s |
| APMK-Lloyd ratio 5 | 1,000 | 0,445932 s |

APMK es más rápido que KMeans `n_init=10` en esta prueba, pero no supera a KMeans `n_init=1` ni a MiniBatch en tiempo absoluto.

## 8. Datasets reales

Los cinco datasets se evaluaron como instancias fijas, con cinco semillas de ejecución por método. No se interpretan como cinco réplicas independientes.

| Dataset | Resultado principal | Lectura |
|---|---|---|
| Wine (`178×13`, K=3) | APMK-Lloyd r2 y KMeans n_init=10: ARI 0,897495; 0,005882 s y 0,007949 s | Resultado competitivo; KMeans n_init=1 fue más rápido (0,002870 s). |
| Digits (`1.797×64`, K=10) | APMK-Ward r5: ARI 0,649883; APMK-Lloyd r2: 0,547600; KMeans n_init=10: 0,466157 | Ward r5 alcanzó el ARI más alto entre estos métodos, pero no fue la opción más rápida. |
| Pendigits (`10.992×16`, K=10) | KMeans n_init=10: ARI 0,604223; APMK-Ward r5: 0,579608; APMK-Lloyd r2: 0,552753 | KMeans n_init=10 tuvo mejor ARI; MiniBatch y KMeans n_init=1 fueron más rápidos. |
| Letter (`20.000×16`, K=26) | KMeans n_init=10: ARI 0,155883; APMK-Lloyd r5: 0,155417; r2: 0,152011 | Calidades cercanas y bajas; MiniBatch fue rápido. |
| Covertype 100k (`100.000×54`, K=7) | APMK-Lloyd r2: ARI 0,031849; MiniBatch: 0,016346; KMeans n_init=10: 0,022532 | ARI bajo en todos; el certificado no se activó prácticamente y Adaptive fue mucho más lento que Lloyd. |

En Covertype, los 10 atributos continuos se estandarizaron y las 44 variables binarias se mantuvieron sin escalar según el manifiesto. Se utilizó una muestra determinista de 100.000 puntos del dataset mayor. Los tres comparadores BIRCH no tuvieron una candidatura factible: para los seis umbrales, el árbol/representación terminó con `n_stored_cf=1` y `n_predicted_cf=1`, pese a que el objetivo era `K=7`. No se debe interpretar como BIRCH excediendo el cap de 800 ni como ARI=0; los resultados BIRCH son no disponibles bajo esta rejilla.

Los datasets reales muestran variación sustancial por conjunto y variante de APMK. No hay una única variante que gane en todos ellos.

## 9. Certificado adaptativo (H2)

`adaptive_partition_comparison.csv` registra 980 pares: 98 datasets × dos ratios × cinco semillas algorítmicas. En los 980 casos:

- `matched_lloyd_same_partition_exact=True`;
- ARI Adaptive vs Lloyd emparejado = 1,0;
- diferencia de SSE = 0.

Esta equivalencia se refiere a la **referencia Lloyd emparejada** que comparte la inicialización y la lógica diagnóstica del experimento. No equivale a optimalidad global ni a equivalencia universal con Lloyd de scikit-learn: la coincidencia exacta con esa referencia externa ocurrió en 604/980 comparaciones. Además, en 30 comparaciones (15 de controles y 15 de datos reales) la referencia emparejada no convergió dentro del límite de iteraciones registrado.

| Bloque | Ratio | Fracción certificada mediana | Reducción mediana de evaluaciones | Speedup mediano end-to-end vs Lloyd emparejado |
|---|---:|---:|---:|---:|
| Principal 2D | 2 | 0,984 | 51,29× | 1,165× |
| Principal 2D | 5 | 1,000 | 125,00× | 1,075× |
| 10D | 2 | 0,034 | 1,03× | 1,030× |
| 10D | 5 | 0,125 | 1,14× | 1,033× |
| Controles | 2 | 0,000 | 1,00× | 1,007× |
| Controles | 5 | 0,571 | 2,50× | 1,252× |
| Escala 100k | 2 | 0,984 | 60,53× | 1,334× |
| Escala 100k | 5 | 0,994 | 128,87× | 1,122× |
| Reales | 2 | 0,000 | 1,00× | 0,970× |
| Reales | 5 | 0,002 | 1,00× | 0,962× |

El factor de reducción de evaluaciones corresponde a operaciones de distancia de la fase de refinamiento, no al pipeline completo. En los datos reales, los valores de speedup inferiores a 1 indican que Adaptive fue más lento que la referencia emparejada.

Formulación adecuada para H2: **el certificado preservó exactamente la partición de su referencia Lloyd emparejada y redujo las evaluaciones de distancia en condiciones con alta certificabilidad; la aceleración integral depende de la geometría y puede desaparecer.**

## 10. Comparador BIRCH y coste de selección

Se registraron 8.820 intentos de umbral (1.470 grupos dataset–método BIRCH–semilla × seis umbrales). En los grupos factibles se seleccionó el primer umbral de la rejilla que cumplía los límites configurados, sin usar etiquetas. El umbral elegido fue 0,75 para A, C, D y los grupos factibles de E; 1,00 para B. La comparación end-to-end incluye el tiempo de evaluación de la rejilla, mientras que KMeans y APMK no pagan ese mismo coste de selección. Esto debe quedar visible en tablas y leyendas.

## 11. Estadística, memoria y verificaciones abiertas

### Inferencia confirmatoria

La unidad independiente son los diez datasets del bloque confirmatorio. Las cinco semillas algorítmicas están resumidas primero por dataset. Se usó Wilcoxon pareado y corrección Holm en la familia confirmatoria. La comparación principal ARI no mostró diferencia; la temporal sí.

### Contrastes exploratorios

Una auditoría cruzada con SciPy 1.17.0 encontró diferencias exactas en 93 de 1.144 p-valores no confirmatorios respecto a los guardados por la campaña, ejecutada con SciPy 1.18.1. Los contrastes confirmatorios principales y los p-valores Holm de esa familia sí se reprodujeron. No se deben publicar conclusiones inferenciales de los bloques exploratorios hasta regenerar/comprobar esos p-valores con el entorno bloqueado SciPy 1.18.1. En esta versión del informe, los bloques B–E se interpretan descriptivamente.

### Memoria

El RSS se midió por muestreo de proceso a intervalos de 10 ms y se identificó como estimación best-effort. La resolución no es suficiente para sostener claims comparativos fiables de memoria máxima.

## 12. Conclusión

La contribución empírica más defendible de esta campaña es una caracterización reproducible del compromiso calidad–tiempo de APMK y del dominio de utilidad de su certificado adaptativo. APMK-Lloyd ratio 2 redujo el tiempo frente a KMeans con diez inicializaciones en la condición confirmatoria principal con el mismo ARI observado. Adaptive preservó exactamente su referencia Lloyd emparejada y evitó numerosas evaluaciones de distancia en escenarios geométricamente favorables. Los controles no convexos, los datasets reales y la comparación con métodos rápidos de una sola inicialización impiden generalizar ese beneficio a todos los datos o comparadores.

La publicación debe mantener esa conclusión acotada, presentar los resultados negativos y distinguir de forma sistemática calidad de partición, trabajo computacional evitado y tiempo integral.
