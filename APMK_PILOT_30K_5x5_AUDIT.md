# APMK — auditoría del piloto 30k × 5 × 5

**Fuente:** `todos_resultados_pilot_30k_5x5.xlsx` y `Texto pegado(10).txt`
**Driver:** v1.0.3 · **Protocolo declarado:** 1.0
**Fecha del manifiesto:** 2026-11-23 01:05:34 -0600
**Entorno:** Los detalles del sistema operativo y del hardware se omiten de la publicación pública.

## 1. Integridad y cobertura

- 30 datasets independientes: 3 escenarios × 2 valores de K × 5 semillas de datos.
- N = 30,000 y d = 2 en todos los datasets.
- Cinco semillas algorítmicas: 42–46.
- 2,100 filas raw; todas con `status=ok`.
- 14 métodos: 12 principales y 2 referencias diagnósticas `APMK-LloydMatched`.
- Cinco repeticiones por método y dataset. Las repeticiones BIRCH son repeticiones temporales deterministas, no nuevas semillas estadísticas.
- Las comparaciones estadísticas utilizan una mediana por `dataset_id`; `n_pairs=5` en cada condición.
- Todos los p-values exportados están dentro de [0, 1].

La generación está balanceada y guarda los parámetros/covarianzas y la huella SHA-256 de cada dataset. Los niveles observados de separación son gamma=4.0 para los escenarios separados y gamma=1.5 para el escenario solapado.

## 2. Resultado de Adaptive

`adaptive_partition_comparison.csv` contiene 300 comparaciones. `APMK-Adaptive` y `APMK-LloydMatched` producen exactamente la misma partición en **300/300** comparaciones: ARI entre particiones = 1.0. El desplazamiento máximo de centros del control matched fue aproximadamente 1.60e-12. Frente al Lloyd convencional de scikit-learn hubo 204/300 coincidencias exactas; el ARI mínimo entre esas particiones fue 0.9939, coherente con sus criterios distintos de parada.

Las siguientes cifras resumen las medianas por condición; el factor de reducción compara el recuento de distancia instrumentado por Adaptive con la referencia aritmética `N*K*I` de LloydMatched. Los rangos se calculan sobre las cinco semillas de datos.

| Escenario | K | Ratio | Puntos certificados (mediana) | Reducción de evaluaciones (mediana; rango) | Speedup Adaptive / LloydMatched (mediana) |
|---|---:|---:|---:|---:|---:|
| Anisotrópico separado | 8 | 2 | 100.0% | 1875× (15.09–1875×) | 1.143× |
| Anisotrópico separado | 8 | 5 | 100.0% | 750× (46.37–750×) | 1.116× |
| Anisotrópico separado | 32 | 2 | 100.0% | 468.75× (73.71–468.75×) | 1.163× |
| Anisotrópico separado | 32 | 5 | 100.0% | 187.5× (187.5–187.5×) | 1.074× |
| Esférico solapado | 8 | 2 | 25.0% | 1.33× (1.30–3.99×) | 1.203× |
| Esférico solapado | 8 | 5 | 58.18% | 2.40× (1.82–5.59×) | 1.293× |
| Esférico solapado | 32 | 2 | 92.07% | 10.43× (5.27–15.47×) | 1.706× |
| Esférico solapado | 32 | 5 | 94.67% | 17.56× (7.68–23.42×) | 1.360× |
| Esférico separado | 8 | 2 | 93.17% | 12.74× (7.64–14.77×) | 1.196× |
| Esférico separado | 8 | 5 | 98.53% | 62.5× (25.23–750×) | 1.098× |
| Esférico separado | 32 | 2 | 98.52% | 59.06× (31.68–468.75×) | 1.180× |
| Esférico separado | 32 | 5 | 100.0% | 187.5× (106.76–187.5×) | 1.081× |

**Interpretación:** el certificado reduce sustancialmente las evaluaciones y Adaptive conserva la partición de LloydMatched. También se observan speedups de pared modestos a moderados frente a LloydMatched en estas mediciones. No se debe extrapolar el factor de reducción de evaluaciones al tiempo total del pipeline.

## 3. Calidad y coste — medianas por condición

ARI y segundos de pipeline; las cifras se agregan sobre las cinco medianas por dataset.

| Escenario | K | APMK-Ward r2 ARI / s | APMK-Lloyd r2 ARI / s | APMK-Adaptive r2 ARI / s | KMeans n_init10 ARI / s | MiniBatch ARI / s | BIRCH PredictCF-Ward-Lloyd ARI / s* |
|---|---:|---:|---:|---:|---:|---:|---:|
| Esférico separado | 8 | 1.000 / 0.0253 | 1.000 / 0.0280 | 1.000 / 0.0239 | 1.000 / 0.0506 | 1.000 / 0.0243 | 1.000 / 0.2328 |
| Esférico separado | 32 | 1.000 / 0.0739 | 1.000 / 0.0780 | 1.000 / 0.0740 | 1.000 / 0.1886 | 1.000 / 0.0633 | 1.000 / 0.5582 |
| Esférico solapado | 8 | 0.9393 / 0.0319 | 0.9595 / 0.0361 | 0.9593 / 0.0617 | 0.9593 / 0.0609 | 0.9595 / 0.0283 | 0.9593 / 0.2322 |
| Esférico solapado | 32 | 0.9883 / 0.0989 | 0.9913 / 0.0977 | 0.9913 / 0.1103 | 0.9911 / 0.2623 | 0.9607 / 0.0787 | 0.9910 / 0.6791 |
| Anisotrópico separado | 8 | 1.000 / 0.0431 | 1.000 / 0.0505 | 1.000 / 0.0432 | 1.000 / 0.0669 | 1.000 / 0.0379 | 1.000 / 0.2774 |
| Anisotrópico separado | 32 | 1.000 / 0.0964 | 1.000 / 0.1021 | 1.000 / 0.0958 | 1.000 / 0.2477 | 1.000 / 0.0738 | 1.000 / 0.5139 |

\* **Advertencia:** los tiempos BIRCH de este piloto solo contabilizan el primer umbral factible (0.75). v1.0.3 se detenía antes de evaluar el resto del grid, aunque el protocolo pide guardar resultados de todos los candidatos. Por ello, estos tiempos BIRCH no son comparables con los de la futura v1.0.4 y no deben usarse para afirmar una ventaja temporal frente a BIRCH. La calidad BIRCH corresponde al umbral seleccionado 0.75 y sí es un resultado descriptivo válido bajo la regla de primer umbral factible.

Lectura: todos los métodos llegan a ARI=1 en los escenarios separados. En el solapamiento, APMK-Lloyd y Adaptive son competitivos con KMeans n_init10 y BIRCH; con K=32 mejoran claramente a MiniBatch en ARI. MiniBatch continúa siendo más rápido en las seis condiciones. APMK-Lloyd ratio2 es descriptivamente más rápido que KMeans n_init10 en las seis condiciones, con speedups pareados medianos de aproximadamente 1.35×–2.66×.

## 4. Estadística

- Friedman: 24 resultados, uno por condición y métrica. 18 son calculables y 6 quedan indefinidos por empates/rangos constantes.
- Hay diferencias ómnibus significativas de ARI, SSE y Silhouette en ambos escenarios solapados; el tiempo presenta diferencias globales significativas en las seis condiciones.
- Los contrastes pareados usan cinco datasets independientes por condición. El mínimo p bilateral de Wilcoxon observado es 0.0625; ningún contraste individual queda significativo tras Holm.
- En el contraste confirmatorio esférico separado K=32, APMK-Lloyd ratio2 cumple los umbrales prácticos de no inferioridad de ARI y eficiencia temporal definidos en el script, pero el p ajustado de la familia confirmatoria es 0.25. Es evidencia piloto, no demostración de superioridad estadística.

## 5. Incidencias y acciones

1. **BIRCH:** v1.0.3 solo evaluó el multiplicador 0.75 (450 intentos, uno por método y repetición). Se necesita el grid completo `[0.75, 1.0, 1.25, 1.5, 1.75, 2.0]` y guardar los seis resultados. Corregido en el driver v1.0.4; el tiempo del grid completo se incluirá en el pipeline BIRCH.
2. **Git:** `git_commit` fue `null`. Antes de la campaña confirmatoria se debe crear un commit con las fuentes congeladas.
3. **CPU:** el manifiesto registró `cpu=unknown`. v1.0.4 añade fallback a `/proc/cpuinfo` en Linux.
4. **Cobertura:** este piloto ejecutó únicamente el bloque `main`; faltan 10D, controls, scale y datasets reales.
5. **Conclusión:** no cambiar el núcleo APMK. Completar la evaluación con el driver v1.0.4 y diez semillas de datos en el bloque principal, siguiendo el protocolo congelado.
