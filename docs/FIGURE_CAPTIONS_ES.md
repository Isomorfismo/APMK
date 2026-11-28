# Figuras — guía y pies de figura

Las figuras se exportan en PNG (300 dpi) y SVG. Las versiones SVG se recomiendan para maquetación editorial.

1. **Figura 1 — Condición confirmatoria principal.** Calidad (ARI mediano) y tiempo integral para los 14 métodos, `N=20.000`, `d=2`, `K=32`, mezcla esférica separada, diez datasets independientes. Los 14 métodos alcanzan ARI mediano 1,0; el panel temporal utiliza escala logarítmica. APMK-Lloyd ratio 2 tarda 0,0678 s frente a 0,1405 s de KMeans `n_init=10`, pero KMeans `n_init=1` y MiniBatch son más rápidos.
2. **Figura 2 — Mezcla esférica solapada, K=32.** Compromiso calidad–tiempo de los métodos seleccionados en `N=20.000`, `d=2`. El eje temporal es logarítmico. APMK-Lloyd ratio 2 es próximo a KMeans `n_init=10` en ARI y requiere menos tiempo, mientras KMeans `n_init=1` y MiniBatch son más rápidos y sacrifican ARI en esta condición.
3. **Figura 3 — Certificado adaptativo.** Panel izquierdo: factor de reducción de evaluaciones de distancia frente al Lloyd emparejado. Panel derecho: speedup mediano end-to-end (tiempo Lloyd emparejado / tiempo Adaptive). La reducción del trabajo de refinamiento puede superar 50–100× en condiciones separadas/100k, pero la ganancia de pipeline es mucho menor y depende del bloque.
4. **Figura 4 — Controles no convexos.** ARI mediano para `moons` y `circles`. Los resultados no sustentan la recuperación de geometrías arbitrarias; en `circles` el ARI es aproximadamente cero.
5. **Figura 5 — Datasets reales.** Mapa de calor de ARI mediano para métodos seleccionados en Wine, Digits, Pendigits, Letter y Covertype 100k. Son instancias fijas con cinco semillas algorítmicas, no cinco datasets independientes. Las celdas BIRCH de Covertype se muestran como no disponibles, no como ARI cero, porque ninguna candidatura de umbral fue factible.
6. **Figura 6 — Solapamiento 10D, K=32.** ARI mediano frente a tiempo integral para métodos seleccionados. Los resultados son exploratorios (cinco datasets independientes por condición).
7. **Figura 7 — Escala 100k.** ARI y tiempo integral en la prueba de 100.000 puntos, `d=2`, `K=32`, tres semillas. Todos los métodos seleccionados alcanzan ARI mediano 1,0; KMeans `n_init=1` y MiniBatch presentan menor tiempo que APMK.

**Convenciones:** ARI más alto es mejor; tiempo más bajo es mejor. Los tiempos corresponden a la tubería medida completa según el driver. La evaluación BIRCH incorpora la búsqueda de umbral configurada. Las figuras muestran medianas por condición de las medianas por dataset, según las tablas CSV.
