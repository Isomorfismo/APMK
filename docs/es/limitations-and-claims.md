# Límites de interpretación y matriz de claims

## Claims respaldados

- En la condición confirmatoria principal, APMK-Lloyd ratio 2 igualó el ARI de KMeans `n_init=10` en los diez datasets emparejados y redujo el tiempo integral mediano en 2,078×. El contraste temporal fue significativo tras Holm (`p_adj=0,007812`).
- Adaptive coincidió exactamente con la partición de su referencia Lloyd emparejada en 980/980 comparaciones, con diferencia SSE cero.
- El certificado redujo fuertemente las evaluaciones de distancia en gaussianos separados y en la condición de escala a 100k puntos.
- El beneficio del certificado disminuyó con la dimensionalidad/solapamiento y fue prácticamente nulo en varios datos reales.
- Los controles `moons`/`circles` muestran que APMK no debe presentarse como un método general para geometrías no convexas.
- Ratio 2 ofrece un compromiso coste–calidad más defendible que ratio 5 en los escenarios sintéticos observados.

## Claims no respaldados

- “APMK supera siempre a KMeans”, “APMK es más rápido que todos los baselines” o “APMK gana en todos los datasets”.
- “APMK mejora ARI” en la hipótesis confirmatoria: el contraste obtuvo diez empates y `p=1,0`.
- “Se ha demostrado formalmente no inferioridad en ARI”: el indicador de criterio de no inferioridad de calidad es `False`.
- “Adaptive multiplica por 50–100× la velocidad total”: esos factores corresponden a evaluaciones de distancia, no al tiempo integral.
- “APMK usa menos memoria”: la resolución de muestreo RSS de 10 ms no soporta una comparación robusta de picos.
- “APMK sirve para cualquier geometría”: `moons` y `circles` contradicen esa generalización.
- Cualquier prueba inferencial en datos reales que trate las cinco semillas de ejecución como cinco datasets independientes.
- “BIRCH excedió 800 CF en Covertype”: la rejilla generó un solo CF almacenado y predicho para objetivo K=7; se trata de compresión excesiva en esta configuración, no de superar el límite CF.

## Precauciones de publicación

1. Presentar la comparación confirmatoria con los diez datasets como unidad independiente y distinguir empates de mejora.
2. Mantener el resultado `p=1,0` para ARI y no convertir la igualdad observada en equivalencia formal.
3. Reportar el tiempo BIRCH incluyendo su grid de umbrales, indicando esa decisión de coste.
4. Presentar controles negativos y resultados de datos reales, incluidos casos donde APMK no domina.
5. Separar reducciones de distancia del speedup end-to-end.
6. No usar RSS como argumento de eficiencia de memoria.
7. Recalcular/validar los p-valores no confirmatorios con SciPy 1.18.1 antes de incluir inferencia exploratoria en un artículo.
8. Citar la procedencia y el preprocesamiento de datos reales. Cualquier manifiesto adicional debe revisarse y sanearse antes de publicarse, eliminando campos de entorno, hardware, usuario/host, rutas y metadatos Git locales.
