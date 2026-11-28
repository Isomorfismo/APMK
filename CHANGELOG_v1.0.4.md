# Changelog — APMK Final Benchmark Driver v1.0.4

## Correcciones

- BIRCH ahora evalúa todos los multiplicadores del grid en orden ascendente y registra los seis resultados por pipeline.
- La regla de selección sigue siendo label-free: se conserva el primer umbral que satisface simultáneamente `K <= n_predicted_cf`, `K <= n_stored_cf` y `n_stored_cf <= birch_max_cf`.
- Los candidatos factibles posteriores se marcan `feasible_not_selected`; no se elige el umbral por ARI, SSE ni etiquetas.
- El tiempo del grid completo se incluye en `birch_selection_seconds` y `fit_pipeline_seconds`. Las comparaciones de tiempo BIRCH de v1.0.3 no son directamente comparables con v1.0.4 porque antes se detenía la búsqueda en el primer candidato factible.
- `birch_threshold_selection.csv` incorpora `candidate_index` y `feasible`, además de conservar el estado de selección.
- Se incorporan contadores de número de candidatos, candidatos factibles e índice del candidato seleccionado en `raw_runs.csv`.
- La configuración valida que la lista de umbrales sea no vacía, estrictamente creciente y sin duplicados.

## Reproducibilidad

- El manifiesto registra también `git_dirty`.
- Nuevo flag `--require-clean-git` para exigir un commit y un árbol de trabajo limpio antes de iniciar la campaña confirmatoria.
- La detección del modelo de CPU tiene fallback a `/proc/cpuinfo` en Linux.

## Compatibilidad

- Protocolo: `1.0` (sin cambio de hipótesis ni métodos).
- Driver: `1.0.4`.
- No reanudar campañas iniciadas con v1.0.3 o anteriores; usar un directorio de salida nuevo.
- No modifica `apmk_step1.py` ni `apmk_step10.py`.
