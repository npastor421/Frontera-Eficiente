# WALKTHROUGH — Frontera Eficiente

## Sesión: 2026-12-29 — Corrección de `ModuleNotFoundError: sklearn` y Auditoría Profunda de Integridad

### 1. Estado General del Proyecto
- **Estado:** Operativo y verificado (**232 passed, 1 skipped** en `pytest`; arranque real verificado de `streamlit run app.py` con `/_stcore/health` -> `200 ok`).
- **Contexto:** `app.py` fallaba al importar `sklearn.covariance.LedoitWolf` en Python 3.13 sin `scikit-learn`. Se resolvió con import opcional + fallback analítico puro en NumPy y se realizó una auditoría integral en 2 rondas sobre el motor cuantitativo, parsers, UI Streamlit y exportación Excel de 10 hojas.

### 2. Detalle Técnico de Avances y Correcciones

#### Backend / Modelado Matemático, Métricas y Datos
- **`src/models/covariance.py`:** Import opcional de `sklearn.covariance.LedoitWolf` + implementación analítica pura en NumPy `_ledoit_wolf_diagonal_numpy()` (Ledoit & Wolf 2004, Teorema 3.3, invariante a escala). Se ajustó el umbral anti-ruido de punto flotante (`1e-11 * x_abs_max`) para rechazar ruido ULP de `pct_change()` en series `CASH` y se agregó rechazo explícito de valores no finitos (`Inf`).
- **`src/analytics/risk_metrics.py`:** Alineación temporal por índice de `port_returns` y `benchmark_returns` para Alfa de Jensen y `R²`, guarda ante varianza nula y corrección ante series con índices disjuntos de distinta longitud (evita `ValueError` en `np.corrcoef`).
- **`src/data/loader.py`:** Parámetro opcional `filename=` en `parse_manual_data`/`load_manual_file`, ordenamiento insensible a mayúsculas en `fetch_asset_data`, detección de strings compatible con `pandas 3.0` (`StringDtype`) y `pivot_table(..., aggfunc="first")` para formato Long/Tidy con duplicados.
- **`src/data/broker_parser.py`:** Eliminación de UTF-8 BOM, soporte `pandas 3.0` (`is_string_dtype`) en fallback de columna ticker, soporte de pesos decimales (`sum_w > 1e-6`, antes descartados cuando `sum_w == 1.0`) y ajuste de redondeo sobre el activo de mayor peso.
- **`src/simulation/trajectory_monte_carlo.py`:** Validación explícita de coincidencia entre `historical_returns.shape[1]` y `len(weights)` en modo `bootstrap`.

#### Frontend (`app.py`, `src/auth/google_auth.py`) y Dependencias (`requirements.txt`)
- **Robustez de Matriz y Pesos (`app.py`):**
  - Consolidación de tickers duplicados sumando ponderaciones (evita crash `TypeError` en `psd_cov_df.loc[t, t]`) y deduplicación de columnas en carga manual.
  - Nuevo helper `_rebalance_rounded_pcts()` usado en normalización, 1/N, Máx Sharpe, GMV, eliminación y carga manual: garantiza suma exacta `100.00%` incluso con `N >= 11` (ej. 23 activos) sin generar pesos negativos (`-0.01%`) en activos con `0%`.
  - Límites dinámicos de `num_assets_selector` (`min_value=1` si `N=1`, `max_value=max(50, N)`), límites de `NumberColumn` alineados a `allow_short`, y guarda `min_weight_pct > max_weight_pct`.
  - Validación de rango temporal (`start_date < end_date` y `len(daily_returns_df) >= 5`) + preservación de `CASH` libre de riesgo en fallback sintético.
- **Estado y Flujos de UI (`app.py`, `src/auth/google_auth.py`):**
  - Carga Manual con firma SHA-256, reseteo al cambiar de fuente y re-sincronización ante presets; corrección de bucle infinito de `st.rerun()` en importación de Backup JSON (`last_imported_json_sig`).
  - Corrección de Monte Carlo `bootstrap` (`port_daily_returns_df.values`), paso de `benchmark_returns` a CAPM, homogeneización de `"Días Recuperación"` (sin `ArrowTypeError`), desambiguación de nombres y `CASH` en Tab 8, y migración `use_container_width=True` -> `width="stretch"`.
- **`requirements.txt`:** Se actualizó el piso mínimo de Streamlit a `streamlit>=1.50.0` (acorde a `ButtonColumn` y `width="stretch"`).

#### Exportación Excel (`src/export/exporter.py` y `app.py`)
- Escala `$10,000 USD` unificada en `Evolución Histórica`, descripción exacta de `ledoit_wolf_diag`, fórmulas `=SUM()` y `0.00%` correctas en `Ponderaciones`.
- Corrección de formatos y tipos en las 10 hojas: conos Monte Carlo (`Percentil 5%..95%`) en `$#,##0.00` (antes `0.00%`), `Rendimiento Acumulado Total` y `Máx Drawdown` en `0.00%`, `Días de Recuperación de Drawdown` en `#,##0` (antes `0.00%`), Columna 1 numérica (`Volatilidad de Markowitz`, `Paso de Simulación`) guardada como número real en lugar de texto, formatos homogéneos en `Diversificación Real` y `Comparador Multi-Portafolio`, etiquetas en español (`benchmark_ticker`/`peak_date`/`valley_date`) y manejo seguro de `Inf` como `"∞"`.

### 3. Archivos Creados y Modificados

| Archivo | Acción | Propósito |
|---|---|---|
| `src/models/covariance.py` | Modificado | Import opcional de `sklearn`, fallback NumPy Ledoit-Wolf (2004), guarda ULP y no-finitos |
| `src/analytics/risk_metrics.py` | Modificado | Alineación temporal de benchmark, varianza cero y seguridad ante índices disjuntos |
| `src/data/loader.py` | Modificado | `filename=`, matching case-insensitive, pandas 3 `StringDtype` y `pivot_table` |
| `src/data/broker_parser.py` | Modificado | Sin BOM, fallback pandas 3 `StringDtype`, pesos decimales y ancla de redondeo |
| `src/simulation/trajectory_monte_carlo.py` | Modificado | Validación de dimensiones en Block Bootstrap |
| `src/export/exporter.py` | Modificado | Fórmulas `=SUM()`, tipos numéricos Col 1, manejo `Inf` y formatos exactos en las 10 hojas |
| `src/auth/google_auth.py` | Modificado | Migración `use_container_width=True` -> `width="stretch"` |
| `app.py` | Modificado | Integridad E2E: duplicados, límites, fechas, redondeo, carga manual, JSON, CAPM, bootstrap y UI |
| `requirements.txt` | Modificado | Actualización de piso mínimo a `streamlit>=1.50.0` |
| `tests/tier3_integration/test_app_integrity_regressions.py` | Creado | 15 pruebas de regresión e integración (incluyendo 2 suites `AppTest` E2E y auditoría Excel) |
| `WALKTHROUGH.md` | Creado | Bitácora de continuidad multi-dispositivo |

### 4. Resultados de Pruebas Ejecutadas
- `python -m pytest --tb=short`: **232 passed, 1 skipped** en ~97 s (exit code `0`; el único `skipped` es `test_ledoit_wolf_diagonal_matches_sklearn_if_installed` porque `scikit-learn` no está instalado localmente).
- Arranque real: `python -m streamlit run app.py --server.headless=true --server.port=8521` -> `/_stcore/health` respondió `200 ok`.

### 5. Próximos Pasos / Cómo Retomar en Otra PC
1. Ejecutar `git pull`.
2. (Opcional) Ejecutar `pip install -r requirements.txt` para instalar también `scikit-learn>=1.3.0` y ejecutar el test de equivalencia directa contra `sklearn.covariance.LedoitWolf`.
3. Ejecutar `python -m pytest` y lanzar la app con `iniciar_app.bat` o `python -m streamlit run app.py`.
4. Verificación manual sugerida en navegador: probar carga de CSV/XLSX manual, botón de papelera `ButtonColumn` y abrir el `.xlsx` descargado en Excel/LibreOffice para confirmar visualmente las 10 hojas.
