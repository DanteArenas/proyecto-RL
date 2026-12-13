# Evaluación en prueba (`evaluar_prueba.py`)

## Funcionalidad

[evaluar_prueba.py](evaluar_prueba.py) ejecuta en las preguntas de prueba todas las configuraciones guardadas de SC fijo, margen, ASC, DP base y DP con n3. Recupera las políticas de validación y genera un único conjunto de secuencias compartido entre todas las familias.

```text
Verificar selecciones y fuentes congeladas → cargar banco e idx_test
→ generar secuencias comunes → ejecutar configuraciones guardadas
→ verificar pareo e integridad → guardar resultados y manifiestos
```

Esta etapa guarda resultados por configuración. La aplicación de los índices y pesos congelados a presupuestos de 2, 4 y 8, junto con las comparaciones H1/H2, corresponde a [analizar_prueba.py](analizar_prueba.py). Aquí no se vuelve a elegir la frontera, interpolar, estimar modelos, resolver la DP ni generar gráficos.

## Funciones resumidas

| Función | Qué hace | Devuelve |
|---|---|---|
| `huella(ruta)` | Calcula SHA-256 de los bytes del archivo | Cadena con el hash |
| `verificar_congelacion(carpeta=Path("results"))` | Contrasta las selecciones con los hashes registrados en H1/H2 de validación y comprueba sus fuentes | Diccionarios de resultados de validación y manifiesto de entradas |
| `evaluar_guardadas(banco, indices, estados, fuente)` | Ejecuta todas las configuraciones de una fuente, respetando su orden | Familias, parámetros y matrices de resultados |
| `main()` | Coordina verificaciones, simulación común y escritura exclusiva de archivos nuevos | Imprime cantidad de preguntas, configuraciones, rangos de costos y estado del pareo |

## Verificación antes de abrir prueba

El script requiere estas entradas dentro de la carpeta de validación:

| Grupo | Resultados y políticas | Selección congelada |
|---|---|---|
| SC, margen y ASC | `baselines_val.npz` | `baselines_val_seleccion.npz` |
| DP base | `dp_val.npz` | `dp_val_seleccion.npz` |
| DP con n3 | `dp_n3_val.npz` | `dp_n3_val_seleccion.npz` |

También requiere `h1_val.npz` y `h2_val.npz`: contienen los hashes de las selecciones utilizadas en esas comparaciones. La selección de las baselines se contrasta con H1; la de la DP base, con H1 y H2; y la de n3, con H2.

Para cada grupo se verifica que estén todas sus familias, que la fuente sea de validación y que su hash coincida con el guardado en la selección. Se comprueba además la identidad de familias, parámetros y preguntas entre fuente y selección. Si falta un archivo o cambia una referencia, el flujo se detiene antes de cargar el banco.

Superada esta barrera, se registra `preflight.json`. Después de cargar el banco se contrastan modelo, dataset, semillas, semilla de división, horizonte y cantidad de respuestas por pregunta. Para las DP también se comprueba que sus índices de entrenamiento coincidan con `idx_train`. Las preguntas de prueba deben ser disjuntas de entrenamiento y validación.

## Secuencias y ejecución

La configuración de prueba está fijada en el script:

- Preguntas: `idx_test` del banco.
- Secuencias: 100 por pregunta, de largo 16.
- Muestreo: con reemplazo desde las respuestas del banco.
- Semilla: `SEMILLAS["test"] = 2`.

Con el banco actual son **263 preguntas × 100 secuencias = 26.300 secuencias**, compartidas por todas las configuraciones. Son sorteos de respuestas ya disponibles, sin nuevas consultas a un LLM.

Las trayectorias se calculan una sola vez. Para las baselines se recupera el parámetro de cada configuración guardada. Para las DP se reconstruye la tabla de acciones a partir de `campos_estado`, `estados_modelo` y `acciones_modelo` del NPZ de validación, sin volver a entrenar ni resolver.

Se ejecutan 16 configuraciones de SC, 16 de margen, 71 de ASC y 20 por cada DP: **143 configuraciones** en total. No se restringe la ejecución a los puntos de las fronteras; las mezclas congeladas se aplican en la etapa posterior.

El evaluador común registra:

- `N`: muestras consumidas, incluidas las inválidas.
- `acuerdo`: coincidencia de la respuesta final con la referencia del banco.
- `acierto`: coincidencia con la respuesta correcta de GSM8K según el criterio del banco.
- `sin_datos`: si la parada efectiva utilizó el respaldo de la DP por falta de datos, consultado en `N − 1`. Para las baselines es siempre falso.

El desacuerdo se obtiene como `1 − acuerdo`. La referencia y la respuesta correcta son criterios distintos; véase [DATA.md](DATA.md).

## Uso

Desde `~/RL/proyecto-RL`, con el entorno activado y las entradas disponibles:

```bash
source .venv/bin/activate
python evaluar_prueba.py --help
python evaluar_prueba.py
```

| Opción | Valor predeterminado | Función |
|---|---|---|
| `--banco` | `bank.npz` | Banco con respuestas, referencias y particiones |
| `--validacion` | `results` | Carpeta con fuentes, selecciones e informes H1/H2 de validación |
| `--salida-dir` | `results/prueba` | Directorio nuevo para resultados y manifiestos |

Las rutas son relativas al directorio de ejecución. **El directorio de salida no debe existir**, incluso si está vacío. El script utiliza creación exclusiva para evitar sobrescribir una evaluación anterior. Si una ejecución se interrumpe después de crear la carpeta, puede dejar archivos parciales; `finalizacion.json` se escribe únicamente al completar las comprobaciones finales.

La evaluación actual ya está guardada en `results/prueba/`. Para inspeccionarla se cargan esos archivos; no hace falta ejecutar nuevamente las políticas.

## Archivos generados

| Archivo | Contenido |
|---|---|
| `preflight.json` | Fecha UTC, rutas y hashes de las entradas verificadas, semilla y configuración de muestreo |
| `baselines_test.npz` | Resultados de las 103 configuraciones de SC, margen y ASC |
| `dp_test.npz` | Resultados de las 20 políticas de la DP base |
| `dp_n3_test.npz` | Resultados de las 20 políticas de la DP con n3 |
| `finalizacion.json` | Fecha UTC de finalización, confirmación del pareo y hashes de los tres NPZ generados |

En cada NPZ, `P` es el número de configuraciones del grupo, `Q` el número de preguntas, `S` las secuencias por pregunta y `T` el horizonte.

| Campo | Forma o contenido |
|---|---|
| `familia`, `parametro` | `[P]`, identidad y orden original de las configuraciones |
| `N`, `acuerdo`, `acierto`, `sin_datos` | `[P, Q, S]`, resultados por ejecución |
| `indices`, `idx_original` | `[Q]`, posiciones en el banco y en el archivo original |
| `secuencias` | `[Q, S, T]`, IDs de respuestas muestreadas |
| `conjunto` | `test` |
| `n_secuencias`, `nmax`, `semilla_muestreo`, `con_reemplazo` | 100, 16, 2 y verdadero |
| `muestras_banco`, `banco_sha256` | Cantidad de respuestas por pregunta y hash del banco |
| `modelo`, `dataset`, `semillas`, `semilla_division` | Procedencia del banco |
| `<grupo>_val_ruta`, `<grupo>_val_sha256` | Ruta absoluta y hash de la fuente de validación |
| `<grupo>_seleccion_ruta`, `<grupo>_seleccion_sha256` | Ruta absoluta y hash de la selección congelada |

`<grupo>` es `baselines`, `dp` o `dp_n3`, según el archivo. Las matrices de resultados actuales tienen forma `[103, 263, 100]` para baselines y `[20, 263, 100]` para cada DP. Las secuencias tienen forma `[263, 100, 16]` en los tres archivos.

El pareo se verifica con `verificar_pareados` de [analisis.py](analisis.py). Al finalizar también se comprueba que el banco y todas las entradas registradas conserven sus hashes.

## Inspección de resultados existentes

Este ejemplo carga los archivos guardados y comprueba el pareo sin ejecutar políticas:

```python
from analisis import cargar_resultados, verificar_pareados

baselines = cargar_resultados("results/prueba/baselines_test.npz")
dp = cargar_resultados("results/prueba/dp_test.npz")
dp_n3 = cargar_resultados("results/prueba/dp_n3_test.npz")
verificar_pareados(baselines, dp)
verificar_pareados(baselines, dp_n3)
print("Secuencias comunes:", baselines["secuencias"].shape)
print("Resultados DP:", dp["N"].shape)
```

## Verificación

[tests/test_evaluar_prueba.py](tests/test_evaluar_prueba.py) comprueba las barreras ante selecciones faltantes o modificadas y directorios existentes, además de la recuperación y ejecución de políticas guardadas.

```bash
python -m unittest discover -s tests -p test_evaluar_prueba.py -v
```
