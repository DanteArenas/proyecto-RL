# Análisis numérico y selección (`analisis.py`)

## Funcionalidad

[analisis.py](analisis.py) analiza los resultados de políticas ya evaluadas. Calcula resúmenes, selecciona fronteras de Pareto, interpola a presupuestos comunes y guarda las políticas y pesos fijados en validación. También ofrece verificación de pareo y bootstrap para comparaciones posteriores.

```text
Resultados NPZ → resumen → Pareto por familia → interpolación → selección NPZ
```

Las funciones numéricas no dependen de una baseline específica ni dibujan. `main()` coordina la selección en validación; `plots.py` recibe los datos preparados cuando se solicita dibujar. El módulo no vuelve a muestrear respuestas, ejecutar políticas ni entrenar modelos.

## Funciones resumidas

| Función | Qué hace | Devuelve |
|---|---|---|
| `cargar_resultados(ruta)` | Carga los arreglos del NPZ sin habilitar `pickle` | Diccionario de arreglos |
| `resumir_resultados(resultados)` | Promedia preguntas y secuencias por configuración | Vectores `costos`, `desacuerdos` y `errores_gsm8k` |
| `frontera_pareto(costos, desacuerdos)` | Selecciona los puntos no dominados | Índices de los vectores recibidos, ordenados por costo |
| `interpolar_presupuesto(costos, valores, presupuesto)` | Interpola entre costos distintos consecutivos | Diccionario con `valor`, dos `indices` y dos `pesos` |
| `verificar_pareados(resultados_a, resultados_b)` | Comprueba preguntas, secuencias y procedencia | `True`, o lanza `ValueError` ante una discrepancia |
| `guardar_seleccion(seleccion, ruta)` | Valida y guarda una selección versión 1, sin sobrescribir | Ruta del nuevo NPZ |
| `cargar_seleccion(ruta)` | Carga y valida una selección guardada | Diccionario de arreglos, sin recalcular políticas ni pesos |
| `bootstrap_pareado(valores_por_pregunta, estadistico, n_replicas=2000, semilla=0)` | Remuestrea preguntas y evalúa un estadístico escalar | `estimacion`, `intervalo_95` y `replicas` |
| `main()` | Coordina el análisis de validación desde la terminal | Guarda la selección e imprime cobertura y resultados |

La función interna `_validar_seleccion` comprueba el esquema antes de guardar o recuperar una selección: versión, campos, dimensiones, familias, índices y pesos. No es una función de selección estadística.

## Resumen y frontera de Pareto

Las métricas de entrada tienen forma `[P, Q, S]`: configuraciones, preguntas y secuencias. El resumen conserva el eje de configuraciones:

```text
costos        = promedio(N)
desacuerdos   = 1 − promedio(acuerdo)
errores_gsm8k = 1 − promedio(acierto)
```

Cada pregunta tiene la misma cantidad de secuencias, por lo que todas reciben el mismo peso. No se modifica ni elimina ninguna configuración del archivo original.

Una política domina a otra si tiene costo igual o menor y desacuerdo igual o menor, con al menos una mejora estricta. La comparación es exacta, sin tolerancias adicionales. Los puntos idénticos se conservan, y el orden entre ellos es estable.

`frontera_pareto` recibe los candidatos que el llamador quiera comparar. En `main()` se aplica por separado a cada familia. Sus índices son **locales a los vectores recibidos**; el coordinador los convierte a posiciones globales del archivo de resultados antes de guardarlos.

La selección usa desacuerdo con la referencia. Al reportar error frente a GSM8K se mantienen las mismas políticas, sin seleccionar una segunda frontera según la etiqueta real.

## Interpolación y cobertura

`interpolar_presupuesto` exige vectores finitos, no vacíos y ordenados por costo. Utiliza dos puntos que encierren el presupuesto y devuelve sus pesos lineales, que suman uno. El punto interpolado representa una combinación de políticas, no necesariamente una política individual.

- Si el presupuesto coincide con un costo, devuelve ese índice dos veces con pesos `[1, 0]`.
- Si hay costos repetidos, utiliza el primer punto de ese costo, sin cambiar la elección por la métrica interpolada.
- Si el presupuesto queda fuera del rango, lanza `ValueError`: no extrapola.

El coordinador prueba los presupuestos 2, 4 y 8 por defecto. Los casos sin cobertura quedan marcados como no disponibles. Los mismos índices y pesos se usan para desacuerdo, error GSM8K y costo.

En prueba se aplicarán las políticas y pesos congelados en validación. El costo observado puede diferir del presupuesto nominal y debe reportarse; no se recalibran los pesos con prueba.

## Uso desde la terminal

Desde `~/RL/proyecto-RL`, con los resultados de `experimentos.py` disponibles:

```bash
source .venv/bin/activate
python analisis.py results/baselines_val.npz
```

La salida predeterminada deriva del nombre de entrada: `results/baselines_val_seleccion.npz`. Si ya existe, el comando se detiene para conservarla. Para guardar una nueva revisión, se elige otra ruta:

```bash
python analisis.py results/baselines_val.npz --seleccion results/seleccion_val_revision2.npz
```

| Argumento | Valor predeterminado | Función |
|---|---|---|
| `resultados` | Obligatorio | Ruta del NPZ de validación |
| `--seleccion` | Nombre de entrada con sufijo `_seleccion.npz` | Ruta nueva de selección |
| `--presupuestos` | `2 4 8` | Presupuestos positivos, finitos y distintos |
| `--graficar` | Desactivado | Delega en `plots.graficar_curvas` |
| `--carpeta-figuras` | `figuras` | Directorio de salida cuando se dibuje |

Las rutas son relativas al directorio de ejecución. `main()` rechaza resultados cuyo `conjunto` sea distinto de `val`. El bootstrap no se ejecuta automáticamente: la tabla de factores necesita resultados de DP y Q-learning que todavía no están en este flujo.

Las figuras de `plots.py` están implementadas. `--graficar` las genera después de guardar una selección nueva. Para dibujar una selección ya existente, sin recalcularla ni sobrescribirla, se ejecuta `python plots.py results/baselines_val.npz`. El detalle está en [PLOTS.md](PLOTS.md).

## Selección guardada

El NPZ versión 1 utiliza arreglos numéricos y de texto, sin objetos Python. `F` es la cantidad de familias, `B` la cantidad de presupuestos y `P` la cantidad de configuraciones originales.

| Campo | Forma o contenido |
|---|---|
| `version_formato`, `conjunto` | Versión 1 y `val` |
| `familias` | `[F]`, orden de familias en los arreglos de interpolación |
| `familia`, `parametro` | `[P]`, identidad de todas las configuraciones del archivo fuente |
| `costos`, `desacuerdos`, `errores_gsm8k` | `[P]`, resúmenes de validación |
| `frontera_indices` | Índices globales de las fronteras concatenadas |
| `frontera_offsets` | `[F + 1]`, límites de la frontera de cada familia dentro del vector anterior |
| `presupuestos` | `[B]`, presupuestos nominales seleccionados |
| `cubierto` | `[F, B]`, indica si existe cobertura |
| `indices_interpolacion` | `[F, B, 2]`, índices globales de las políticas elegidas |
| `pesos_interpolacion` | `[F, B, 2]`, pesos congelados |
| `costos_interpolados`, `desacuerdos_interpolados`, `errores_gsm8k_interpolados` | `[F, B]`, valores calculados con esas políticas y pesos |
| `indices`, `idx_original` | Preguntas de validación en el banco conservado y en el JSONL original |
| `origen_resultados`, `sha256_resultados` | Ruta absoluta y hash del NPZ fuente |
| `sha256_secuencias`, `creada_utc` | Hash de los bytes de las secuencias y fecha UTC de creación |
| `modelo`, `dataset`, `semillas` | Procedencia de las respuestas generadas |
| `semilla_division`, `semilla_muestreo`, `nmax`, `n_secuencias`, `muestras_banco`, `con_reemplazo` | Configuración del experimento |

Los casos sin cobertura tienen índices `-1`, pesos `NaN` y métricas interpoladas `NaN`; se consulta `cubierto` antes de usarlos. El vector de una frontera se recupera con `frontera_indices[frontera_offsets[f]:frontera_offsets[f+1]]`.

`cargar_seleccion` valida el esquema del archivo, pero no abre automáticamente el NPZ fuente para contrastar su hash. Antes de aplicar sus índices a otro archivo deben comprobarse las identidades. Los hashes permiten verificar que se está usando exactamente el archivo de validación que originó la selección.

Los NPZ son locales y están excluidos de Git. La selección no sustituye al archivo de resultados, que conserva las observaciones necesarias para el bootstrap.

## Pareo y bootstrap

Antes de comparar dos archivos se llama a `verificar_pareados`. Esta función compara `indices`, `idx_original`, las secuencias efectivas y los metadatos disponibles, además de comprobar las dimensiones de las métricas. No basta con tener la misma semilla y horizonte. Las cantidades de configuraciones pueden diferir, pero las preguntas y secuencias deben ser las mismas y estar en el mismo orden.

El bootstrap recibe valores `[configuraciones, preguntas]`, obtenidos promediando primero las secuencias de cada pregunta. Cada réplica remuestrea columnas y usa el mismo vector de preguntas para todas las políticas. La función `estadistico` debe devolver un escalar finito y usar los índices y pesos fijados previamente: **no debe volver a seleccionar la frontera ni interpolar en cada réplica**.

El intervalo percentil del 95 % representa incertidumbre condicional a la selección congelada; no incluye incertidumbre del proceso de selección. La semilla predeterminada 0 corresponde al remuestreo bootstrap, no a las semillas de generación, división o simulación.

Este ejemplo usa la selección existente para estimar la diferencia de desacuerdo `margen − ASC` a presupuesto nominal 4 en validación. Es una comparación ilustrativa entre baselines, no un resultado de H1 o H2:

```python
import hashlib
from pathlib import Path
import numpy as np
from analisis import cargar_resultados, cargar_seleccion, bootstrap_pareado

fuente = Path("results/baselines_val.npz")
resultados = cargar_resultados(fuente)
seleccion = cargar_seleccion("results/baselines_val_seleccion.npz")
assert hashlib.sha256(fuente.read_bytes()).hexdigest() == seleccion["sha256_resultados"].item()

b = int(np.flatnonzero(seleccion["presupuestos"] == 4)[0])
f_margen = int(np.flatnonzero(seleccion["familias"] == "margen")[0])
f_asc = int(np.flatnonzero(seleccion["familias"] == "asc")[0])
assert seleccion["cubierto"][f_margen, b] and seleccion["cubierto"][f_asc, b]

idx_m = seleccion["indices_interpolacion"][f_margen, b]
idx_a = seleccion["indices_interpolacion"][f_asc, b]
pesos_m = seleccion["pesos_interpolacion"][f_margen, b]
pesos_a = seleccion["pesos_interpolacion"][f_asc, b]
valores = 1 - resultados["acuerdo"].mean(axis=2)

def diferencia(muestra):
    medias = muestra.mean(axis=1)
    return float(pesos_m @ medias[idx_m] - pesos_a @ medias[idx_a])

informe = bootstrap_pareado(valores, diferencia, n_replicas=2000, semilla=0)
print("Delta de desacuerdo:", informe["estimacion"])
print("Intervalo del 95 %:", informe["intervalo_95"])
```

Como ambas familias proceden del mismo archivo, el pareo ya está dado por sus ejes compartidos. Si los métodos vienen de archivos distintos, se verifica primero con `verificar_pareados(a, b)`.

## Verificación y alcance actual

Las 16 pruebas de [tests/test_analisis.py](tests/test_analisis.py) cubren resúmenes, dominancia, empates, cobertura, interpolación, pareo, bootstrap reproducible, persistencia de selección y rechazo de selección sobre prueba:

```bash
python -m unittest discover -s tests -v
```

El análisis numérico de las baselines y sus dos curvas están disponibles. Las funciones se podrán reutilizar con resultados de otros métodos que respeten el formato, pero todavía faltan DP, Q-learning, la tabla de factores y la evaluación final en prueba. Las curvas de `plots.py` no incluyen bandas ni toman decisiones de selección; los mapas de parada y otras visualizaciones se añadirán después.
