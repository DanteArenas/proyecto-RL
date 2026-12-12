# Coordinación de experimentos (`experimentos.py`)

## Funcionalidad

[experimentos.py](experimentos.py) conecta la preparación, evaluación y guardado de las baselines. Usa el banco de [data.py](data.py), el simulador de [sim.py](sim.py) y las políticas de [baselines.py](baselines.py).

```text
bank.npz → secuencias de validación → trayectorias compartidas
         → evaluación de 103 configuraciones → results/baselines_val.npz
```

El flujo utiliza exclusivamente las preguntas de validación. No entrena políticas ni evalúa prueba. Todas las configuraciones reciben las mismas secuencias y trayectorias para que las comparaciones sean pareadas.

## Funciones resumidas

| Función | Qué hace | Devuelve |
|---|---|---|
| `preparar_validacion(banco, n_secuencias=100)` | Copia `idx_val`, genera secuencias con reemplazo y precalcula sus estados | Tupla `(indices, secuencias, estados)` |
| `evaluar_baselines(banco, indices, estados)` | Recorre las grillas de SC, margen y ASC, llamando al evaluador común | Lista de 103 registros con familia, parámetro y métricas completas |
| `guardar_resultados(banco, indices, secuencias, resultados, ruta="results/baselines_val.npz")` | Guarda resultados, secuencias y metadatos en un NPZ comprimido | Ruta del archivo creado |
| `main()` | Lee los argumentos y ejecuta las tres etapas anteriores, después de cargar el banco | No devuelve resultados; informa el progreso en la terminal |

## Preparación y evaluación

`preparar_validacion` utiliza `SEMILLAS["val"] = 1`, definida en `sim.py`, y `NMAX = 16`, definido en `baselines.py`. La copia de los índices evita modificar accidentalmente la división del banco.

Con los valores del experimento:

| Objeto | Forma | Contenido |
|---|---|---|
| `indices` | `[263]` | Índices de validación dentro del banco conservado |
| `secuencias` | `[263, 100, 16]` | IDs de respuestas muestreadas; `-1` indica inválida |
| `estados` | `[263, 100, 16, 6]` | Observaciones en el orden de `sim.CAMPOS` |

La fila `q` de cada objeto corresponde a la pregunta `indices[q]`. Se conservan las inválidas y se aplica el desempate definido en `sim.py`.

`evaluar_baselines` recorre las configuraciones en este orden:

| Familia guardada | Grilla | Cantidad |
|---|---|---:|
| `sc` | `PRESUPUESTOS_SC`: 1…16 | 16 |
| `margen` | `MARGENES`: 1…16 | 16 |
| `asc` | `UMBRALES_ASC`: valores de confianza alcanzables, ordenados de menor a mayor | 71 |

Para cada configuración, la política genera una máscara y `sim.evaluar` obtiene `N`, `acuerdo` y `acierto`. Cada registro de la lista tiene esas tres claves, además de `familia` y `parametro`. Cada métrica tiene forma `[263, 100]`.

Se conservan todas las configuraciones, incluidas las equivalentes o dominadas. No se calculan promedios ni se selecciona la frontera de Pareto durante esta etapa. El horizonte de los estados debe coincidir con el de las grillas.

## Uso

Desde `~/RL/proyecto-RL`, con `bank.npz` disponible:

```bash
source .venv/bin/activate
python experimentos.py
```

La ejecución termina mostrando:

```text
Guardadas 103 configuraciones en results/baselines_val.npz
```

Opciones disponibles:

| Opción | Valor predeterminado | Función |
|---|---|---|
| `--banco` | `bank.npz` | Banco de entrada |
| `--salida` | `results/baselines_val.npz` | Archivo de resultados; debe terminar en `.npz` |
| `--n-secuencias` | `100` | Cantidad positiva de secuencias por pregunta |

Las rutas son relativas al directorio desde el que se ejecuta el comando. La carpeta de salida se crea si no existe y un archivo existente en esa ruta se reemplaza.

Para una comprobación rápida con menos secuencias y una salida separada:

```bash
python experimentos.py --n-secuencias 2 --salida results/baselines_val_rapido.npz
```

Esa comprobación no reemplaza el experimento con 100 secuencias. La interfaz no ofrece un conjunto de prueba: cambiar `--banco` o el nombre de salida no cambia la selección de `idx_val`.

## Archivo de resultados

El guardado apila las métricas sin promediarlas. `P` es la cantidad de configuraciones, `Q` la cantidad de preguntas de validación, `S` las secuencias por pregunta y `T` el horizonte.

| Campo | Forma | Contenido |
|---|---|---|
| `familia` | `[P]` | `sc`, `margen` o `asc` |
| `parametro` | `[P]` | Vector `float64`; presupuesto y margen representan enteros, ASC representa confianza |
| `N` | `[P, Q, S]` | Muestras utilizadas |
| `acuerdo` | `[P, Q, S]` | Coincidencia de la líder con la referencia del banco |
| `acierto` | `[P, Q, S]` | Acierto de la líder frente a GSM8K |
| `indices` | `[Q]` | Índices dentro del banco conservado |
| `idx_original` | `[Q]` | Índices de esas preguntas en el JSONL original |
| `secuencias` | `[Q, S, T]` | IDs de respuestas compartidas, no posiciones del banco |
| `conjunto` | Escalar | `val` |
| `modelo`, `dataset` | Escalares | Procedencia de los datos |
| `semillas` | Vector | Semillas de generación del banco |
| `semilla_division` | Escalar | Semilla usada para dividir las preguntas |
| `semilla_muestreo` | Escalar | Semilla de validación, actualmente 1 |
| `nmax`, `n_secuencias` | Escalares | Horizonte y cantidad de secuencias por pregunta |
| `muestras_banco` | Escalar | Cantidad de respuestas por pregunta en el banco, actualmente 64 |
| `con_reemplazo` | Escalar booleano | `True` |

Las métricas tienen forma **`[103, 263, 100]`** en el experimento completo. Los datos se guardan como arreglos numéricos y de texto, sin objetos Python ni necesidad de `pickle`. Las trayectorias no se guardan: pueden reconstruirse con `sim.trayectorias(secuencias)`.

Para inspeccionar el archivo sin volver a ejecutar las políticas:

```python
import numpy as np

with np.load("results/baselines_val.npz", allow_pickle=False) as resultados:
    print("Forma de las métricas:", resultados["N"].shape)
    print("Primera configuración:", resultados["familia"][0],
          resultados["parametro"][0])
    print("Costo medio:", resultados["N"][0].mean())
    print("Desacuerdo:", 1 - resultados["acuerdo"][0].mean())
    print("Accuracy GSM8K:", resultados["acierto"][0].mean())
```

El primer eje identifica la misma configuración en `familia`, `parametro` y las tres métricas. Conservar las observaciones por pregunta y secuencia permite hacer bootstrap pareado después sin repetir el experimento.

## Alcance actual

El archivo de resultados es local y queda excluido de Git por `.gitignore`. Se regenera ejecutando el coordinador; para reproducir las secuencias se necesita el mismo banco, los índices, la semilla y los parámetros de muestreo.

El resumen, las fronteras de Pareto, el bootstrap y la interpolación corresponden a `analisis.py`; su `main()` coordinará el análisis de validación, guardará la selección y delegará el dibujo a `plots.py`. Los esqueletos de ambos módulos ya están creados, pero el análisis numérico y las figuras todavía están pendientes. La selección conservará las políticas, los pares de interpolación y sus pesos antes de abrir prueba. Las comparaciones entre archivos verificarán su pareo y el bootstrap mantendrá fija la selección. Las curvas se dibujarán sin bandas; los intervalos irán en la tabla de factores. DP, Q-learning y la evaluación final en prueba aún no forman parte de este coordinador.
