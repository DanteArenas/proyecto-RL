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
| `evaluar_dp(banco, indices, estados, lambdas=LAMBDAS_DP, campos=CAMPOS_BASE, n_secuencias_train=200)` | Estima una vez el modelo en entrenamiento y evalúa cada costo en validación | Registros con métricas, cobertura, valores predichos y políticas recuperables |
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

## Evaluación de DP

Con las baselines ya guardadas, se ejecuta:

```bash
python experimentos.py --metodo dp
```

El flujo carga las secuencias de `results/baselines_val.npz`, verifica su correspondencia con el banco y la configuración, y reconstruye sus trayectorias. No vuelve a evaluar las baselines. Estima el modelo una sola vez usando 200 secuencias por pregunta de entrenamiento y `SEMILLAS["train_dp"]`, y resuelve los 20 costos de `LAMBDAS_DP = np.logspace(-4, 0, 20)`.

Los resultados se guardan aparte en `results/dp_val.npz`, en el mismo formato de métricas y procedencia. Se comprueba el pareo con las baselines. La salida DP no puede tener la misma ruta que el archivo de baselines.

Opciones adicionales: `--baselines RUTA` elige el archivo de secuencias compartidas, `--n-secuencias-train` controla la cantidad de secuencias de estimación y `--estado-dp n3` utiliza la representación ampliada, con salida predeterminada `results/dp_n3_val.npz`. `--n-secuencias` debe coincidir con la cantidad guardada en las baselines. Sin `--metodo dp`, el comando conserva el flujo original de baselines.

El NPZ de DP añade estos campos; `S_modelo` es la cantidad de estados visitados en entrenamiento y `D` la dimensión de su representación:

| Campo | Forma y significado |
|---|---|
| `sin_datos` | `[P, Q, S]`, respaldo por falta de datos en la parada efectiva; excluye estados posteriores y cierres obligatorios |
| `valor_inicial` | `[P]`, retorno predicho desde n=0, distinto del retorno observado en validación |
| `campos_estado` | `[P, D]`, representación utilizada |
| `estados_modelo` | `[P, S_modelo, D]`, claves de las tablas |
| `acciones_modelo` | `[P, S_modelo]`, True=parar, False=continuar |
| `valores_modelo` | `[P, S_modelo]`, valores calculados por la DP |
| `indices_train` | `[P, preguntas_train]`, preguntas que estimaron el modelo |
| `n_secuencias_train`, `semilla_modelo` | `[P]`, configuración de estimación |

Cada `parametro` de DP representa lambda. Las claves y acciones guardadas permiten reconstruir una solución para `politica_dp` sin volver a estimar el modelo. Los casos sin datos de entrenamiento siguen aplicando el respaldo fijado en esa función. Se guardan todos los costos, sin filtrar por desempeño ni seleccionar políticas con prueba.

La evaluación base comprobada cubre aproximadamente 1,15 a 10,77 muestras promedio en validación. Esto no obliga a la DP a usar 16 muestras: con costo bajo puede preferir parar antes. La comparación conjunta con las baselines y el diagnóstico de brecha base ya están ejecutados; sigue pendiente la ejecución de la ablación n3.

El diagnóstico se reproduce con `python diagnostico_dp.py`. Recupera las políticas base guardadas y las evalúa sobre 50 secuencias nuevas por pregunta de entrenamiento, con `SEMILLAS["train_eval"] = 4`. No reestima el modelo ni evalúa prueba. Guarda `results/dp_brecha_train.npz` y su CSV, sin sobrescribirlos. La tabla contiene el valor inicial predicho, el retorno observado medio `2*acuerdo - 1 - lambda*N`, la brecha definida como **predicho − observado** y la fracción de paradas por falta de datos, medida en `N-1`. El NPZ también conserva las secuencias, métricas, índices y procedencia para auditar el cálculo.

## Alcance actual

El archivo de resultados es local y queda excluido de Git por `.gitignore`. Se regenera ejecutando el coordinador; para reproducir las secuencias se necesita el mismo banco, los índices, la semilla y los parámetros de muestreo.

El resumen, las fronteras de Pareto, el bootstrap y la interpolación están implementados en `analisis.py`. Su `main()` analiza validación y guarda las políticas, fronteras, pares de interpolación y pesos antes de abrir prueba:

```bash
python analisis.py results/baselines_val.npz
```

La selección se guarda por defecto en `results/baselines_val_seleccion.npz`. El nombre se deriva del archivo de entrada; se puede elegir otra ruta con `--seleccion`. Un archivo de selección existente no se sobrescribe. Los presupuestos sin cobertura se marcan como no disponibles, sin extrapolar. Los costos repetidos utilizan la primera política de ese costo en el orden de la frontera. Los índices y pesos fijados por desacuerdo se reutilizan para la métrica frente a GSM8K.

La selección utiliza un NPZ sin objetos Python. Guarda las identidades de todas las políticas, un vector `frontera_indices` concatenado y `frontera_offsets` para identificar la frontera de cada familia. `indices_interpolacion` y `pesos_interpolacion` tienen forma `[familias, presupuestos, 2]` y usan índices globales del archivo fuente; `cubierto` indica cuáles son válidos. Los casos sin cobertura llevan índices `-1` y pesos `NaN`. Incluye además los resúmenes, las métricas interpoladas, los índices de preguntas, metadatos, la fecha UTC y hashes SHA-256 del archivo fuente y de las secuencias. `cargar_seleccion()` recupera esa información sin recalcular la selección.

Las comparaciones entre archivos utilizan `verificar_pareados()` antes de calcular diferencias. El bootstrap recibe valores por pregunta y una función de estadístico escalar, manteniendo fijos políticas, fronteras y pesos; no remuestrea las secuencias como preguntas independientes. La tabla de factores aún está pendiente: requiere completar los diagnósticos, la ablación y Q-learning.

Las dos curvas de `plots.py` están implementadas. Para redibujar la selección guardada se ejecuta `python plots.py results/baselines_val.npz`; no se vuelve a seleccionar ninguna política. La opción `--graficar` de `analisis.py` también permite dibujar después de crear una selección nueva. Las curvas no llevan bandas; los intervalos se reportarán en la tabla de factores. El uso está documentado en [PLOTS.md](PLOTS.md). Este coordinador tampoco evalúa prueba.

Las pruebas del análisis se ejecutan con:

```bash
python -m unittest discover -s tests -v
```
