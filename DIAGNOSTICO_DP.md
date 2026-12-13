# Diagnóstico de brecha (`diagnostico_dp.py`)

## Funcionalidad

[diagnostico_dp.py](diagnostico_dp.py) comprueba cuánto se aproxima el valor inicial predicho por el modelo agregado al retorno observado de su política en el simulador.

```text
Políticas DP guardadas + banco de entrenamiento
→ secuencias nuevas, semilla 4 → ejecución de políticas → tabla por lambda
```

No vuelve a estimar el modelo ni a resolver la DP. Recupera las acciones y valores existentes de `results/dp_val.npz`. Usa exclusivamente `idx_train`; no evalúa prueba ni modifica las selecciones congeladas.

## Funciones resumidas

| Función | Qué hace | Devuelve |
|---|---|---|
| `diagnosticar_brecha(banco, politicas, n_secuencias=50)` | Ejecuta las políticas base guardadas sobre nuevas secuencias de entrenamiento | Diccionario con tabla, observaciones y configuración |
| `main()` | Carga entradas, ejecuta el diagnóstico y guarda NPZ y CSV con procedencia | Imprime la tabla y las rutas de salida |

El diagnóstico acepta únicamente la familia `dp` con estado `(n1, n2, n)`. Rechaza la representación n3, preguntas de entrenamiento distintas o una semilla de diagnóstico igual a la de estimación. Comprueba los metadatos del banco y que el valor inicial coincida con la tabla de valores guardada.

## Secuencias y ejecución

Se generan, por defecto, 50 secuencias por pregunta de entrenamiento, de largo 16 y con reemplazo. Se usa `SEMILLAS["train_eval"] = 4`, diferente de `SEMILLAS["train_dp"] = 3`.

Son nuevos sorteos desde los mismos bancos de entrenamiento, no nuevas preguntas ni respuestas generadas por un LLM. Todas las políticas reciben las mismas secuencias nuevas para que sus resultados sean comparables.

Con los datos actuales son **790 preguntas × 50 secuencias = 39.500 ejecuciones por política**. Se precalculan las trayectorias una vez. Luego se recupera la tabla de acciones de cada lambda y se llama al evaluador común.

## Métricas y signo de la brecha

Para cada costo se calcula:

```text
predicho = V(0, 0, 0), recuperado de la solución guardada
observado = promedio(2 · acuerdo − 1 − lambda · N)
brecha = predicho − observado
```

El acuerdo es con la referencia del banco, no con la respuesta correcta de GSM8K. El retorno observado cobra todas las muestras, incluida la primera y las inválidas. Si se llega al horizonte sin líder, `acuerdo=False` y la recompensa terminal es `−1`.

- Brecha positiva: el modelo sobreestima el retorno.
- Brecha negativa: el modelo lo subestima.
- La brecha se expresa en unidades de retorno, no en puntos porcentuales de accuracy.

La cobertura se reporta como la **fracción de ejecuciones cuya parada efectiva usó respaldo por falta de datos**. Se consulta `sin_datos` en `N-1` en cada ejecución. No cuenta estados posteriores a la parada, ausencia de votos que obliga a continuar ni cierres obligatorios al horizonte.

## Uso

Desde `~/RL/proyecto-RL`, con el banco y las políticas base disponibles:

```bash
source .venv/bin/activate
python diagnostico_dp.py
```

| Opción | Valor predeterminado | Función |
|---|---|---|
| `--banco` | `bank.npz` | Banco original para muestrear entrenamiento |
| `--politicas` | `results/dp_val.npz` | Tablas de acciones y valores de la DP base |
| `--n-secuencias` | `50` | Cantidad positiva de secuencias nuevas por pregunta |
| `--salida` | `results/dp_brecha_train.npz` | Archivo nuevo del diagnóstico; determina también el nombre del CSV |

Las rutas son relativas al directorio de ejecución. Se crea la carpeta de salida si falta. **No se sobrescriben ni el NPZ ni el CSV existentes.** Para una nueva ejecución se elige otra ruta, conservando los resultados anteriores:

```bash
python diagnostico_dp.py --salida results/dp_brecha_train_revision2.npz
```

La semilla es la constante `SEMILLAS["train_eval"]`; no se modifica a partir de los resultados. La CLI registra rutas y hashes SHA-256 del banco y de las políticas, y comprueba que las fuentes no cambien durante la ejecución.

## Archivos generados

El CSV contiene una fila por lambda con las columnas `lambda`, `predicho`, `observado`, `brecha` y `cobertura_sin_datos`. La cobertura se guarda como proporción entre 0 y 1, aunque en la terminal se muestra como porcentaje.

El NPZ conserva la tabla y los datos para auditarla. `P` es la cantidad de políticas, `Q` la cantidad de preguntas de entrenamiento, `S` las secuencias por pregunta y `T` el horizonte.

| Campo | Forma o contenido |
|---|---|
| `lambda`, `predicho`, `observado`, `brecha` | `[P]`, tabla de retornos |
| `cobertura_sin_datos`, `paradas_sin_datos` | `[P]`, proporción y cantidad de paradas por respaldo |
| `N`, `acuerdo`, `sin_datos` | `[P, Q, S]`, métricas y respaldo en la parada efectiva |
| `indices`, `idx_original` | `[Q]`, preguntas usadas en el banco conservado y en el JSONL original |
| `secuencias` | `[Q, S, T]`, IDs de respuestas muestreadas |
| `conjunto`, `semilla_muestreo` | `train_eval` y 4 |
| `semilla_modelo`, `n_secuencias_modelo` | `[P]`, configuración original de estimación |
| `n_secuencias`, `nmax`, `con_reemplazo` | Configuración del diagnóstico |
| `modelo`, `dataset`, `semillas`, `semilla_division` | Procedencia del banco |
| `definicion_brecha` | Explica el signo predicho menos observado |
| `banco_ruta`, `banco_sha256`, `politicas_ruta`, `politicas_sha256`, `creada_utc` | Procedencia exacta de las entradas y fecha UTC |

En la ejecución completa, las métricas tienen forma `[20, 790, 50]`. El NPZ no necesita `pickle`. Los retornos individuales se reconstruyen a partir de `acuerdo`, `N` y `lambda`; no se guarda una copia redundante de esa matriz.

Para inspeccionar los resultados existentes, sin ejecutar de nuevo las políticas:

```python
import numpy as np

with np.load("results/dp_brecha_train.npz", allow_pickle=False) as r:
    retorno = 2 * r["acuerdo"].astype(float) - 1 - r["lambda"][:, None, None] * r["N"]
    assert np.allclose(retorno.mean(axis=(1, 2)), r["observado"])
    print("Mayor brecha absoluta:", np.abs(r["brecha"]).max())
    print("Mayor fracción de paradas por falta de datos:", r["cobertura_sin_datos"].max())
```

## Resultado y límites de interpretación

La ejecución guardada presenta una brecha absoluta máxima aproximada de **0,00606 unidades de retorno**. La fracción de paradas por falta de datos es **0 % en los 20 costos**. La tabla completa está en [results/dp_brecha_train.csv](results/dp_brecha_train.csv).

Esto indica que el modelo predice aproximadamente el retorno de sus políticas sobre estos nuevos sorteos de entrenamiento. No demuestra que la representación sea Markov, que no haya ventajas al agregar n3 ni que el resultado generalice a preguntas nuevas. La ablación y la evaluación final responden preguntas distintas. Este diagnóstico no calcula intervalos de confianza ni reestima las tablas bajo la política.

Las salidas del diagnóstico actual están versionadas como excepción explícita a las reglas generales que excluyen resultados NPZ y CSV en `results/`. Las nuevas rutas de resultados siguen ignoradas por defecto.

## Verificación

[tests/test_diagnostico_dp.py](tests/test_diagnostico_dp.py) comprueba el retorno con muestras inválidas, la cobertura en la posición efectiva, la ausencia de reentrenamiento, la reproducibilidad y el rechazo de una semilla igual a la de estimación o de políticas de otra representación.

```bash
python -m unittest discover -s tests -p test_diagnostico_dp.py -v
```
