# Paso 1: preparación del banco de respuestas

## Objetivo

El script [data.py](data.py) transforma las respuestas publicadas de AdaptiveConsistency (ASC) en un banco numérico que usarán el simulador y los métodos de parada del proyecto. No consulta un LLM ni genera respuestas nuevas.

El banco permite simular la llegada de respuestas y estudiar cuándo detenerse para conservar la decisión de la mayoría del banco completo, usando menos muestras. El muestreo con reemplazo y el límite de 16 muestras pertenecen al paso 2; el paso 1 prepara los datos.

## Datos de entrada y ejecución

La configuración elegida es GSM8K, modelo `code-davinci-002`, semilla de generación 1. Su archivo de entrada es:

```text
../AdaptiveConsistency/adaptive_consistency_outputs/code-davinci-002/gsm/gsm_seed1.jsonl
```

Contiene 1.318 preguntas con 64 respuestas por pregunta. El código utiliza `answers` para las respuestas y `target` para la respuesta correcta. Si se combinan semillas, compara `input` para verificar la alineación de preguntas. No utiliza las cadenas de razonamiento, probabilidades ni puntajes del archivo original.

Desde `~/RL/proyecto-RL`, con el entorno de Python del proyecto activado:

```bash
source .venv/bin/activate
python data.py inspeccionar --modelo code-davinci-002 --dataset gsm

python data.py construir --modelo code-davinci-002 --dataset gsm --semillas 1
```

La ruta de entrada predeterminada es `../AdaptiveConsistency/adaptive_consistency_outputs`, relativa al directorio desde el que se ejecuta el comando. Para usar otra ubicación, `--outputs RUTA` debe ir antes de `inspeccionar` o `construir`.

| Opción de construcción | Valor predeterminado | Función |
|---|---|---|
| `--dataset` | `gsm` | Dataset que se procesa |
| `--semillas` | `1` | Archivos de generación que se leen |
| `--semilla-division` | `0` | Semilla para dividir las preguntas |
| `--salida` | `bank.npz` | Archivo del banco |
| `--figuras` | `figuras` | Directorio de histogramas |
| `--sin-graficos` | Desactivado | Omite la generación de histogramas |

Las rutas de salida son relativas al directorio desde el que se ejecuta el comando.

## Inspección de los archivos

El subcomando `inspeccionar` muestra los modelos y carpetas GSM disponibles, las claves de una fila y la distribución del número de respuestas por pregunta. También compara la cantidad de preguntas, su alineación por fila y las listas de respuestas entre archivos de semillas.

Estas comparaciones detectan diferencias o copias, pero no demuestran independencia estadística. Para el proyecto se utiliza una sola semilla de generación.

## Construcción del banco

### 1. Lectura y comprobaciones

El script busca los archivos `*seed*.jsonl` del modelo y dataset elegidos y verifica que existan las semillas solicitadas. Comprueba que tengan la misma cantidad de preguntas y que la primera fila contenga `answers` y `target`. Al combinar semillas, exige que `input` coincida por fila.

El tamaño `K` es la cantidad total de respuestas por pregunta de las semillas seleccionadas. Se verifica que ese total sea uniforme entre preguntas y mayor que cero; si no lo es, el programa se detiene. También rechaza archivos sin preguntas. En la configuración elegida, `K = 64`.

### 2. Conversión numérica

Cada respuesta se convierte mediante `float()`. Las respuestas vacías, no convertibles o no finitas, como `NaN` e infinito, son inválidas. También se normaliza `-0.0` a `0.0`.

Dos respuestas válidas se agrupan si sus valores numéricos son exactamente iguales. Para decidir si una respuesta es correcta frente a GSM8K se usa otra comparación:

```text
abs(respuesta - target) < 0.001
```

La conversión no extrae respuestas desde razonamientos ni elimina separadores de miles: espera valores o textos que `float()` pueda interpretar. El programa se detiene si un `target` no puede convertirse a un número finito.

Se revisaron las muestras inválidas tanto en el JSONL original como en el banco después de excluir las dos preguntas sin respuestas válidas:

| Conjunto | Preguntas | Muestras totales | Inválidas | Porcentaje de muestras inválidas |
|---|---:|---:|---:|---:|
| JSONL original | 1.318 | 84.352 | 5.117 | 6,07 % |
| Banco conservado | 1.316 | 84.224 | 4.989 | 5,92 % |

La siguiente tabla desglosa las inválidas. Los porcentajes de cada columna se calculan sobre el total de inválidas de ese conjunto, no sobre todas las muestras:

| Contenido inválido | Original: cantidad (% de inválidas) | Banco conservado: cantidad (% de inválidas) |
|---|---:|---:|
| Cadenas vacías (`""`) | 4.904 (95,84 %) | 4.776 (95,73 %) |
| Listas, por ejemplo `[86, 42]` | 183 (3,58 %) | 183 (3,67 %) |
| Otros textos | 30 (0,59 %) | 30 (0,60 %) |

Por tanto, la descripción aproximada es «96 % cadenas vacías y 4 % otras salidas no numéricas»; ese 4 % no está compuesto exclusivamente por listas. Entre los otros textos hay respuestas con unidades, símbolos monetarios, horas y mensajes como `"TODO"`.

Las cadenas vacías indican ausencia de una respuesta final utilizable. Son compatibles con fallos de ejecución o extracción, pero el JSONL no contiene un diagnóstico de error por muestra que permita atribuir todas a un fallo del programa generado. No se ejecutaron las generaciones originales para establecer su causa.

En GSM8K, `scripts/eval_outputs.py` de ASC intenta convertir cada respuesta mediante `float()` y descarta las que producen una excepción. Tanto las cadenas vacías como las listas y los otros textos encontrados fallan esa conversión. Nuestro banco los representa como `-1`: consumen una muestra, pero no votan, igual que al evaluar esos outputs con ASC.

Solo cuatro muestras se vuelven numéricas al eliminar símbolos monetarios: `"$62.0"`, `"$-160"`, `"$120"` y `"$14.0"`. No se encontraron números con separadores de miles entre las inválidas. Las cuatro muestras equivalen aproximadamente al 0,00475 % del banco. Se mantiene la conversión definida para conservar la comparación con ASC; esta inspección no modifica respuestas ni utiliza aciertos para elegir reglas de limpieza.

### 3. Identificadores por pregunta

A cada valor válido distinto se le asigna un ID entero desde cero, según su primera aparición. Las inválidas reciben `-1`.

```text
Respuestas: [18, 18, 20, inválida, 18]
IDs:        [ 0,  0,  1,      -1,  0]
```

Los IDs son locales a cada pregunta: el ID `0` puede representar valores diferentes en preguntas distintas. El banco no guarda el diccionario que traduce los IDs a números; conserva los indicadores necesarios para evaluar si las respuestas son correctas.

Una muestra inválida ocupa una posición del banco y consumirá presupuesto en el simulador, pero no aporta votos a ninguna respuesta.

### 4. Líder y referencia

La función `lider_secuencial` recorre las respuestas en orden. La líder es la de mayor conteo y solo cambia cuando otra la supera estrictamente. En caso de empate conserva a la que llegó primero a ese conteo.

Por ejemplo, en `[0, 1, 1, 0]`, la referencia es `1`: llegó a dos votos antes que `0`. Esta regla puede diferir de `Counter.most_common()`, cuyo desempate depende de la primera aparición.

Al terminar de recorrer las 64 muestras se guarda:

- `ref`: ID de la respuesta líder, que será la referencia del problema de parada.
- `n1_banco`: votos de la líder.
- `n2_banco`: mayor conteo entre las otras respuestas, o cero si no hay otra válida.
- `tie_flag`: indica si otra respuesta empata con la líder en el máximo conteo.
- `ref_ok`: indica si la referencia es correcta frente al `target` de GSM8K.

La referencia y la respuesta correcta cumplen funciones distintas. El agente buscará coincidir con la referencia para aislar el problema de parada; la evaluación también medirá el acierto frente a GSM8K, porque la mayoría del banco puede equivocarse. Ninguna de estas etiquetas debe entregarse como observación al agente.

Las preguntas sin ninguna respuesta válida se excluyen antes de dividir los datos porque carecen de referencia. Se guardan sus índices originales en `excluidas` y los de las preguntas conservadas en `idx_original`. Si ninguna pregunta tiene respuestas válidas, el programa se detiene.

Una pregunta conservada puede producir una secuencia de muestras inválidas durante la simulación. El simulador debe continuar hasta obtener una líder o llegar a `Nmax`; si llega al límite sin líder, la respuesta cuenta como error.

### 5. División de preguntas

Se genera una permutación con `numpy.random.default_rng(semilla_division)` y se divide aproximadamente en 60 % de entrenamiento, 20 % de validación y 20 % de prueba. Los tamaños de entrenamiento y validación se redondean; prueba recibe el resto.

La división es por pregunta, de modo que todas sus respuestas quedan en el mismo conjunto. La semilla de división es distinta de la semilla de generación del LLM.

| Conjunto | Uso posterior |
|---|---|
| Entrenamiento | Estimar el modelo agregado de la DP y entrenar políticas |
| Validación | Calibrar costos, presupuestos y umbrales durante el desarrollo |
| Prueba | Evaluación final, una vez fijadas las decisiones |

## Contenido de `bank.npz`

`Q` es la cantidad de preguntas conservadas y `K` la cantidad de muestras por pregunta.

| Campo | Forma | Contenido |
|---|---|---|
| `answers` | `[Q, K]` | IDs enteros de respuestas; `-1` para inválidas |
| `correcta` | `[Q, K]` | Booleanos de acierto frente a GSM8K; inválidas en falso |
| `gold` | `[Q]` | Respuestas correctas numéricas de GSM8K |
| `ref` | `[Q]` | IDs de las referencias del banco |
| `ref_ok` | `[Q]` | Acierto de cada referencia frente a GSM8K |
| `n1_banco` | `[Q]` | Conteos de la líder |
| `n2_banco` | `[Q]` | Conteos de la segunda respuesta |
| `tie_flag` | `[Q]` | Indicadores de empate en el máximo conteo |
| `idx_train` | `[Q_train]` | Índices de entrenamiento |
| `idx_val` | `[Q_val]` | Índices de validación |
| `idx_test` | `[Q_test]` | Índices de prueba |
| `idx_original` | `[Q]` | Índice de cada pregunta conservada en el archivo de entrada |
| `excluidas` | `[cantidad excluida]` | Índices originales de preguntas sin respuestas válidas |
| `modelo` | Escalar | Nombre del modelo |
| `dataset` | Escalar | Nombre del dataset |
| `semillas` | `[cantidad de semillas]` | Semillas de generación utilizadas |
| `semilla_division` | Escalar | Semilla utilizada para dividir las preguntas |

La semilla de división se guarda como `semilla_division`, junto con los índices resultantes.

Para cargarlo:

```python
import numpy as np

with np.load("bank.npz") as banco:
    answers = banco["answers"]
    referencias = banco["ref"]
    idx_train = banco["idx_train"]
```

## Números de control e histogramas

El script imprime la accuracy de la mayoría del banco, el control ASC con 40 muestras, la frecuencia de empates, la proporción de muestras inválidas, la cantidad de preguntas excluidas y la proporción media de votos de la líder.

Resultados con `code-davinci-002`, `gsm`, semilla 1 y semilla de división 0:

| Control | Resultado |
|---|---:|
| Preguntas de entrada | 1.318 |
| Preguntas conservadas | 1.316 |
| Muestras por pregunta | 64 |
| Entrenamiento / validación / prueba | 790 / 263 / 263 |
| Accuracy de la mayoría con 64 muestras | 81,38 % |
| Control ASC con las primeras 40 muestras | 81,26 % |
| Preguntas con moda empatada | 18 (1,37 %) |
| Muestras inválidas en las 1.316 preguntas del banco | 5,92 % |
| Preguntas excluidas por no tener respuestas válidas | 2 |
| Proporción media de la líder, `n1 / K` | 0,695 |

La accuracy del banco usa 64 muestras y el desempate del proyecto sobre las 1.316 preguntas conservadas. El control `accuracy_como_asc` se calcula por separado: usa las primeras 40 respuestas de las 1.318 preguntas originales, descarta las que `float()` no puede convertir y desempata mediante `Counter.most_common()`, como el evaluador original de ASC en modo SC. Las preguntas sin respuestas convertibles cuentan como error. Este control comprueba la evaluación de SC; reproducir la parada adaptativa de ASC corresponde al paso 2.

Si no se indica `--sin-graficos`, se generan:

- `figuras/hist_moda.png`: distribución de `n1 / K`. Muestra cuánto se concentran los votos en la líder.
- `figuras/hist_margen.png`: distribución de `(n1 - n2) / K`. Muestra cuánto se separa la líder de su competidora más cercana.

Ambos ayudan a caracterizar la dificultad de identificar la referencia. Por ejemplo, una líder con 18 votos tiene una competencia muy distinta si la segunda respuesta tiene 17 votos o solo 5.

## Relación con los siguientes pasos

El simulador leerá este banco y muestreará respuestas con reemplazo hasta `Nmax = 16`. Las políticas compartirán las mismas secuencias de evaluación y decidirán dónde detenerse. Se medirá el número de muestras utilizadas, el acuerdo con la referencia y el acierto frente a GSM8K.

La propuesta y el plan de trabajo ya reflejan el banco de 64 muestras (4 × `Nmax`) y la exclusión de las dos preguntas sin referencia.

El `.gitignore` del proyecto excluye `*.npz` y `figuras/`. Por eso el banco y los histogramas se regeneran localmente; este documento y el script pueden versionarse en Git.
