# Simulador y evaluador común (`sim.py`)

## Funcionalidad

[sim.py](sim.py) carga el banco preparado por [data.py](data.py), genera secuencias de respuestas, calcula sus estados y evalúa las decisiones de parada de una política. No consulta un LLM ni entrena políticas.

El flujo es:

```text
bank.npz → secuencias → trayectorias → máscara de una política → resultados
```

Las secuencias y trayectorias se calculan una vez y se reutilizan entre políticas. Así todas enfrentan las mismas respuestas, lo que permite comparaciones pareadas. Las políticas deben decidir usando solo el estado disponible en cada instante; precalcular una trayectoria no autoriza a mirar su futuro.

## Funciones resumidas

| Función | Qué hace | Devuelve |
|---|---|---|
| `cargar_banco(ruta="bank.npz")` | Lee los arreglos del NPZ y cierra el archivo | Diccionario de arreglos |
| `generar_secuencias(banco, indices, n_secuencias=100, nmax=16, semilla=0)` | Muestrea posiciones uniformemente, con reemplazo, dentro del banco de cada pregunta seleccionada | IDs de respuestas con forma `[Q, S, T]` |
| `trajectory(seq)` | Recorre una secuencia y calcula la observación después de cada muestra | Lista de diccionarios; una secuencia vacía devuelve `[]` |
| `trayectorias(secuencias)` | Empaqueta las observaciones de todas las secuencias | Arreglo `int32` con forma `[Q, S, T, 6]` |
| `evaluar(banco, indices, estados, paradas)` | Encuentra la primera parada permitida y calcula las métricas | Diccionario con `N`, `acuerdo` y `acierto`, cada uno de forma `[Q, S]` |

`Q` es el número de preguntas seleccionadas; `S`, las secuencias por pregunta; y `T`, las muestras por secuencia. Con validación y los valores predeterminados son 263, 100 y 16, respectivamente.

La fila `i` de las secuencias, estados y resultados corresponde a la pregunta `indices[i]`. Hay que conservar ese orden al llamar al evaluador.

## Observaciones y convenciones

El último eje del arreglo de estados sigue la constante:

```python
CAMPOS = ("n1", "n2", "n3", "k", "n", "lider")
```

| Campo | Significado |
|---|---|
| `n1`, `n2`, `n3` | Los tres mayores conteos de respuestas válidas; se completan con ceros si faltan respuestas distintas |
| `k` | Cantidad de respuestas válidas distintas observadas |
| `n` | Total de muestras recibidas, incluidas las inválidas |
| `lider` | ID de la líder, o `-1` si no hay votos válidos |

Los IDs representan respuestas y son locales a cada pregunta. La inválida `-1` consume una muestra, pero no vota. La líder cambia solo cuando otra respuesta supera estrictamente su conteo; ante empate permanece la que llegó primero a ese conteo, como en `data.py`.

La semilla de `generar_secuencias` controla el muestreo y no modifica el generador aleatorio global. Con el mismo banco, índices, parámetros y semilla se obtienen las mismas secuencias. Es una semilla distinta en su función de la semilla que dividió las preguntas en entrenamiento, validación y prueba.

## Evaluación de una política

Una política entrega una máscara booleana `paradas` con forma `[Q, S, T]`: `True` significa que quiere detenerse en esa posición. El evaluador:

1. Descarta las paradas sin líder válida.
2. Fuerza una parada en el último instante de cada secuencia, incluso si no hubo votos válidos. El horizonte es el largo de la trayectoria; para el experimento se generan 16 muestras.
3. Selecciona la primera parada permitida, sin modificar la máscara original.
4. Devuelve las métricas de esa parada.

| Resultado | Significado |
|---|---|
| `N` | Número de muestras utilizadas, contando desde 1 |
| `acuerdo` | La líder final coincide con `ref`, la referencia del banco |
| `acierto` | La líder final es correcta frente a GSM8K, según el indicador `correcta` guardado por `data.py` |

Si se llega al horizonte sin líder, `acuerdo` y `acierto` son falsos. Las etiquetas se consultan únicamente al medir los resultados; no forman parte de las observaciones del agente.

## Uso

Desde `~/RL/proyecto-RL`, activa el entorno:

```bash
source .venv/bin/activate
python sim.py
```

La ejecución directa solo comprueba la carga del banco e imprime su tamaño. No genera secuencias ni evalúa políticas automáticamente.

Para ejecutar el flujo completo, usa este ejemplo desde Python en ese mismo directorio. La política ilustrativa pide parar cuando el margen alcanza 2:

```python
from sim import CAMPOS, cargar_banco, generar_secuencias, trayectorias, evaluar

banco = cargar_banco()
indices = banco["idx_val"]

# Preparar una vez y reutilizar con todas las políticas que se comparen.
secuencias = generar_secuencias(banco, indices, semilla=0)
estados = trayectorias(secuencias)

# Una decisión por pregunta, secuencia e instante, sin mirar muestras futuras.
n1 = estados[..., CAMPOS.index("n1")]
n2 = estados[..., CAMPOS.index("n2")]
paradas = (n1 - n2) >= 2

resultados = evaluar(banco, indices, estados, paradas)
print("Forma de estados:", estados.shape)       # (263, 100, 16, 6)
print("Forma de resultados:", resultados["N"].shape)  # (263, 100)
print("Muestras promedio:", resultados["N"].mean())
print("Desacuerdo con referencia:", 1 - resultados["acuerdo"].mean())
print("Accuracy frente a GSM8K:", resultados["acierto"].mean())
```

Durante el desarrollo se usa validación. Prueba se reserva para la evaluación final, después de fijar las políticas y sus parámetros.

## Alcance actual

El módulo todavía no registra decisiones por estados sin datos de entrenamiento; ese diagnóstico se incorporará con DP y Q-learning. Tampoco guarda secuencias, trayectorias ni resultados en disco. La coordinación de experimentos y su guardado pueden implementarse en `experimentos.py`; las políticas se definirán en sus respectivos módulos.
