# Programación dinámica (`dp.py`)

## Funcionalidad

[dp.py](dp.py) estima un modelo agregado de la llegada de respuestas y obtiene una política de parada para cada costo por muestra, lambda. Solo utiliza preguntas de entrenamiento para estimar el modelo.

```text
Banco de entrenamiento → conteos y transiciones → DP hacia atrás
                       → tablas de acciones → máscaras para sim.evaluar
```

La DP es exacta para **el modelo agregado estimado**. La representación no tiene garantizada la propiedad de Markov; por eso no se presenta como una cota óptima del simulador original ni de todas las políticas posibles.

## Funciones resumidas

| Función | Qué hace | Devuelve |
|---|---|---|
| `clave_estado(obs, campos=CAMPOS_BASE)` | Extrae y valida los conteos de una observación | Tupla de enteros para las tablas |
| `estado_inicial(campos=CAMPOS_BASE)` | Construye el estado antes de recibir muestras | `(0, 0, 0)` o `(0, 0, 0, 0)` |
| `estimar_modelo(banco, campos=CAMPOS_BASE, n_secuencias=200)` | Cuenta visitas, coincidencias con la referencia y transiciones en entrenamiento | Diccionario del modelo y su configuración |
| `resolver_dp(modelo, lambda_)` | Resuelve el modelo por inducción hacia atrás | Valores, acciones, valores de cada acción y valor inicial |
| `politica_dp(estados, solucion)` | Consulta las acciones para todas las trayectorias | Tupla `(paradas, sin_datos)` de máscaras booleanas |

Ejecutar `python dp.py` solo carga las definiciones. El módulo no tiene un coordinador propio; los experimentos se ejecutan desde [experimentos.py](experimentos.py).

## Representaciones del estado

| Constante | Campos |
|---|---|
| `CAMPOS_BASE` | `("n1", "n2", "n")` |
| `CAMPOS_N3` | `("n1", "n2", "n3", "n")` |

`clave_estado` acepta un diccionario de `trajectory` o un vector individual en el orden de `sim.CAMPOS`. No acepta una trayectoria completa. Los conteos deben ser enteros no negativos, estar ordenados y sumar como máximo `n`.

No tienen que sumar exactamente `n`: puede haber otras respuestas e inválidas. El ID de la líder, la referencia del banco y la etiqueta real de GSM8K no forman parte del estado.

## Estimación del modelo

El estimador selecciona `banco["idx_train"]` y genera, por defecto, 200 secuencias de largo `NMAX = 16` por pregunta, con reemplazo y `SEMILLAS["train_dp"] = 3`. Todas las preguntas reciben el mismo número de secuencias.

Recorre todas las observaciones hasta el horizonte, sin cortar según ninguna política, e incluye el estado inicial y la transición a la primera muestra. Calcula:

| Campo del modelo | Significado |
|---|---|
| `campos` | Representación de las claves |
| `visitas[s]` | Cantidad de visitas al estado, C(s) |
| `coincidencias[s]` | Visitas cuya líder coincide con `ref`, K(s) |
| `transiciones[s][siguiente]` | Conteos de transición, T(s,s') |
| `p_acuerdo[s]` | K(s) / C(s) |
| `P[s][siguiente]` | T(s,s') / C(s) |
| `indices_train` | Preguntas usadas para la estimación |
| `n_secuencias`, `nmax`, `semilla_muestreo` | Parámetros de simulación |

La referencia se consulta para estimar la recompensa de parar, nunca para construir el estado. Sin líder, `p_acuerdo` es cero. Los estados terminales tienen `P[s] = {}`; los no terminales tienen una distribución de sucesores que suma uno.

Con el banco actual, la versión base estima **525 estados** a partir de **158.000 secuencias** de las 790 preguntas de entrenamiento.

## Recurrencia y acciones

`resolver_dp` admite un costo finito no negativo. Primero comprueba la coherencia del modelo: estados visitados, probabilidades, sucesores existentes y aumento de `n` en exactamente uno.

Después procesa los estados en orden descendente de `n`. Cuando se permite parar, compara:

```text
Q_parar(s)     = 2 · p_acuerdo(s) − 1
Q_continuar(s) = −lambda + Σ P(s' | s) · V(s')
```

La recompensa se refiere al acuerdo con la moda del banco, no al acierto frente a GSM8K.

- En el horizonte solo se para. Si no hay líder, el valor terminal es `−1`.
- Sin votos válidos antes del horizonte, se debe continuar.
- Desde `n=0` se cobra la primera muestra, que puede ser válida o inválida.
- Ante igualdad numérica de valores se prefiere parar si esa acción está permitida.
- Los costos anteriores no se cobran de nuevo: `V(s)` representa la recompensa y los costos pendientes desde ese estado.

La solución incluye `campos`, `nmax`, `lambda`, `valores`, `acciones`, `q_parar`, `q_continuar` y `valor_inicial`. `acciones[s]` es `True` para parar y `False` para continuar. Una acción no permitida tiene valor `-inf`. El valor inicial incluye todos los costos desde el comienzo.

## Política y estados sin datos

`politica_dp` recibe estados `[preguntas, secuencias, nmax, 6]`. Extrae únicamente los campos de la representación elegida y consulta la tabla una vez por clave distinta. No necesita etiquetas ni la identidad de la líder.

La función devuelve dos máscaras `[preguntas, secuencias, nmax]`:

- `paradas`: decisión de la tabla, con las restricciones de horizonte y ausencia de votos.
- `sin_datos`: solicitudes de parada por respaldo en estados desconocidos con votos válidos antes del horizonte.

El respaldo es parar. Si no hay votos, se continúa; si se alcanza el horizonte, se para obligatoriamente. Esos casos forzados no se cuentan como respaldo por falta de datos.

Las máscaras incluyen instantes posteriores a la parada efectiva. La fracción de ejecuciones que usaron respaldo se calcula en `N-1`, no promediando toda la máscara.

## Uso

Desde `~/RL/proyecto-RL`:

```bash
source .venv/bin/activate
python experimentos.py --metodo dp
```

Esto estima una vez el modelo, resuelve los 20 valores de `LAMBDAS_DP` entre `10⁻⁴` y `1` definidos en `experimentos.py`, y evalúa las políticas sobre las secuencias de validación ya guardadas de las baselines. Los resultados se guardan en `results/dp_val.npz`.

La opción `--estado-dp n3` ejecuta la representación ampliada y usa `results/dp_n3_val.npz` como salida predeterminada. La infraestructura está disponible, pero la ablación todavía no se ha ejecutado.

Las políticas guardadas pueden recuperarse sin estimar el modelo otra vez. Este ejemplo reproduce la primera política sobre sus secuencias de validación:

```python
import numpy as np
from analisis import cargar_resultados
from dp import politica_dp
from sim import cargar_banco, trayectorias, evaluar

banco = cargar_banco()
guardados = cargar_resultados("results/dp_val.npz")
i = 0
solucion = {
    "campos": tuple(guardados["campos_estado"][i].tolist()),
    "nmax": int(guardados["nmax"]),
    "acciones": {
        tuple(s.tolist()): bool(a)
        for s, a in zip(guardados["estados_modelo"][i], guardados["acciones_modelo"][i])
    },
}
estados = trayectorias(guardados["secuencias"])
paradas, sin_datos = politica_dp(estados, solucion)
resultado = evaluar(banco, guardados["indices"], estados, paradas)
respaldo = np.take_along_axis(sin_datos, (resultado["N"] - 1)[..., None], axis=-1)[..., 0]
print("Lambda:", guardados["parametro"][i])
print("Muestras promedio:", resultado["N"].mean())
print("Paradas por falta de datos:", respaldo.mean())
```

El formato de las tablas guardadas está descrito en [EXPERIMENTOS.md](EXPERIMENTOS.md). La selección de políticas a presupuestos comunes pertenece a `analisis.py`, no al solucionador.

## Verificación y alcance

Las pruebas de [tests/test_dp.py](tests/test_dp.py) cubren ambas representaciones, conteos, normalización, estados inválidos, modelos pequeños con solución conocida, costo de la primera muestra, desempates y respaldo. Se ejecutan con:

```bash
python -m unittest discover -s tests -p test_dp.py -v
```

La DP base ya fue evaluada en validación, comparada con ASC y sometida al diagnóstico de [DIAGNOSTICO_DP.md](DIAGNOSTICO_DP.md). Una brecha pequeña no prueba que el estado sea Markov ni que agregar información sea inútil: eso se estudia con la ablación. Quedan pendientes n3, Q-learning y la evaluación final en prueba.
