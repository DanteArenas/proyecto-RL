"""Comprobaciones de la representación compartida por estimación y DP."""

import unittest
from unittest.mock import patch
from copy import deepcopy

import numpy as np

from dp import CAMPOS_BASE, CAMPOS_N3, clave_estado, estado_inicial, estimar_modelo, resolver_dp, politica_dp
from sim import CAMPOS, SEMILLAS, trajectory, trayectorias, evaluar


class EstadoTests(unittest.TestCase):
    def test_diccionario_y_vector_producen_la_misma_clave(self):
        for obs in trajectory([0, 1, -1, 2, 0, 1, 0]):
            vector = np.array([obs[c] for c in CAMPOS], dtype=np.int32)
            self.assertEqual(clave_estado(obs), clave_estado(vector))
            self.assertEqual(clave_estado(obs, CAMPOS_N3), clave_estado(vector, CAMPOS_N3))
        self.assertEqual(clave_estado(obs), (3, 2, 7))
        self.assertEqual(clave_estado(obs, CAMPOS_N3), (3, 2, 1, 7))

    def test_estado_inicial_y_muestras_invalidas(self):
        self.assertEqual(estado_inicial(), (0, 0, 0))
        self.assertEqual(estado_inicial(CAMPOS_N3), (0, 0, 0, 0))
        estados = [clave_estado(obs) for obs in trajectory([-1, -1, 0])]
        self.assertEqual(estados, [(0, 0, 1), (0, 0, 2), (1, 0, 3)])

    def test_ignora_identidad_y_etiquetas(self):
        obs = {"n1": 3, "n2": 2, "n3": 1, "n": 8, "lider": 0, "ref": 0, "gold": 18}
        otra = {**obs, "lider": 7, "ref": 4, "gold": 100}
        self.assertEqual(clave_estado(obs), clave_estado(otra))
        self.assertEqual(clave_estado(obs, CAMPOS_N3), clave_estado(otra, CAMPOS_N3))
        self.assertEqual(obs["lider"], 0)

    def test_rechaza_representaciones_y_conteos_incoherentes(self):
        obs = {"n1": 2, "n2": 1, "n3": 0, "n": 3}
        for cambios in [{"n1": -1}, {"n1": 1.5}, {"n1": 0}, {"n": 2}]:
            with self.subTest(cambios=cambios), self.assertRaises(ValueError):
                clave_estado({**obs, **cambios})
        with self.assertRaises(ValueError):
            clave_estado(obs, ("n1", "ref", "n"))
        with self.assertRaises(ValueError):
            clave_estado(np.zeros((2, len(CAMPOS)), dtype=int))
        with self.assertRaises(ValueError):
            clave_estado({**obs, "n3": 2}, CAMPOS_N3)


class ModeloTests(unittest.TestCase):
    def test_conteos_exactos_y_uso_exclusivo_de_entrenamiento(self):
        # Mismo ID observado con referencias distintas: el estado agregado
        # debe estimar acuerdo 1/2, sin memorizar la etiqueta de cada pregunta.
        banco = {"answers": np.array([[0], [0], [-1]]),
                 "ref": np.array([0, 1, -1]), "idx_train": np.array([1, 0])}
        modelo = estimar_modelo(banco, n_secuencias=3)
        self.assertEqual(modelo["visitas"][(0, 0, 0)], 6)
        for n in range(1, 17):
            s = (n, 0, n)
            self.assertEqual(modelo["visitas"][s], 6)
            self.assertEqual(modelo["coincidencias"][s], 3)
            self.assertEqual(modelo["p_acuerdo"][s], .5)
            esperado = {(n + 1, 0, n + 1): 1.0} if n < 16 else {}
            self.assertEqual(modelo["P"][s], esperado)
        self.assertEqual(modelo["P"][(0, 0, 0)], {(1, 0, 1): 1.0})
        np.testing.assert_array_equal(modelo["indices_train"], [1, 0])
        self.assertFalse(np.shares_memory(modelo["indices_train"], banco["idx_train"]))

    def test_transicion_inicial_invalida_y_terminal_sin_lider(self):
        banco = {"answers": np.array([[-1, 0]]), "ref": np.array([0]),
                 "idx_train": np.array([0])}
        secuencias = np.array([[[-1] * 16, [0] * 16]])
        with patch("dp.generar_secuencias", return_value=secuencias) as generar:
            modelo = estimar_modelo(banco, n_secuencias=2)
        self.assertEqual(generar.call_args.kwargs["semilla"], SEMILLAS["train_dp"])
        self.assertEqual(modelo["P"][(0, 0, 0)], {(0, 0, 1): .5, (1, 0, 1): .5})
        for n in range(1, 17):
            self.assertEqual(modelo["p_acuerdo"][(0, 0, n)], 0)
            self.assertEqual(modelo["p_acuerdo"][(n, 0, n)], 1)
        self.assertEqual(modelo["P"][(0, 0, 16)], {})
        self.assertEqual(sum(sum(d.values()) for d in modelo["transiciones"].values()), 32)

    def test_reproducibilidad_y_proyeccion_de_n3(self):
        banco = {"answers": np.array([[0, 1, 2, -1]]), "ref": np.array([0]),
                 "idx_train": np.array([0])}
        base = estimar_modelo(banco, n_secuencias=20)
        repetido = estimar_modelo(banco, n_secuencias=20)
        ampliado = estimar_modelo(banco, campos=CAMPOS_N3, n_secuencias=20)
        for campo in ("visitas", "coincidencias", "transiciones", "p_acuerdo", "P"):
            self.assertEqual(base[campo], repetido[campo])
        for estado, cantidad in base["visitas"].items():
            estados_n3 = [s for s in ampliado["visitas"] if (s[0], s[1], s[-1]) == estado]
            self.assertEqual(cantidad, sum(ampliado["visitas"][s] for s in estados_n3))
            self.assertEqual(base["coincidencias"][estado],
                             sum(ampliado["coincidencias"][s] for s in estados_n3))
        for modelo in (base, ampliado):
            for n in range(17):
                self.assertEqual(sum(c for s, c in modelo["visitas"].items() if s[-1] == n), 20)
            for s, destinos in modelo["P"].items():
                if s[-1] < 16:
                    self.assertAlmostEqual(sum(destinos.values()), 1)
                    self.assertEqual(sum(modelo["transiciones"][s].values()), modelo["visitas"][s])
                    self.assertTrue(all(t[-1] == s[-1] + 1 for t in destinos))
                else:
                    self.assertEqual(destinos, {})

    def test_rechaza_entradas_invalidas(self):
        banco = {"answers": np.array([[0]]), "ref": np.array([0]),
                 "idx_train": np.array([0])}
        for cantidad in (0, -1, 1.5, True):
            with self.subTest(cantidad=cantidad), self.assertRaises(ValueError):
                estimar_modelo(banco, n_secuencias=cantidad)
        for indices in (np.array([], dtype=int), np.array([0, 0]), np.array([1])):
            with self.assertRaises(ValueError):
                estimar_modelo({**banco, "idx_train": indices})
        with self.assertRaises(ValueError):
            estimar_modelo({**banco, "ref": np.array([-1])})


class ResolverTests(unittest.TestCase):
    def modelo_simple(self):
        return {
            "campos": CAMPOS_BASE, "nmax": 2,
            "visitas": {(0, 0, 0): 4, (1, 0, 1): 4, (2, 0, 2): 4},
            "p_acuerdo": {(0, 0, 0): 0., (1, 0, 1): .5, (2, 0, 2): .75},
            "P": {(0, 0, 0): {(1, 0, 1): 1.}, (1, 0, 1): {(2, 0, 2): 1.}, (2, 0, 2): {}},
        }

    def test_compara_acciones_y_cobra_primera_muestra(self):
        modelo = self.modelo_simple()
        original = deepcopy(modelo)
        barata = resolver_dp(modelo, .1)
        self.assertFalse(barata["acciones"][(1, 0, 1)])
        self.assertAlmostEqual(barata["q_parar"][(1, 0, 1)], 0)
        self.assertAlmostEqual(barata["q_continuar"][(1, 0, 1)], .4)
        self.assertAlmostEqual(barata["valor_inicial"], .3)  # .5 - 2*.1
        cara = resolver_dp(modelo, .6)
        self.assertTrue(cara["acciones"][(1, 0, 1)])
        self.assertAlmostEqual(cara["valor_inicial"], -.6)  # 0 - una muestra
        self.assertEqual(modelo, original)

    def test_empate_prefiere_parar_y_lambda_cero_es_valido(self):
        solucion = resolver_dp(self.modelo_simple(), .5)
        self.assertEqual(solucion["q_parar"][(1, 0, 1)], solucion["q_continuar"][(1, 0, 1)])
        self.assertTrue(solucion["acciones"][(1, 0, 1)])
        self.assertFalse(solucion["acciones"][(0, 0, 0)])
        self.assertEqual(solucion["q_parar"][(0, 0, 0)], -np.inf)
        self.assertAlmostEqual(resolver_dp(self.modelo_simple(), 0)["valor_inicial"], .5)

    def test_sin_lider_continua_y_en_horizonte_falla(self):
        modelo = {
            "campos": CAMPOS_BASE, "nmax": 2,
            "visitas": {s: 1 for s in [(0, 0, 0), (1, 0, 1), (0, 0, 1), (2, 0, 2), (0, 0, 2)]},
            "p_acuerdo": {(0, 0, 0): 0., (1, 0, 1): 1., (0, 0, 1): 0.,
                          (2, 0, 2): 1., (0, 0, 2): 0.},
            "P": {(0, 0, 0): {(1, 0, 1): .5, (0, 0, 1): .5},
                  (1, 0, 1): {(2, 0, 2): 1.}, (0, 0, 1): {(0, 0, 2): 1.},
                  (2, 0, 2): {}, (0, 0, 2): {}},
        }
        solucion = resolver_dp(modelo, .2)
        self.assertFalse(solucion["acciones"][(0, 0, 1)])
        self.assertEqual(solucion["valores"][(0, 0, 2)], -1)
        self.assertTrue(solucion["acciones"][(0, 0, 2)])
        self.assertEqual(solucion["q_continuar"][(0, 0, 2)], -np.inf)
        self.assertAlmostEqual(solucion["valor_inicial"], -.3)  # recompensa media 0; E[N]=1.5

    def test_representacion_n3_resuelve_la_misma_recurrencia(self):
        modelo = self.modelo_simple()
        ampliar = lambda s: (s[0], s[1], 0, s[-1])
        ampliado = {
            "campos": CAMPOS_N3, "nmax": 2,
            "visitas": {ampliar(s): c for s, c in modelo["visitas"].items()},
            "p_acuerdo": {ampliar(s): p for s, p in modelo["p_acuerdo"].items()},
            "P": {ampliar(s): {ampliar(t): p for t, p in d.items()} for s, d in modelo["P"].items()},
        }
        base, n3 = resolver_dp(modelo, .1), resolver_dp(ampliado, .1)
        self.assertAlmostEqual(base["valor_inicial"], n3["valor_inicial"])
        for s in base["acciones"]:
            self.assertEqual(base["acciones"][s], n3["acciones"][ampliar(s)])

    def test_rechaza_costos_y_modelos_incoherentes(self):
        for costo in (-1, np.nan, np.inf, [1, 2], True):
            with self.subTest(costo=costo), self.assertRaises(ValueError):
                resolver_dp(self.modelo_simple(), costo)
        for cambio in ("sin_inicial", "sin_sucesores", "salto_temporal", "no_normalizado", "prob_invalida", "terminal_con_sucesor"):
            modelo = self.modelo_simple()
            if cambio == "sin_inicial":
                modelo["visitas"].pop((0, 0, 0))
            elif cambio == "sin_sucesores":
                modelo["P"][(1, 0, 1)] = {}
            elif cambio == "salto_temporal":
                modelo["P"][(0, 0, 0)] = {(2, 0, 2): 1.}
            elif cambio == "no_normalizado":
                modelo["P"][(0, 0, 0)] = {(1, 0, 1): .8}
            elif cambio == "prob_invalida":
                modelo["p_acuerdo"][(1, 0, 1)] = 1.1
            else:
                modelo["P"][(2, 0, 2)] = {(2, 0, 2): 1.}
            with self.subTest(cambio=cambio), self.assertRaises(ValueError):
                resolver_dp(modelo, .1)


class PoliticaTests(unittest.TestCase):
    def test_respeta_tabla_y_fuerza_horizonte(self):
        estados = trayectorias(np.array([[[0, 1, 1, 0]]]))
        original = estados.copy()
        acciones = {(1, 0, 1): False, (1, 1, 2): True, (2, 1, 3): False, (2, 2, 4): False}
        solucion = {"campos": CAMPOS_BASE, "nmax": 4, "acciones": acciones.copy()}
        paradas, sin_datos = politica_dp(estados, solucion)
        np.testing.assert_array_equal(paradas, [[[False, True, False, True]]])
        self.assertFalse(sin_datos.any())
        self.assertEqual(paradas.dtype, np.bool_)
        self.assertEqual(solucion["acciones"], acciones)
        np.testing.assert_array_equal(estados, original)

    def test_respaldo_no_cuenta_invalidas_horizonte_ni_decisiones_futuras(self):
        secuencias = np.array([[[-1, -1, -1, -1], [0, 1, 1, 0], [-1, 0, 0, 0]]])
        estados = trayectorias(secuencias)
        solucion = {"campos": CAMPOS_BASE, "nmax": 4, "acciones": {(1, 0, 1): True}}
        paradas, sin_datos = politica_dp(estados, solucion)
        np.testing.assert_array_equal(paradas[0, 0], [False, False, False, True])
        self.assertFalse(sin_datos[0, 0].any())
        self.assertFalse(sin_datos[..., -1].any())
        banco = {"answers": np.array([[0, 1, -1]]), "correcta": np.array([[True, False, False]]),
                 "ref": np.array([0])}
        resultado = evaluar(banco, [0], estados, paradas)
        np.testing.assert_array_equal(resultado["N"], [[4, 1, 2]])
        # La segunda secuencia tiene respaldos después de parar: NO se cuentan.
        self.assertTrue(sin_datos[0, 1, 1])
        respaldo_real = np.take_along_axis(sin_datos, (resultado["N"] - 1)[..., None], axis=-1)[..., 0]
        np.testing.assert_array_equal(respaldo_real, [[False, False, True]])

    def test_representation_n3_y_base_no_usa_campos_extra(self):
        secuencias = np.array([[[0, 0, 1, 1, 2, 2, 0], [0, 0, 1, 1, 2, 3, 0]]])
        estados = trayectorias(secuencias)
        base = {"campos": CAMPOS_BASE, "nmax": 7, "acciones": {(2, 2, 6): False}}
        n3 = {"campos": CAMPOS_N3, "nmax": 7,
              "acciones": {(2, 2, 2, 6): False, (2, 2, 1, 6): True}}
        p_base, _ = politica_dp(estados, base)
        p_n3, _ = politica_dp(estados, n3)
        np.testing.assert_array_equal(p_base[0, :, 5], [False, False])
        np.testing.assert_array_equal(p_n3[0, :, 5], [False, True])
        # Cambiar los IDs de líder no afecta las decisiones de ninguna política.
        renombrados = estados.copy()
        renombrados[..., CAMPOS.index("lider")] += 10
        np.testing.assert_array_equal(politica_dp(renombrados, base)[0], p_base)

    def test_solucion_estimada_se_integra_con_evaluador(self):
        banco = {"answers": np.array([[0]]), "ref": np.array([0]),
                 "correcta": np.array([[True]]), "idx_train": np.array([0])}
        modelo = estimar_modelo(banco, n_secuencias=2)
        solucion = resolver_dp(modelo, .1)
        estados = trayectorias(np.zeros((1, 2, 16), dtype=np.int32))
        paradas, sin_datos = politica_dp(estados, solucion)
        resultado = evaluar(banco, [0], estados, paradas)
        self.assertTrue((resultado["N"] == 1).all())
        self.assertTrue(resultado["acuerdo"].all())
        self.assertFalse(sin_datos.any())
        self.assertAlmostEqual(solucion["valor_inicial"], .9)

    def test_rechaza_horizonte_orden_y_tipo_incorrectos(self):
        estados = trayectorias(np.zeros((1, 1, 4), dtype=np.int32))
        solucion = {"campos": CAMPOS_BASE, "nmax": 4, "acciones": {}}
        for invalido in (estados[:, :, :3], estados.astype(float)):
            with self.assertRaises(ValueError):
                politica_dp(invalido, solucion)
        desordenados = estados.copy()
        desordenados[..., CAMPOS.index("n")] = 1
        with self.assertRaises(ValueError):
            politica_dp(desordenados, solucion)
        with self.assertRaises(ValueError):
            politica_dp(estados, {**solucion, "acciones": {(1, 0, 1): "parar"}})


if __name__ == "__main__":
    unittest.main()
