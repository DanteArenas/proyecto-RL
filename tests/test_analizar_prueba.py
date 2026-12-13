"""Aplica pesos de validación sin ajustarlos al costo observado en prueba."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from analizar_prueba import aplicar_congeladas, calcular_factores
from test_comparar_h1 import caso


def entradas():
    r, s = caso('asc')
    base = deepcopy(r)
    for k in ('N', 'acuerdo', 'acierto', 'parametro'):
        base[k] = np.concatenate([r[k]] * 3, axis=0)
    base['familia'] = np.repeat(['sc', 'margen', 'asc'], 3)
    sb = deepcopy(s)
    sb.update(familias=np.array(['sc', 'margen', 'asc']), familia=base['familia'].copy(),
              parametro=base['parametro'].copy(), cubierto=np.ones((3, 3), dtype=bool),
              indices_interpolacion=np.concatenate([s['indices_interpolacion'] + 3*i for i in range(3)]),
              pesos_interpolacion=np.repeat(s['pesos_interpolacion'], 3, axis=0))
    resultados, selecciones = {'baselines': base}, {'baselines': sb}
    for nombre in ('dp', 'dp_n3'):
        r, s = caso('dp')
        r['familia'] = np.array([nombre] * 3)
        s['familia'] = r['familia'].copy()
        s['familias'] = np.array([nombre])
        resultados[nombre], selecciones[nombre] = r, s
    for r in resultados.values():
        r['conjunto'] = np.array('test')
        r['N'] = r['N'] * 2  # El costo en prueba no coincide con la calibración.
    return resultados, selecciones


class MezclasPruebaTests(unittest.TestCase):
    def test_pesos_fijos_y_costos_observados_sin_recalibrar(self):
        r, s = entradas()
        antes = deepcopy(s)
        with (patch('analisis.frontera_pareto', side_effect=AssertionError('No seleccionar')),
              patch('analisis.interpolar_presupuesto', side_effect=AssertionError('No interpolar'))):
            mezcla = aplicar_congeladas(r, s)
            factores = calcular_factores(mezcla, n_replicas=50)
        np.testing.assert_allclose(mezcla['costos'], np.tile([4, 8, 16], (5, 1)))
        for grupo in s:
            np.testing.assert_array_equal(s[grupo]['pesos_interpolacion'], antes[grupo]['pesos_interpolacion'])
        np.testing.assert_allclose(factores['delta'][0], .25)
        np.testing.assert_allclose(factores['intervalos_95'][0], .25)
        np.testing.assert_allclose(factores['delta'][1], 0)
        np.testing.assert_array_equal(factores['veredicto'][1], ['respaldada'] * 3)

    def test_rechaza_cambio_de_pareo_o_de_identidad(self):
        r, s = entradas()
        r['dp']['secuencias'][0, 0, 0] = -1
        with self.assertRaises(ValueError):
            aplicar_congeladas(r, s)
        r, s = entradas()
        s['dp']['parametro'][0] = 99
        with self.assertRaises(ValueError):
            aplicar_congeladas(r, s)

    def test_cobertura_fijada_en_validacion_no_se_inventa(self):
        r, s = entradas()
        s['dp_n3']['cubierto'][0, 2] = False
        mezcla = aplicar_congeladas(r, s)
        factores = calcular_factores(mezcla, n_replicas=10)
        self.assertFalse(factores['cubierto'][1, 2])
        self.assertEqual(factores['veredicto'][1, 2], 'sin_cobertura')
        self.assertTrue(np.isnan(mezcla['costos'][4, 2]))


if __name__ == '__main__':
    unittest.main()
