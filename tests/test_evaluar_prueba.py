"""Barreras previas a prueba y ejecución de políticas ya guardadas."""

import io
from contextlib import redirect_stderr
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from evaluar_prueba import evaluar_guardadas, main
from sim import trayectorias


class PruebaTests(unittest.TestCase):
    def test_no_abre_banco_si_falta_o_cambia_una_seleccion(self):
        for cambiado in (False, True):
            with self.subTest(cambiado=cambiado), tempfile.TemporaryDirectory() as tmp:
                carpeta = Path(tmp)
                np.savez(carpeta / 'h1_val.npz', seleccion_baselines_sha256='0' * 64)
                np.savez(carpeta / 'h2_val.npz', seleccion_n3_sha256='0' * 64)
                if cambiado:
                    (carpeta / 'baselines_val_seleccion.npz').write_bytes(b'cambio')
                argv = ['evaluar_prueba.py', '--validacion', tmp, '--salida-dir', str(carpeta / 'prueba')]
                with (patch('sys.argv', argv), patch('evaluar_prueba.cargar_banco') as abrir,
                      self.assertRaises((ValueError, FileNotFoundError))):
                    main()
                abrir.assert_not_called()
                self.assertFalse((carpeta / 'prueba').exists())

    def test_no_sobrescribe_una_ejecucion_existente(self):
        with tempfile.TemporaryDirectory() as tmp:
            with (patch('sys.argv', ['evaluar_prueba.py', '--salida-dir', tmp]),
                  patch('evaluar_prueba.verificar_congelacion') as verificar,
                  redirect_stderr(io.StringIO()), self.assertRaises(SystemExit)):
                main()
            verificar.assert_not_called()

    def test_recupera_dp_sin_estimar_resolver_ni_seleccionar(self):
        banco = {'answers': np.array([[0, 1, -1]]), 'ref': np.array([0]),
                 'correcta': np.array([[True, False, False]])}
        estados = trayectorias(np.array([[[0, 0, -1], [-1, 0, 1]]]))
        for familia, campos, claves in [
            ('dp', ['n1', 'n2', 'n'], [[0, 0, 0], [1, 0, 1]]),
            ('dp_n3', ['n1', 'n2', 'n3', 'n'], [[0, 0, 0, 0], [1, 0, 0, 1]])]:
            fuente = {'familia': np.array([familia]), 'parametro': np.array([.1]),
                      'campos_estado': np.array([campos]), 'nmax': np.array(3),
                      'estados_modelo': np.array([claves]), 'acciones_modelo': np.array([[False, True]])}
            with (patch('dp.estimar_modelo', side_effect=AssertionError('No estimar')),
                  patch('dp.resolver_dp', side_effect=AssertionError('No resolver')),
                  patch('analisis.frontera_pareto', side_effect=AssertionError('No seleccionar')),
                  patch('analisis.interpolar_presupuesto', side_effect=AssertionError('No interpolar'))):
                r = evaluar_guardadas(banco, np.array([0]), estados, fuente)
            np.testing.assert_array_equal(r['N'], [[[1, 2]]])
            np.testing.assert_array_equal(r['sin_datos'], [[[False, True]]])
            np.testing.assert_array_equal(r['parametro'], fuente['parametro'])


if __name__ == '__main__':
    unittest.main()
