"""Funciones de lectura de los archivos de postProcessing de OpenFOAM (v2412).

Los tres scripts de graficación usan este módulo.  Si la simulación se reinicia
(startFrom latestTime) OpenFOAM crea un directorio nuevo por reinicio
(postProcessing/<funcion>/0, .../0.5, ...): aquí se leen todos en orden y se
descartan las filas con tiempo repetido (gana la más reciente).
"""
import glob
import os
import re
import numpy as np


def _dirs_ordenados(base):
    """Subdirectorios de tiempo de postProcessing/<funcion>, ordenados por tiempo."""
    ds = [d for d in glob.glob(os.path.join(base, '*')) if os.path.isdir(d)]
    return sorted(ds, key=lambda d: float(os.path.basename(d)))


def _unir(bloques):
    """Une bloques (t, datos) de reinicios sucesivos: si el tiempo se repite, gana el último."""
    t = np.concatenate([b[0] for b in bloques])
    x = np.concatenate([b[1] for b in bloques])
    # mantener la última aparición de cada tiempo
    _, idx = np.unique(t[::-1], return_index=True)
    idx = len(t) - 1 - idx
    idx.sort()
    return t[idx], x[idx]


def leer_tabla(base, archivo):
    """Lee una tabla de columnas numéricas con cabecera '# ...' (coefficient.dat, solverInfo.dat).

    Devuelve (nombres_de_columnas, array 2-D).  Las columnas no numéricas
    (p. ej. el nombre del solver o 'true'/'false') se leen como NaN.
    """
    bloques, nombres = [], None
    for d in _dirs_ordenados(base):
        f = os.path.join(d, archivo)
        if not os.path.isfile(f):
            continue
        filas = []
        with open(f) as fh:
            for linea in fh:
                if linea.startswith('#'):
                    cab = linea[1:].split()
                    if cab and cab[0] == 'Time':      # última línea de cabecera = nombres
                        nombres = cab
                    continue
                campos = linea.split()
                fila = []
                for c in campos:
                    try:
                        fila.append(float(c))
                    except ValueError:
                        fila.append(np.nan)
                filas.append(fila)
        if filas:
            n = min(len(r) for r in filas)
            a = np.array([r[:n] for r in filas])
            bloques.append((a[:, 0], a))
    if not bloques:
        raise FileNotFoundError(f'No hay datos en {base}/*/{archivo}: ¿ya corrió el caso?')
    t, a = _unir(bloques)
    return nombres, a


def leer_sonda_vectorial(base, archivo='U'):
    """Lee postProcessing/sondas/*/U: devuelve (t, datos[nt, nsondas, 3])."""
    bloques = []
    for d in _dirs_ordenados(base):
        f = os.path.join(d, archivo)
        if not os.path.isfile(f):
            continue
        t, filas = [], []
        with open(f) as fh:
            for linea in fh:
                if linea.startswith('#'):
                    continue
                p = linea.replace('(', ' ').replace(')', ' ').split()
                v = np.array(p[1:], dtype=float).reshape(-1, 3)
                t.append(float(p[0]))
                filas.append(v)
        if t:
            bloques.append((np.array(t), np.array(filas)))
    if not bloques:
        raise FileNotFoundError(f'No hay sondas en {base}')
    return _unir(bloques)


def leer_celdas_del_log(log):
    """Evolución del número de celdas a partir del log de pimpleFoam.

    Cada vez que dynamicRefineFvMesh cambia la malla escribe
    'Refined from N0 to N1 cells.' (y 'Unrefined from ...' al des-refinar);
    el tiempo es el de la última línea 'Time = ...' anterior.
    Devuelve (t, ncells).
    """
    t_act, t, n = 0.0, [], []
    pat = re.compile(r'(?:Refined|Unrefined) from (\d+) to (\d+) cells')
    with open(log, errors='replace') as fh:
        for linea in fh:
            if linea.startswith('Time = '):
                try:
                    t_act = float(linea.split('=')[1])
                except ValueError:
                    pass
                continue
            m = pat.search(linea)
            if m:
                t.append(t_act)
                n.append(int(m.group(2)))
    if not t:
        raise FileNotFoundError(f'{log}: no hay líneas "Refined/Unrefined from ..." (¿AMR activo?)')
    return np.array(t), np.array(n)
