#!/usr/bin/env python3
"""Evolución del número de celdas con el refinamiento adaptativo (AMR).

Uso:   python3 scripts/plot_amr.py [directorio_del_caso] [log]

El log por defecto es log.pimpleFoam (lo escribe Allrun).  dynamicRefineFvMesh
imprime 'Refined from N0 to N1 cells.' cada vez que adapta la malla
(cada 'refineInterval' pasos).  Se grafica N1 contra el tiempo y se compara
con la malla inicial (primer N0) y con el tope 'maxCells'.

Resultado: results/celdas_amr.png
"""
import os
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import leer

caso = sys.argv[1] if len(sys.argv) > 1 else '.'
log = sys.argv[2] if len(sys.argv) > 2 else os.path.join(caso, 'log.pimpleFoam')
os.makedirs(os.path.join(caso, 'results'), exist_ok=True)

t, n = leer.leer_celdas_del_log(log)
n0 = None
with open(log, errors='replace') as fh:
    for linea in fh:
        m = re.search(r'Refined from (\d+) to', linea)
        if m:
            n0 = int(m.group(1))
            break

maxc = None
try:
    with open(os.path.join(caso, 'constant', 'dynamicMeshDict')) as fh:
        mm = re.search(r'^\s*maxCells\s+([0-9.e+]+)', fh.read(), re.M)
        maxc = float(mm.group(1)) if mm else None
except OSError:
    pass

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(t, n, lw=1.2, color='#6F1D46', label='celdas')
if n0:
    ax.axhline(n0, color='gray', ls='--', lw=0.8, label=f'primera adaptación ({n0})')
if maxc:
    ax.axhline(maxc, color='#00612F', ls=':', lw=1.0, label=f'maxCells ({maxc:.0f})')
ax.set_xlabel('t [s]'); ax.set_ylabel('número de celdas')
ax.set_title('Malla adaptativa: celdas en función del tiempo')
ax.grid(True, alpha=0.3); ax.legend()
fig.tight_layout()
sal = os.path.join(caso, 'results', 'celdas_amr.png')
fig.savefig(sal, dpi=150)
print(f'Guardado {sal}: de {n[0]} a {n[-1]} celdas (máx {n.max()}) entre t = {t[0]:.3g} y {t[-1]:.3g} s')
