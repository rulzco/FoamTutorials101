#!/usr/bin/env python3
"""Residuales iniciales de U y p en función del tiempo.

Uso:   python3 scripts/plot_residuales.py [directorio_del_caso]

Lee postProcessing/solverInfo/*/solverInfo.dat (la escribe la function object
'solverInfo' de system/controlDict).  Para cada paso de tiempo guarda el
residual INICIAL (antes de resolver) de cada componente de U y de p.

Cómo leerlo: en un flujo con calle de vórtices el caso NUNCA converge a un
estado estacionario; los residuales de p oscilan (típicamente 1e-3 a 1e-2 con
el AMR activo: cada cambio de malla los perturba un poco) y los de U bajan y
se estabilizan.  Lo que importa es que se mantengan acotados y no crezcan; un
residual que sube sin parar indica inestabilidad (p. ej. Courant demasiado alto).

Resultado: results/residuales.png
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import leer

caso = sys.argv[1] if len(sys.argv) > 1 else '.'
os.makedirs(os.path.join(caso, 'results'), exist_ok=True)

nombres, a = leer.leer_tabla(os.path.join(caso, 'postProcessing', 'solverInfo'), 'solverInfo.dat')
col = {n: i for i, n in enumerate(nombres)}
t = a[:, 0]

fig, ax = plt.subplots(figsize=(8, 4.5))
for campo, estilo in [('Ux', '-'), ('Uy', '-'), ('Uz', '-'), ('p', '-')]:
    clave = f'{campo}_initial'
    if clave in col:
        ax.semilogy(t, np.maximum(a[:, col[clave]], 1e-16), estilo, lw=1.0, label=campo)

ax.set_xlabel('t [s]')
ax.set_ylabel('residual inicial')
ax.set_title('Residuales iniciales por paso de tiempo')
ax.grid(True, which='both', alpha=0.3)
ax.legend(ncol=4, loc='upper right')
fig.tight_layout()
sal = os.path.join(caso, 'results', 'residuales.png')
fig.savefig(sal, dpi=150)
print('Guardado', sal)
# Resumen en pantalla (último 20 % del registro)
n0 = int(0.8 * len(t))
for campo in ('Ux', 'Uy', 'Uz', 'p'):
    clave = f'{campo}_initial'
    if clave in col:
        print(f'  {campo}: residual inicial medio en el último 20 % = {a[n0:, col[clave]].mean():.2e}')
