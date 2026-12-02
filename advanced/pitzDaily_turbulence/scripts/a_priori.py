#!/usr/bin/env python3
"""Fase I (a priori): ¿la malla sirve para una LES?   ([C], Sec. 8.9.2; parte 4)

Qué hace
--------
1. Lee k y epsilon (u omega) de la ÚLTIMA solución del RANS.
2. Calcula en cada celda
       l0        = k^(3/2) / epsilon             escala de los remolinos energéticos
       Delta     = ancho de filtro, como lo calcula OpenFOAM (cubeRootVol):
                   3D: V^(1/3);   2D (una celda de espesor): sqrt(V / espesor)
       Delta_max = l0 / 5                         primera estimación de [C]
       f         = l0 / Delta                     hay que refinar donde f < 5
3. Escribe los campos  l0, DeltaLES y fLES  en el directorio de tiempo del RANS,
   para graficarlos en ParaView (filtro Threshold sobre fLES entre 0 y 5).
   El mismo campo fLES lo usa topoSet (fieldToCell) para refinar la malla.
4. Resume cuántas celdas fallan y dónde (pared / capa de corte / resto) y
   guarda la figura a_priori_f.png.

Uso
---
   python3 a_priori.py ../rans          (criterio f >= 5)
   python3 a_priori.py ../rans 8        (criterio más exigente)

Nota: junto a una pared l0 ~ kappa y / Cmu^(3/4) ~ 2.5 y, de modo que en la
primera celda f ~ 1 aunque se refine: el criterio no puede cumplirse ahí con
una LES que use la malla del RANS; es una zona para una LES resuelta en pared
(y+ ~ 1, mucho más fina) o con modelo de pared.
"""
import sys
import numpy as np
import foamio as fio

case = sys.argv[1] if len(sys.argv) > 1 else '../rans'
fcrit = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0

t = fio.latest_time(case)                     # último tiempo escrito por simpleFoam
mesh = fio.read_mesh(case)                    # centros C y volúmenes V de las celdas
k = fio.read_field(case, t, 'k')
try:
    eps = fio.read_field(case, t, 'epsilon')
except FileNotFoundError:                     # modelos k-omega: eps = Cmu k omega
    eps = 0.09 * k * fio.read_field(case, t, 'omega')
eps = np.maximum(eps, 1e-12)

l0 = k**1.5 / eps
Delta = fio.filter_width(case, mesh)
f = l0 / Delta

fio.write_scalar_field(case, t, 'l0', l0, '[0 1 0 0 0 0 0]')
fio.write_scalar_field(case, t, 'DeltaLES', Delta, '[0 1 0 0 0 0 0]')
fio.write_scalar_field(case, t, 'fLES', f)

V = mesh['V']; x, y = mesh['C'][:, 0], mesh['C'][:, 1]
bad = f < fcrit
print(f'Caso {case}, tiempo {t}: {mesh["ncell"]} celdas, malla {fio.mesh_dimension(case)}D')
print(f'Delta : {Delta.min()*1e3:.3f} a {Delta.max()*1e3:.3f} mm')
print(f'l0    : {np.percentile(l0, 5)*1e3:.2f} a {np.percentile(l0, 95)*1e3:.2f} mm (percentiles 5 y 95)')
print(f'f     : mín {f.min():.2f}, mediana {np.median(f):.2f}, máx {f.max():.1f}')
print(f'Celdas con f < {fcrit:g}: {bad.sum()} ({100*bad.mean():.1f} % de las celdas, '
      f'{100*V[bad].sum()/V.sum():.1f} % del volumen)')

# --- clasificación por región (sólo para el resumen) ---
yw = fio.wall_distance(case, mesh)           # distancia a la pared más cercana
cerca_pared = yw < 2e-3
capa_corte = (x > 0) & (x < 0.1) & (np.abs(y) < 4e-3) & ~cerca_pared
reg = {'a menos de 2 mm de una pared': cerca_pared,
       'capa de corte (0<x<100 mm, |y|<4 mm)': capa_corte,
       'resto del dominio': ~cerca_pared & ~capa_corte}
for r, m in reg.items():
    nb = (bad & m).sum()
    print(f'  {r:38s}: {nb:6d} celdas con f<{fcrit:g} ({100*nb/max(bad.sum(), 1):4.0f} % de las marcadas)')

# --- figura ---
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(11, 4.6), constrained_layout=True)
    sc = ax[0].scatter(x*1e3, y*1e3, c=np.log10(f), s=1.2, cmap='viridis', vmin=0, vmax=2)
    fig.colorbar(sc, ax=ax[0], label=r'$\log_{10} f$', pad=0.01)
    ax[0].set_title(r'$f=l_0/\Delta$, con $l_0=k^{3/2}/\varepsilon$ del RANS')
    ax[1].scatter(x[~bad]*1e3, y[~bad]*1e3, c='0.85', s=1)
    ax[1].scatter(x[bad]*1e3, y[bad]*1e3, c='tab:red', s=1.5, label=f'$f<{fcrit:g}$: refinar')
    ax[1].legend(loc='upper right', fontsize=8)
    for a in ax:
        a.set_xlabel('x (mm)'); a.set_ylabel('y (mm)')
    fig.savefig('a_priori_f.png', dpi=150)
    print('Figura: a_priori_f.png')
except ImportError:
    print('(matplotlib no está instalado: no se generó la figura)')
