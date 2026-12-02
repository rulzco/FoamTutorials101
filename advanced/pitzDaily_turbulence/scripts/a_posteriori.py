#!/usr/bin/env python3
"""Fase II (a posteriori): ¿la LES resolvió al menos el 80 % de k?   ([C], Sec. 8.9.2)

Requisitos: la LES se corrió con el function object 'promedios' (fieldAverage)
de system/controlDict, que escribe en cada tiempo de escritura
    UMean        velocidad media
    UPrime2Mean  <u_i' u_j'> RESUELTO (symmTensor: XX XY XZ YY YZ ZZ), m2/s2
    kMean        <k_sgs>, energía de subescala promediada (modelo dynamicKEqn)

Qué hace
--------
1. k_res = 0.5 (XX + YY + ZZ)            [C], Ec. (8.27) -- SIN elevar al cuadrado
2. fr    = k_res / (k_res + k_sgs)       fracción resuelta
3. Escribe kRes y fracRes en el último tiempo (ParaView: Threshold fracRes < 0.8)
4. Resume cuántas celdas no llegan al 80 %, valores en las sondas, y figura.
   Con --errata calcula también la expresión impresa en [C], Fig. 8.18
   (con cuadrados) para ver cuánto cambia la conclusión.

Uso
---
   python3 a_posteriori.py ../les            (último tiempo escrito)
   python3 a_posteriori.py ../les 0.15       (un tiempo dado)
   python3 a_posteriori.py ../les --errata

Avisos
------
* En la malla 2D, w' = 0 por construcción (no hay dirección z): ZZ = 0 y la
  turbulencia resuelta es bidimensional. El número sale, pero la física no es
  la de una LES; compárese con la malla 3D.
* El promedio debe haber acumulado suficiente tiempo: repita el cálculo con dos
  tiempos (p. ej. 0.10 y 0.15 s); si fracRes cambia, falta promediar.
"""
import sys
import numpy as np
import foamio as fio

args = [a for a in sys.argv[1:] if not a.startswith('--')]
errata = '--errata' in sys.argv
case = args[0] if args else '../les'
t = args[1] if len(args) > 1 else fio.latest_time(case)

mesh = fio.read_mesh(case)
R = fio.read_field(case, t, 'UPrime2Mean')            # (N, 6): XX XY XZ YY YZ ZZ
ksgs = fio.read_field(case, t, 'kMean')
if R.ndim == 1:                                       # campo uniforme (p. ej. sin promediar aún)
    R = np.tile(R, (mesh['ncell'], 1))
if ksgs.size == 1:
    ksgs = np.full(mesh['ncell'], ksgs.item())
XX, YY, ZZ = R[:, 0], R[:, 3], R[:, 5]

kres = 0.5 * (XX + YY + ZZ)                           # [C], Ec. (8.27)
frac = kres / np.maximum(kres + ksgs, 1e-30)
fio.write_scalar_field(case, t, 'kRes', kres, '[0 2 -2 0 0 0 0]')
fio.write_scalar_field(case, t, 'fracRes', frac)

V = mesh['V']; x, y = mesh['C'][:, 0], mesh['C'][:, 1]
act = (kres + ksgs) > 1e-3 * np.max(kres + ksgs)      # ignora zonas sin turbulencia (corriente de entrada)
bad = act & (frac < 0.8)
print(f'Caso {case}, tiempo {t}: {mesh["ncell"]} celdas, malla {fio.mesh_dimension(case)}D')
print(f'k_res: máx {kres.max():.4g} m2/s2;  k_sgs: máx {ksgs.max():.4g} m2/s2')
print(f'Fracción resuelta (celdas con turbulencia): mediana {np.median(frac[act]):.3f}, '
      f'percentil 5 {np.percentile(frac[act], 5):.3f}')
print(f'Celdas con fracción < 0.8: {bad.sum()} ({100*bad.sum()/act.sum():.1f} % de las turbulentas, '
      f'{100*V[bad].sum()/V[act].sum():.1f} % de su volumen)')
yw = fio.wall_distance(case, mesh)
print(f'  de ellas, a menos de 2 mm de una pared: {(bad & (yw < 2e-3)).sum()}')
if fio.mesh_dimension(case) == 2:
    print('  AVISO: malla 2D -> ZZ = 0; la turbulencia resuelta es bidimensional.')

if errata:
    kE = 0.5 * (XX**2 + YY**2 + ZZ**2)                # expresión impresa en [C], Fig. 8.18
    fE = kE / np.maximum(kE + ksgs, 1e-30)
    badE = act & (fE < 0.8)
    print(f'Con la expresión de [C], Fig. 8.18 (cuadrados, m4/s4): {badE.sum()} celdas < 0.8 '
          f'(frente a {bad.sum()}); cambia el veredicto en {(badE != bad).sum()} celdas.')

# valores en las sondas de controlDict
try:
    _, _, pos = fio.read_probes(case, 'sondas', 'U')
    print('Sondas:   x (mm)   y (mm)    k_res     k_sgs   fracción')
    for i, p in enumerate(pos):
        c = fio.nearest_cell(mesh, p)
        print(f'  S{i+1}    {p[0]*1e3:7.1f}  {p[1]*1e3:7.1f}  {kres[c]:8.4f}  {ksgs[c]:8.4f}   {100*frac[c]:5.1f} %')
except (FileNotFoundError, ValueError):
    pass

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(11, 4.6), constrained_layout=True)
    sc = ax[0].scatter(x*1e3, y*1e3, c=np.where(act, frac, np.nan), s=1.2, cmap='RdYlGn', vmin=0.5, vmax=1)
    fig.colorbar(sc, ax=ax[0], label=r'$k_{res}/(k_{res}+k_{sgs})$', pad=0.01)
    ax[0].set_title(f'Fracción de $k$ resuelta, t = {t} s')
    ax[1].scatter(x[~bad]*1e3, y[~bad]*1e3, c='0.85', s=1)
    ax[1].scatter(x[bad]*1e3, y[bad]*1e3, c='tab:red', s=1.5, label='< 80 %: refinar')
    ax[1].legend(loc='upper right', fontsize=8)
    for a in ax:
        a.set_xlabel('x (mm)'); a.set_ylabel('y (mm)')
    fig.savefig('a_posteriori_frac.png', dpi=150)
    print('Figura: a_posteriori_frac.png')
except ImportError:
    pass
