#!/usr/bin/env python3
"""PDF, momentos y correlación de la velocidad en una sonda de la LES   (parte 1)

Lee la serie de tiempo de U que escribe el function object 'sondas'
(postProcessing/sondas/<t0>/U), descarta el transitorio y calcula:

  * descomposición de Reynolds:  U = <u>,  u' = u - U
  * varianza, rms, intensidad u'/U, asimetría S y curtosis K (gaussiana: S=0, K=3)
  * histograma y PDF:  H = Nc/N,  B = Nc/(N dc);  comprobación  sum(B dc) = 1
  * comparación con la gaussiana de la misma media y varianza
  * PDF conjunta u'-v', covarianza <u'v'> y coeficiente de correlación rho_uv
  * escala integral de tiempo T_int (integral de la autocorrelación hasta su
    primer cero) y número de muestras INDEPENDIENTES  N_ind ~ T / (2 T_int);
    con él, la variabilidad de la media y de la varianza ([G], Ecs. 2.54, 2.61)

Uso
---
   python3 pdf_sonda.py ../les            (sonda 3, componente x)
   python3 pdf_sonda.py ../les 5 x        (sonda S5, u)
   python3 pdf_sonda.py ../les 2 y 0.06   (sonda S2, v, descartando t < 0.06 s)
Si no se da el tiempo inicial, se usa tPromedio de system/controlDict.
"""
import sys
import numpy as np
import foamio as fio

case = sys.argv[1] if len(sys.argv) > 1 else '../les'
isonda = int(sys.argv[2]) if len(sys.argv) > 2 else 3          # S1..S8 (base 1)
comp = sys.argv[3] if len(sys.argv) > 3 else 'x'
t0 = float(sys.argv[4]) if len(sys.argv) > 4 else fio.read_control_entry(case, 'tPromedio', 0.0)
ic = 'xyz'.index(comp)

t, U, ppos = fio.read_probe(case, 'U', isonda)                 # S1..S6 en 'sondas'; S7, S8 en 'sondas2'
m = t >= t0
t, U = t[m], U[m, :]                                           # (Nt, 3)
dt = np.median(np.diff(t))
N, T = len(t), t[-1] - t[0]
u = U[:, ic]

# ---- 1. descomposición de Reynolds y momentos ----
Umed = u.mean()
up = u - Umed                                                  # fluctuación
var = np.mean(up**2)
rms = np.sqrt(var)
S = np.mean(up**3) / var**1.5                                  # asimetría
K = np.mean(up**4) / var**2                                    # curtosis
Uconv = np.linalg.norm(U.mean(axis=0))                         # |U| medio para la intensidad
print(f'Sonda S{isonda} en {ppos} m, componente {comp}; {N} muestras, '
      f'{t[0]:.4f} a {t[-1]:.4f} s (T = {T:.4f} s, dt = {dt:.2e} s)')
print(f'  media U = {Umed:.4f} m/s   varianza = {var:.5f} m2/s2   rms = {rms:.4f} m/s')
print(f'  rms/|U| = {100*rms/max(Uconv, 1e-12):.1f} %   S = {S:.3f}   K = {K:.3f}   (gaussiana: 0 y 3)')

# ---- 4. escala integral y muestras independientes ----
nmax = min(N // 2, int(0.05 / dt))                             # autocorrelación hasta 50 ms
ac = np.array([np.mean(up[:N-l] * up[l:]) for l in range(nmax)]) / var
z = np.argmax(ac <= 0) if np.any(ac <= 0) else nmax
Tint = np.trapezoid(ac[:z], dx=dt)
Nind = T / (2 * Tint)
eps_med = rms / abs(Umed) / np.sqrt(Nind) if abs(Umed) > 1e-9 else np.nan
eps_var = np.sqrt((np.mean(up**4) - var**2) / var**2 / Nind)

# ---- 2. histograma -> PDF ----
# El número de ventanas se elige con las muestras INDEPENDIENTES (no con N): una serie
# de 10^4 puntos muy correlacionados equivale a unas decenas de datos independientes,
# y un histograma de 80 ventanas con tan pocos datos sale dentado y engañoso.
nb = int(np.clip(np.sqrt(Nind), 6, 40))                        # número de ventanas
edges = np.linspace(up.min(), up.max(), nb + 1)
dc = edges[1] - edges[0]                                       # ancho de ventana
Nc, _ = np.histogram(up, edges)
H = Nc / N                                                     # histograma (suma 1)
B = Nc / (N * dc)                                              # PDF (área 1)
cen = 0.5 * (edges[1:] + edges[:-1])
gauss = np.exp(-cen**2 / (2 * var)) / np.sqrt(2 * np.pi * var)
print(f'  histograma: {nb} ventanas de {dc:.4f} m/s;  sum(H) = {H.sum():.4f};  sum(B dc) = {(B*dc).sum():.4f}')
print(f'  T_int = {Tint*1e3:.3f} ms  ->  N_ind ~ T/(2 T_int) = {Nind:.0f} muestras independientes (de {N})')
print(f'  variabilidad: media {100*eps_med:.2f} %   varianza {100*eps_var:.1f} %')
print(f'  para 5 % en la varianza harían falta ~{(np.mean(up**4)-var**2)/var**2/0.05**2:.0f} muestras independientes')
sigS, sigK = np.sqrt(6 / Nind), np.sqrt(24 / Nind)             # incertidumbre de S y K si fuera gaussiana
print(f'  incertidumbre de S y K con N_ind = {Nind:.0f}: +-{sigS:.2f} y +-{sigK:.2f}')
if Nind < 100:
    print('  AVISO: menos de 100 muestras independientes: S, K, las colas de la PDF y la PDF'
          ' conjunta NO son fiables.  Alargue el cálculo (endTime) o interprete solo los'
          ' momentos de orden 1 y 2.')

# ---- 3. correlación con la otra componente del plano ----
j = 1 if ic == 0 else 0
w = U[:, j] - U[:, j].mean()
cov = np.mean(up * w)
rho = cov / np.sqrt(var * np.mean(w**2))
print(f'  <{comp}\'{"xyz"[j]}\'> = {cov:.5f} m2/s2   rho = {rho:.3f}')

# ---- figura ----
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    a = ax[0, 0]
    a.plot(t, u, lw=0.5, color='tab:purple'); a.axhline(Umed, color='k', ls='--', label=f'media {Umed:.3f}')
    a.set_xlabel('t (s)'); a.set_ylabel(f'u_{comp} (m/s)'); a.legend(); a.set_title(f'Serie de tiempo, sonda S{isonda}')
    a = ax[0, 1]
    a.bar(cen, B, width=dc, color='tab:purple', alpha=0.4, label='histograma normalizado (PDF)')
    a.plot(cen, gauss, 'g', label='gaussiana, misma varianza')
    a.set_xlabel(f"u'_{comp} (m/s)"); a.set_ylabel('B (s/m)'); a.legend(fontsize=8)
    a.set_title(f'PDF: S = {S:.2f}, K = {K:.2f}  (N_ind = {Nind:.0f})')
    a = ax[1, 0]
    ok = B > 0
    a.semilogy(cen[ok] / rms, B[ok] * rms, 'o', ms=3, color='tab:purple', label='LES')
    a.semilogy(cen / rms, gauss * rms, 'g', label='gaussiana')
    a.set_xlabel(r"$u'/\sigma$"); a.set_ylabel(r'$B\,\sigma$'); a.legend(fontsize=8); a.set_title('Colas (escala log)')
    a = ax[1, 1]
    nb2 = int(np.clip(np.sqrt(Nind) / 2, 5, 25))                 # rejilla gruesa si hay pocos datos
    h2, xe, ye = np.histogram2d(up, w, bins=nb2, density=True)
    a.contourf(0.5*(xe[1:]+xe[:-1]), 0.5*(ye[1:]+ye[:-1]), h2.T, levels=12, cmap='Purples')
    a.set_xlabel(f"u'_{comp}"); a.set_ylabel(f"u'_{'xyz'[j]}"); a.set_title(rf'PDF conjunta, $\rho$ = {rho:.2f}  ({nb2}x{nb2} ventanas)')
    fig.savefig(f'pdf_S{isonda}_{comp}.png', dpi=150)
    print(f'Figura: pdf_S{isonda}_{comp}.png')
except ImportError:
    pass
