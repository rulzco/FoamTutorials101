#!/usr/bin/env python3
"""Espectro de energía en una sonda de la LES, paso a paso   (parte 1, "Cómo se construye el espectro")

Sigue la receta de las diapositivas:
  1. Muestreo: f_s = 1/dt (la sonda escribe cada paso); Nyquist = f_s/2.
  2. Quitar la media:  u' = u - U.
  3. Hipótesis de Taylor:  kappa = 2 pi f / U_c,  con U_c la velocidad media
     LOCAL en la sonda. Sólo vale si u'/U_c es pequeño (~< 0.1-0.2): el script
     lo avisa. En la burbuja de recirculación (U_c ~ 0) NO vale; ahí use el
     espectro en frecuencia.
  4. Segmentar (n puntos, 50 % de traslape), ventana de Hann w_m = sin^2(pi m/n),
     transformada discreta de Fourier de cada segmento.
  5. E_f(f_p) = 2 |u_p|^2 / (f_s sum w^2)   (unilateral)  y promedio de segmentos;
     el error relativo de cada punto es ~ 1/sqrt(n_seg).
  6. E11(kappa) = U_c/(2 pi) E_f(f).
  7. Parseval: integral de E11 dkappa = varianza de u'.
  8. Gráfica log-log con:
       - la recta -5/3 ajustada en el intervalo [fmin, fmax] dado (subintervalo
         inercial) y la estimación de epsilon con E11 = C1 eps^(2/3) kappa^(-5/3),
         C1 = 0.49  ->  eps = (E11 kappa^(5/3)/C1)^(3/2);
       - una recta -3 de referencia (turbulencia 2D, cascada de enstrofía);
       - el corte de la malla kappa_c = pi/Delta en la celda de la sonda
         (si se puede leer la malla) y el de "4 celdas por remolino", pi/(2 Delta).

Uso
---
   python3 espectro_sonda.py ../les                 (sonda 3, u)
   python3 espectro_sonda.py ../les 2 x 300 3000    (S2; ajuste -5/3 entre 300 y 3000 Hz)
   python3 espectro_sonda.py ../les 2 x 300 3000 4096   (segmentos de 4096 puntos)
El tiempo inicial es tPromedio de system/controlDict.
"""
import sys
import numpy as np
import foamio as fio

case = sys.argv[1] if len(sys.argv) > 1 else '../les'
isonda = int(sys.argv[2]) if len(sys.argv) > 2 else 3
comp = sys.argv[3] if len(sys.argv) > 3 else 'x'
fmin = float(sys.argv[4]) if len(sys.argv) > 4 else None
fmax = float(sys.argv[5]) if len(sys.argv) > 5 else None
nseg_pts = int(sys.argv[6]) if len(sys.argv) > 6 else 2048
t0 = fio.read_control_entry(case, 'tPromedio', 0.0)
C1 = 0.49                                   # constante de Kolmogorov 1D (= 18/55 x 1.5)

# ---- pasos 1 y 2: serie, muestreo y fluctuación ----
t, U, ppos = fio.read_probe(case, 'U', isonda)       # S1..S6 en 'sondas'; S7, S8 en 'sondas2'
pos = [None] * (isonda - 1) + [ppos]                 # compatibilidad con pos[isonda-1]
m = t >= t0
t, U = t[m], U[m, :]
u = U[:, 'xyz'.index(comp)]
dt = np.median(np.diff(t)); fs = 1.0 / dt
up = u - u.mean()
var = up.var()
Uc = np.linalg.norm(U.mean(axis=0))         # velocidad de convección local
Iloc = np.sqrt(var) / max(Uc, 1e-12)
print(f'Sonda S{isonda} {pos[isonda-1]} m, comp. {comp}: {len(u)} muestras, f_s = {fs:.0f} Hz, '
      f'Nyquist = {fs/2:.0f} Hz')
print(f'  U_c = {Uc:.3f} m/s, varianza = {var:.5f} m2/s2, u\'/U_c = {100*Iloc:.1f} %')
taylor_ok = Iloc < 0.2 and Uc > 0.5
if not taylor_ok:
    print('  AVISO: u\'/U_c grande o U_c pequeña: la hipótesis de Taylor no es válida aquí;'
          ' interprete sólo E_f(f).')

# ---- paso 4: segmentos, ventana de Hann y DFT ----
n = min(nseg_pts, len(up))
paso = n // 2                                         # traslape de 50 %
w = np.sin(np.pi * np.arange(n) / n) ** 2             # Hann
inicios = range(0, len(up) - n + 1, paso)
P = []
for s in inicios:
    seg = up[s:s + n]
    seg = seg - seg.mean()
    X = np.fft.rfft(w * seg)                          # u_p = sum w_m u'_m e^{-2 pi i p m / n}
    P.append(np.abs(X) ** 2)
nseg = len(P)
# ---- paso 5: densidad espectral unilateral, promedio de segmentos ----
Ef = 2 * np.mean(P, axis=0) / (fs * np.sum(w ** 2))
Ef[0] /= 2
if n % 2 == 0:
    Ef[-1] /= 2                                       # p = 0 y p = n/2 no se duplican
f = np.fft.rfftfreq(n, dt)
df = f[1]
if nseg < 20:
    print(f'  AVISO: solo {nseg} segmentos: espectro ruidoso y pendiente poco fiable.  Alargue el cálculo'
          f' (endTime) o use segmentos más cortos (6.º argumento); df crecerá.')
print(f'  segmentos: {nseg} de {n} puntos ({n*dt*1e3:.1f} ms), df = {df:.2f} Hz, '
      f'error por punto ~ 1/sqrt({nseg}) = {100/np.sqrt(nseg):.0f} %')

# ---- paso 6: frecuencia -> número de onda (Taylor) ----
kap = 2 * np.pi * f / max(Uc, 1e-12)
E11 = Uc / (2 * np.pi) * Ef

# ---- paso 7: Parseval ----
print(f'  Parseval: integral E_f df = {np.trapezoid(Ef, f):.5f}  vs varianza {var:.5f} '
      f'({100*(np.trapezoid(Ef, f)/var-1):+.1f} %)')
if np.trapezoid(Ef, f) < 0.95 * var:
    print(f'    el faltante es energía a f < df = {df:.1f} Hz (escalas mayores que un segmento):'
          ' segmentos más largos lo reducen, a costa de menos segmentos y más ruido.')
try:                                                  # comprobación independiente con scipy
    from scipy.signal import welch
    fw, Pw = welch(up, fs=fs, window='hann', nperseg=n, noverlap=paso, detrend='constant')
    print(f'  scipy.signal.welch: diferencia máxima relativa {np.max(np.abs(Pw[1:-1]/Ef[1:-1]-1)):.1e}')
except ImportError:
    pass

# ---- ajuste -5/3 y epsilon ----
eps_est = None
if fmin and fmax:
    sel = (f >= fmin) & (f <= fmax)
    pend = np.polyfit(np.log(f[sel]), np.log(Ef[sel]), 1)[0]
    nivel = np.exp(np.mean(np.log(E11[sel] * kap[sel] ** (5 / 3))))   # pendiente fija -5/3
    eps_est = (nivel / C1) ** 1.5
    print(f'  ajuste {fmin:g}-{fmax:g} Hz: pendiente = {pend:.2f} (-5/3 = -1.67; 2D: -3)')
    if taylor_ok:
        nu = 1e-5
        print(f'  epsilon estimado = (E11 kappa^(5/3)/C1)^(3/2) = {eps_est:.3g} m2/s3;  '
              f'eta = (nu^3/eps)^(1/4) = {(nu**3/eps_est)**0.25*1e3:.3f} mm')

# ---- corte de la malla en la sonda ----
kc = None
try:
    mesh = fio.read_mesh(case)
    c = fio.nearest_cell(mesh, pos[isonda - 1])
    Delta = fio.filter_width(case, mesh)[c]
    kc = np.pi / Delta
    print(f'  Delta en la sonda = {Delta*1e3:.3f} mm -> kappa_c = pi/Delta = {kc:.0f} rad/m '
          f'(f_c = kappa_c U_c/2pi = {kc*Uc/(2*np.pi):.0f} Hz)')
    f_ef = Uc / (6 * Delta)
    print(f'  intervalo efectivo de la LES (lambda >= 6 Delta): f <= U_c/(6 Delta) = {f_ef:.0f} Hz;'
          f' el -5/3 solo puede esperarse por debajo de esa frecuencia')
    if fmax and fmax > f_ef:
        print(f'  AVISO: la ventana de ajuste llega a {fmax:g} Hz > {f_ef:.0f} Hz: incluye la zona'
              f' disipativa de la malla y dará una pendiente más empinada que -5/3.')
except Exception as e:
    print('  (no se pudo leer la malla para kappa_c:', e, ')')

# ---- figura ----
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    a = ax[0]
    a.loglog(f[1:], Ef[1:], color='tab:purple', lw=1, label=f'$E_f$ ({nseg} segmentos)')
    a.axvline(fs / 2, color='k', ls=':', lw=0.8); a.text(fs/2, Ef[1], ' Nyquist', fontsize=8)
    a.set_xlabel('f (Hz)'); a.set_ylabel(r'$E_f$ (m$^2$/s$^2$/Hz)'); a.set_title(f'Espectro en frecuencia, S{isonda}')
    if fmin and fmax:
        ff = np.array([fmin, fmax])
        sel = (f >= fmin) & (f <= fmax)
        a0 = np.exp(np.mean(np.log(Ef[sel] * f[sel] ** (5 / 3))))
        a.loglog(ff, a0 * ff ** (-5 / 3), 'g--', lw=2, label='$-5/3$')
        a3 = np.exp(np.mean(np.log(Ef[sel] * f[sel] ** 3)))
        a.loglog(ff * [1, 3], a3 * (ff * [1, 3]) ** (-3), 'r:', lw=2, label='$-3$ (2D)')
    a.legend(fontsize=8)
    a = ax[1]
    a.loglog(kap[1:], E11[1:], color='tab:purple', lw=1, label='$E_{11}(\\kappa)$ (Taylor)')
    if eps_est:
        kk = 2 * np.pi * np.array([fmin, fmax]) / Uc
        a.loglog(kk, C1 * eps_est ** (2 / 3) * kk ** (-5 / 3), 'g--', lw=2,
                 label=rf'$C_1\varepsilon^{{2/3}}\kappa^{{-5/3}}$, $\varepsilon$={eps_est:.3g}')
    if kc:
        a.axvline(kc, color='tab:red', ls='--', lw=1, label=r'$\kappa_c=\pi/\Delta$')
        a.axvline(kc / 2, color='tab:orange', ls=':', lw=1, label=r'$\pi/(2\Delta)$ (4 celdas)')
    a.set_xlabel(r'$\kappa$ (rad/m)'); a.set_ylabel(r'$E_{11}$ (m$^3$/s$^2$)')
    a.set_title('Espectro en número de onda' + ('' if taylor_ok else ' (Taylor NO válida)'))
    a.legend(fontsize=8)
    fig.savefig(f'espectro_S{isonda}_{comp}.png', dpi=150)
    print(f'Figura: espectro_S{isonda}_{comp}.png')
except ImportError:
    pass
