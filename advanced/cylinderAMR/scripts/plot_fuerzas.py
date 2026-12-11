#!/usr/bin/env python3
"""Coeficientes aerodinámicos del cilindro: Cd(t), Cl(t), espectro y número de Strouhal.

Uso:   python3 scripts/plot_fuerzas.py [directorio_del_caso] [t_inicio]

  t_inicio : tiempo (s) a partir del cual se calculan las estadísticas, para
             descartar el transitorio de arranque (por defecto 1.0 s).

Lee postProcessing/forceCoeffs/*/coefficient.dat y las sondas de la estela.
Calcula:
  * Cd medio y Cl rms en [t_inicio, tfinal]
  * frecuencia de desprendimiento f (pico del espectro de Cl, con interpolación
    parabólica) y  St = f D / U
Notas de la geometría (controlDict): D = 0.1 m, U = 2 m/s, Aref = D*0.04 m2;
la sustentación es en z (el eje del cilindro está en y).

Resultados: results/fuerzas.png y results/fuerzas.txt
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import leer

D, U = 0.1, 2.0                                   # deben coincidir con system/controlDict
caso = sys.argv[1] if len(sys.argv) > 1 else '.'
t0 = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
os.makedirs(os.path.join(caso, 'results'), exist_ok=True)

nombres, a = leer.leer_tabla(os.path.join(caso, 'postProcessing', 'forceCoeffs'), 'coefficient.dat')
col = {n: i for i, n in enumerate(nombres)}
t, Cd, Cl = a[:, 0], a[:, col['Cd']], a[:, col['Cl']]
tf = t[-1]
if tf <= t0:
    t0 = 0.5 * tf
    print(f'AVISO: t_inicio >= tiempo final; se usa t_inicio = {t0:.2f} s')
m = t >= t0

# ---- estadísticas ----
Cd_med, Cl_rms = Cd[m].mean(), Cl[m].std()
# El paso de tiempo es variable (adjustTimeStep): se remuestrea a paso uniforme para la FFT
npts = int(np.clip((tf - t[m][0]) / np.median(np.diff(t[m])), 2048, 200000))
tu = np.linspace(t[m][0], tf, npts)
Clu = np.interp(tu, t[m], Cl[m])
dt = tu[1] - tu[0]
x = (Clu - Clu.mean()) * np.hanning(len(Clu))
nfft = 8 * len(x)                                  # relleno con ceros: afina la lectura del pico
E = np.abs(np.fft.rfft(x, nfft)) ** 2
f = np.fft.rfftfreq(nfft, dt)
k = 1 + np.argmax(E[1:])
if 1 <= k < len(E) - 1:                            # interpolación parabólica del pico
    y0, y1, y2 = np.log(E[k - 1:k + 2] + 1e-300)
    d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    fpico = (k + d) * (f[1] - f[0])
else:
    fpico = f[k]
St = fpico * D / U
T_dur = tf - t[m][0]
n_per = T_dur * fpico

txt = (f'Intervalo de estadísticas: {t[m][0]:.2f} - {tf:.2f} s ({n_per:.1f} periodos)\n'
       f'Cd medio     = {Cd_med:.3f}\n'
       f'Cl rms       = {Cl_rms:.3f}   (amplitud ~ {np.sqrt(2) * Cl_rms:.3f})\n'
       f'f desprend.  = {fpico:.3f} Hz\n'
       f'St = f D/U   = {St:.3f}\n')
if n_per < 5:
    txt += ('AVISO: menos de 5 periodos en el intervalo: la frecuencia y el Cd medio tienen '
            'incertidumbre alta; corra más tiempo o reduzca t_inicio.\n')
print(txt)
open(os.path.join(caso, 'results', 'fuerzas.txt'), 'w').write(txt)

# ---- figura ----
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
ax[0].plot(t, Cd, lw=1.0, color='#6F1D46')
ax[0].axvline(t0, color='gray', ls='--', lw=0.8)
ax[0].set_xlabel('t [s]'); ax[0].set_ylabel('$C_d$'); ax[0].set_title('Arrastre')
ax[0].set_ylim(0.5, 2.5)                           # el golpe inicial (Cd ~ 600) se recorta
ax[0].axhline(Cd_med, color='k', lw=0.6, ls=':')
ax[1].plot(t, Cl, lw=1.0, color='#00612F')
ax[1].axvline(t0, color='gray', ls='--', lw=0.8)
ax[1].set_xlabel('t [s]'); ax[1].set_ylabel('$C_l$'); ax[1].set_title('Sustentación (dirección z)')
ax[2].semilogy(f, E / E.max(), color='#212529', lw=1.0)
ax[2].axvline(fpico, color='#6F1D46', ls='--', lw=0.8)
ax[2].set_xlim(0, 4 * fpico)
ax[2].set_xlabel('f [Hz]'); ax[2].set_ylabel('espectro de $C_l$ (norm.)')
ax[2].set_title(f'$f$ = {fpico:.2f} Hz,  St = {St:.3f}')
for a_ in ax:
    a_.grid(True, alpha=0.3)
fig.tight_layout()
sal = os.path.join(caso, 'results', 'fuerzas.png')
fig.savefig(sal, dpi=150)
print('Guardado', sal)
