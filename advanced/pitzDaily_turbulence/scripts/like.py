#!/usr/bin/env python3
"""Algoritmo LIKE: condiciones de entrada para los modelos k-epsilon y k-omega.

    L  ->  I  ->  k  ->  epsilon, omega          (Longitud, Intensidad, K, Epsilon)

1. L  : escala de longitud de los remolinos que entran.  Si no se conoce,
        se estima con el diámetro hidráulico:  L = 0.07 Dh  ([V], Sec. 3.7.2).
2. I  : intensidad turbulenta,  I = u'/U  (u' = sqrt(2k/3)).
        Orientación: 1 % (flujo muy limpio) - 5 % (típico) - 10 % o más
        (aguas abajo de rejillas, ventiladores, mezcla intensa).
3. k  : k = 1.5 (U I)^2          (se despeja de I = sqrt(2k/3)/U)
4. eps: eps   = Cmu^(3/4) k^(3/2) / L
   omg: omega = eps / (Cmu k) = k^(1/2) / (Cmu^(1/4) L)
   (¡no omega = eps/k! ver la nota de [V] en el apéndice de la parte 4)

Comprobaciones que imprime el script:
   nut = Cmu k^2/eps = k/omega  y el cociente nut/nu  (en flujos internos
   suele quedar entre ~1 y ~100; valores de 10^4 indican L o I exagerados);
   lt = k^(3/2)/eps = L / Cmu^(3/4) (la escala "de los remolinos energéticos";
   no confundir con L: difieren en el factor Cmu^(3/4) = 0.164).

Uso:
   python3 like.py --U 10 --I 0.05 --L 2.54e-3
   python3 like.py --U 10 --I 0.05 --Dh 0.0508          # L = 0.07 Dh
   python3 like.py ... --escribir ../rans/0/include/condicionesEntrada
"""
import argparse

CMU = 0.09


def like(U, I, L):
    """Devuelve k, epsilon, omega, nut y lt a partir de U (m/s), I (-) y L (m)."""
    k = 1.5 * (U * I) ** 2                       # paso K
    eps = CMU ** 0.75 * k ** 1.5 / L             # paso E
    omega = eps / (CMU * k)                      # = k^0.5 / (Cmu^0.25 L)
    nut = CMU * k ** 2 / eps                     # = k / omega
    lt = k ** 1.5 / eps                          # = L / Cmu^0.75
    return k, eps, omega, nut, lt


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--U', type=float, required=True, help='velocidad media de entrada, m/s')
    ap.add_argument('--I', type=float, required=True, help='intensidad turbulenta (0.05 = 5 %%)')
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--L', type=float, help='escala de longitud, m')
    g.add_argument('--Dh', type=float, help='diámetro hidráulico, m (se usa L = 0.07 Dh)')
    ap.add_argument('--nu', type=float, default=1e-5, help='viscosidad cinemática, m2/s (1e-5 en pitzDaily)')
    ap.add_argument('--escribir', metavar='ARCHIVO',
                    help='escribe un archivo #include para los 0/ de OpenFOAM')
    a = ap.parse_args()

    # paso L
    L = a.L if a.L is not None else 0.07 * a.Dh
    origenL = 'dada' if a.L is not None else f'0.07 Dh = 0.07 x {a.Dh:g}'
    k, eps, omega, nut, lt = like(a.U, a.I, L)

    print('Algoritmo LIKE')
    print(f'  L  (longitud)    = {L:.4e} m   ({origenL})')
    print(f'  I  (intensidad)  = {a.I:.4f}  ({100*a.I:.1f} %),  u\' = U I = {a.U*a.I:.4f} m/s')
    print(f'  k                = 1.5 (U I)^2              = {k:.6g} m2/s2')
    print(f'  epsilon          = Cmu^0.75 k^1.5 / L       = {eps:.6g} m2/s3')
    print(f'  omega            = eps / (Cmu k)            = {omega:.6g} 1/s')
    print('Comprobaciones')
    print(f'  nut = Cmu k^2/eps = {nut:.4e} m2/s;  nut/nu = {nut/a.nu:.1f}')
    print(f'  lt  = k^1.5/eps   = {lt:.4e} m  (= L / Cmu^0.75 = {L/CMU**0.75:.4e})')
    if not 0.1 < nut / a.nu < 1e3:
        print('  AVISO: nut/nu fuera del intervalo habitual; revise I y L.')

    if a.escribir:
        txt = f'''// Condiciones de entrada generadas por scripts/like.py (algoritmo LIKE)
//   L = {L:.6g} m ({origenL}),  I = {a.I:g},  U = {a.U:g} m/s
//   k = 1.5 (U I)^2,  epsilon = Cmu^0.75 k^1.5 / L,  omega = epsilon/(Cmu k)
//   nut/nu = {nut/a.nu:.1f}
Uinlet          uniform ({a.U:g} 0 0);
kInlet          uniform {k:.6g};
epsilonInlet    uniform {eps:.6g};
omegaInlet      uniform {omega:.6g};
'''
        open(a.escribir, 'w').write(txt)
        print(f'Escrito: {a.escribir}')


if __name__ == '__main__':
    main()
