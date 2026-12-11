# Flujo alrededor de un cilindro con refinamiento adaptativo (AMR) — OpenFOAM v2412 (ESI)

Caso didáctico: cilindro de diámetro D = 0.1 m en una corriente de U = 2 m/s,
ν = 9.09·10⁻⁴ m²/s → **Re = UD/ν ≈ 220** (calle de vórtices de von Kármán, laminar).
El dominio es pseudo-2D (2 celdas en y con paredes `slip`; el eje del cilindro es y,
la sustentación va en z).

## Uso rápido

```bash
source /opt/openfoam2412/etc/bashrc     # ajuste la ruta a su instalación
./Allrun                                # malla + corrida en serie + gráficas
./Allrun -parallel 4                    # igual, con 4 procesos
./Allclean                              # deja el caso limpio
paraFoam                                # o abrir case.foam
```

Resultados en `results/`: `residuales.png`, `fuerzas.png` (+ `fuerzas.txt`), `celdas_amr.png`.
Para recalcular una gráfica con otro intervalo: `python3 scripts/plot_fuerzas.py . 1.5`
(estadísticas desde t = 1.5 s).

## Qué cambió respecto al caso original

| Antes | Ahora |
|---|---|
| Campo de refinamiento con una function object `coded` (C++ compilado al vuelo) | Dos function objects **estándar** encadenadas: `grad` y `mag` (sin código) |
| `kinematicCloudProperties` (nube de partículas que `pimpleFoam` no usa) | Eliminada: el AMR no necesita la nube |
| `cache { grad(U); }` en `fvSolution` | Quitado: la function object `grad` falla con el caché activo |
| `p` con `object p_rgh` | `p` (presión cinemática) |
| `prepare.sh` | `Allrun`, `Allclean` |
| Sin posproceso | `forceCoeffs`, `solverInfo`, `probes` + scripts de graficación |
| Entrada uniforme (el desprendimiento tarda varios segundos en aparecer) | Entrada con una perturbación transversal de 0.15 s para romper la simetría |

## Cómo funciona el AMR en este caso

1. `system/controlDict` → `functions`: `gradU` calcula ∇U y `magGradU` calcula |∇U| (1/s).
   Ambos se ejecutan en cada paso y dejan el campo en el registro de la malla.
2. `constant/dynamicMeshDict`: `dynamicRefineFvMesh` revisa `magGradU` cada `refineInterval`
   pasos. Refina las celdas con `magGradU > lowerRefineLevel` y des-refina las que bajan de
   `unrefineLevel`. La banda entre ambos umbrales evita refinar y des-refinar en cada paso.
3. `maxRefinement 2`: como máximo 2 niveles sobre la malla inicial (cada nivel divide la celda
   por 2 en cada dirección). `maxCells` es el tope de celdas. `nBufferLayers` suaviza la transición.
4. `dumpLevel true` escribe el campo `cellLevel` (nivel de refinamiento de cada celda) para verlo en ParaView.
5. La malla inicial debe venir de `snappyHexMesh` (hexaedros + `cellLevel`/`pointLevel`);
   por eso `Allrun` ejecuta `snappyHexMesh -overwrite`.

## Ejercicios sugeridos para la clase

1. En ParaView, colorear por `cellLevel` y por `magGradU` en distintos instantes: ¿dónde refina y
   dónde des-refina el AMR? ¿Sigue a los vórtices?
2. Variar `lowerRefineLevel` (15, 30, 60) y comparar celdas, Cd medio, St y tiempo de cómputo.
3. Variar `maxRefinement` (1, 2, 3) y comparar St con el valor de la literatura (~0.19 a Re ≈ 200).
4. Comparar con una malla fija equivalente (comentar `dynamicMeshDict` y refinar a mano): ¿cuántas celdas y cuánto tiempo?
5. Probar otro indicador (por ejemplo la vorticidad con la function object `vorticity` + `mag`) y discutir la diferencia.

## Qué esperar y tiempos de cómputo

- La malla base tiene 14 196 celdas; en el primer paso el AMR ya la lleva a ~17 500 y crece al
  desarrollarse la estela (≈ 79 000 celdas hacia t = 0.7 s). `maxCells` (400 000) es el tope de seguridad.
- Con la perturbación de entrada, `Cl` empieza a oscilar de inmediato (periodo ~ 0.25–0.3 s); en la
  prueba hecha al preparar el caso la amplitud seguía creciendo en t = 0.7 s. El Cd medio y St solo
  son confiables cuando la oscilación se estabiliza: use `plot_fuerzas.py . t_inicio` con un `t_inicio`
  posterior al transitorio (p. ej. 1.5 s) y exija **al menos 5 periodos** en el intervalo (el script avisa).
- Referencia de la literatura a Re ≈ 200: St ≈ 0.19, Cd medio ≈ 1.3–1.4.
- **Tiempo:** en una máquina virtual con 2 núcleos, en serie, llegar a t = 0.7 s tomó ~13 min
  (la malla crece y el paso de tiempo es del orden de 1·10⁻⁴ s). La corrida completa a 3 s requiere
  bastante más: planee usar `./Allrun -parallel N` o bajar `endTime` a ~2 s para la clase.
  **La corrida completa a 3 s no se ejecutó al preparar el caso**, de modo que los valores finales de
  Cd, Cl y St deben obtenerse en su equipo.

## Notas

- Probado con OpenFOAM v2412 (ESI). Con OpenFOAM.org (Foundation) los nombres de las function objects
  y los formatos de `forceCoeffs`/`solverInfo` cambian: habría que adaptar `controlDict` y `scripts/leer.py`.
- Los scripts necesitan `python3` con `numpy` y `matplotlib`.
- La opción `./Allrun -parallel N` usa `decomposePar`/`reconstructPar` estándar; no se pudo probar en el entorno donde se preparó el caso (sin MPI funcional).
- Si la corrida se reinicia (`startFrom latestTime`), los scripts unen los directorios de `postProcessing` de cada reinicio.
