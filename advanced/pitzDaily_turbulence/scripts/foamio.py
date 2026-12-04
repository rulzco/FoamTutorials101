"""Lectura/escritura mínima de archivos ASCII de OpenFOAM (sin dependencias externas).

Sirve para mallas polyMesh y campos volScalarField / volVectorField /
volSymmTensorField escritos en ASCII (writeFormat ascii). Probado con
OpenFOAM v2412; el formato es el mismo en las versiones de openfoam.org.
"""
import os
import re
import numpy as np


def _strip_comments(txt):
    txt = re.sub(r'/\*.*?\*/', '', txt, flags=re.S)
    return re.sub(r'//[^\n]*', '', txt)


def _read_list(txt, start):
    """Lee una lista 'N ( ... )' a partir de 'start'; devuelve (cadena interior, fin)."""
    m = re.compile(r'(\d+)\s*\(').search(txt, start)
    i = m.end()
    depth, j = 1, i
    while depth:
        c = txt[j]
        if c == '(':
            depth += 1
        elif c == ')':
            depth -= 1
        j += 1
    return int(m.group(1)), txt[i:j - 1], j


def _points(case):
    txt = _strip_comments(open(os.path.join(case, 'constant/polyMesh/points')).read())
    n, body, _ = _read_list(txt, txt.index('}') + 1)
    p = np.array([list(map(float, s.split())) for s in re.findall(r'\(([^()]*)\)', body)])
    assert len(p) == n
    return p


def _faces(case):
    txt = _strip_comments(open(os.path.join(case, 'constant/polyMesh/faces')).read())
    n, body, _ = _read_list(txt, txt.index('}') + 1)
    f = [list(map(int, s.split())) for s in re.findall(r'\d+\s*\(([^()]*)\)', body)]
    assert len(f) == n
    return f


def _labels(case, name):
    txt = _strip_comments(open(os.path.join(case, 'constant/polyMesh', name)).read())
    n, body, _ = _read_list(txt, txt.index('}') + 1)
    a = np.array(body.split(), dtype=int)
    assert len(a) == n
    return a


def read_mesh(case):
    """Devuelve dict con centros (C), volúmenes (V) y número de celdas."""
    pts = _points(case)
    faces = _faces(case)
    own = _labels(case, 'owner')
    nei = _labels(case, 'neighbour')
    ncell = own.max() + 1
    # centro y área vectorial de cada cara (triangulación desde el centro geométrico)
    Cf = np.zeros((len(faces), 3))
    Sf = np.zeros((len(faces), 3))
    for k, f in enumerate(faces):
        p = pts[f]
        c0 = p.mean(axis=0)
        p1 = np.roll(p, -1, axis=0)
        tri = 0.5 * np.cross(p - c0, p1 - c0)
        a = np.linalg.norm(tri, axis=1)
        Sf[k] = tri.sum(axis=0)
        Cf[k] = ((p + p1 + c0) / 3 * a[:, None]).sum(axis=0) / max(a.sum(), 1e-300)
    # volumen por teorema de la divergencia: V = 1/3 sum(Cf . Sf)
    V = np.zeros(ncell)
    Cest = np.zeros((ncell, 3))
    cnt = np.zeros(ncell)
    np.add.at(Cest, own, Cf); np.add.at(cnt, own, 1)
    np.add.at(Cest, nei, Cf[:len(nei)]); np.add.at(cnt, nei, 1)
    Cest /= cnt[:, None]
    # pirámides cara-centro para volumen y centroide
    pv_own = np.einsum('ij,ij->i', Sf, Cf - Cest[own]) / 3
    C = np.zeros((ncell, 3))
    np.add.at(V, own, pv_own)
    np.add.at(C, own, pv_own[:, None] * (0.75 * Cf + 0.25 * Cest[own]))
    ni = np.arange(len(nei))
    pv_nei = -np.einsum('ij,ij->i', Sf[ni], Cf[ni] - Cest[nei]) / 3
    np.add.at(V, nei, pv_nei)
    np.add.at(C, nei, pv_nei[:, None] * (0.75 * Cf[ni] + 0.25 * Cest[nei]))
    C /= V[:, None]
    bbox = pts.min(axis=0), pts.max(axis=0)
    return dict(C=C, V=V, ncell=ncell, bbox=bbox, Cf=Cf, nInternal=len(nei))


def read_boundary(case):
    """Lista de parches: (nombre, tipo, startFace, nFaces)."""
    txt = _strip_comments(open(os.path.join(case, 'constant/polyMesh/boundary')).read())
    out = []
    for m in re.finditer(r'(\w+)\s*\{([^{}]*)\}', txt):
        body = m.group(2)
        t = re.search(r'type\s+(\w+)', body)
        s0 = re.search(r'startFace\s+(\d+)', body)
        n = re.search(r'nFaces\s+(\d+)', body)
        if t and s0 and n:
            out.append((m.group(1), t.group(1), int(s0.group(1)), int(n.group(1))))
    return out


def wall_distance(case, mesh):
    """Distancia de cada centro de celda a la cara de pared más cercana (aprox. por centros de cara)."""
    idx = [np.arange(s0, s0 + n) for _, t, s0, n in read_boundary(case) if t == 'wall']
    Cw = mesh['Cf'][np.concatenate(idx)]
    try:
        from scipy.spatial import cKDTree
        return cKDTree(Cw).query(mesh['C'])[0]
    except ImportError:                       # sin scipy: fuerza bruta por bloques
        d = np.empty(len(mesh['C']))
        for i in range(0, len(d), 2000):
            c = mesh['C'][i:i + 2000]
            d[i:i + 2000] = np.sqrt(((c[:, None, :] - Cw[None]) ** 2).sum(-1)).min(1)
        return d


def nearest_cell(mesh, point):
    """Índice de la celda cuyo centro está más cerca de 'point'."""
    return int(np.argmin(((mesh['C'] - np.asarray(point)) ** 2).sum(1)))


def read_probes(case, func, field):
    """Lee postProcessing/<func>/<t0>/<field> (une reinicios).
    Devuelve (t, datos, posiciones): datos (Nt, Nsondas) o (Nt, Nsondas, 3) para vectores."""
    base = os.path.join(case, 'postProcessing', func)
    dirs = sorted(os.listdir(base), key=float)
    T, D, pos = [], [], None
    for d in dirs:
        fn = os.path.join(base, d, field)
        if not os.path.exists(fn):
            continue
        P = []
        for line in open(fn):
            if line.startswith('#'):
                m = re.match(r'#\s*Probe\s+\d+\s*\(([^)]*)\)', line)
                if m:
                    P.append(list(map(float, m.group(1).split())))
                continue
            line = line.strip()
            if not line:
                continue
            t, rest = line.split(None, 1)
            if '(' in rest:      # vector o tensor: grupos entre paréntesis
                vals = [list(map(float, g.split())) for g in re.findall(r'\(([^)]*)\)', rest)]
            else:
                vals = list(map(float, rest.split()))
            T.append(float(t)); D.append(vals)
        pos = np.array(P) if P else pos
    T = np.array(T); D = np.array(D)
    T, iu = np.unique(T, return_index=True)          # quita tiempos repetidos al reiniciar
    return T, D[iu], pos


def probe_sets(case):
    """Objetos de sondas del caso, en orden: 'sondas' (S1..S6) y, si existe, 'sondas2' (S7, S8...)."""
    return [f for f in ('sondas', 'sondas2')
            if os.path.isdir(os.path.join(case, 'postProcessing', f))]


def all_probe_positions(case, field='U'):
    """Posiciones de todas las sondas (S1, S2, ...) concatenando los objetos disponibles."""
    P = []
    for f in probe_sets(case):
        P.extend(read_probes(case, f, field)[2].tolist())
    return np.array(P)


def read_probe(case, field, isonda):
    """Serie de la sonda S<isonda> (base 1), sin importar en qué objeto está.
    Devuelve (t, datos (Nt,) o (Nt,3), posición (3,)).  S1..S6 viven en 'sondas';
    S7 y siguientes en 'sondas2' (se añadieron al ampliar la práctica)."""
    k = isonda - 1
    for f in probe_sets(case):
        t, D, pos = read_probes(case, f, field)
        if k < D.shape[1]:
            return t, D[:, k], pos[k]
        k -= D.shape[1]
    raise ValueError(f'La sonda S{isonda} no existe en postProcessing/ (ver controlDict)')


def read_control_entry(case, key, default=None):
    """Lee un valor numérico simple de system/controlDict (p. ej. tPromedio, deltaT)."""
    txt = _strip_comments(open(os.path.join(case, 'system/controlDict')).read())
    m = re.search(r'^\s*' + key + r'\s+([-+0-9.eE]+)\s*;', txt, re.M)
    return float(m.group(1)) if m else default


def mesh_dimension(case):
    """2 si el caso tiene parches 'empty' (malla de una celda de espesor), 3 si no."""
    txt = open(os.path.join(case, 'constant/polyMesh/boundary')).read()
    return 2 if re.search(r'type\s+empty\s*;', txt) else 3


def latest_time(case):
    ts = []
    for d in os.listdir(case):
        try:
            ts.append((float(d), d))
        except ValueError:
            pass
    return max(ts)[1]


def read_field(case, time, name):
    """Campo interno: (N,) para escalares, (N,3) vectores, (N,6) symmTensor."""
    txt = _strip_comments(open(os.path.join(case, time, name)).read())
    m = re.search(r'internalField\s+uniform\s+([^;]+);', txt)
    if m:
        v = m.group(1).strip().strip('()').split()
        return np.array(list(map(float, v)))
    i = re.search(r'internalField\s+nonuniform\s+List<\w+>', txt).end()
    n, body, _ = _read_list(txt, i)
    if '(' in body:
        a = np.array([list(map(float, s.split())) for s in re.findall(r'\(([^()]*)\)', body)])
    else:
        a = np.array(body.split(), dtype=float)
    assert len(a) == n
    return a


def write_scalar_field(case, time, name, values, dims='[0 0 0 0 0 0 0]'):
    """Escribe un volScalarField (fronteras zeroGradient / calculated) para verlo en ParaView."""
    bnd = open(os.path.join(case, 'constant/polyMesh/boundary')).read()
    bnd = _strip_comments(bnd)
    names = re.findall(r'\n\s*(\w+)\s*\n\s*\{\s*\n\s*type\s+(\w+)', bnd)
    lines = ['FoamFile\n{\n    version 2.0;\n    format ascii;\n    class volScalarField;\n',
             f'    location "{time}";\n    object {name};\n}}\n\n',
             f'dimensions {dims};\n\ninternalField nonuniform List<scalar>\n{len(values)}\n(\n']
    lines.append('\n'.join(f'{v:.6g}' for v in values))
    lines.append('\n)\n;\n\nboundaryField\n{\n')
    for pn, pt in names:
        if pt in ('empty', 'cyclic', 'symmetryPlane', 'symmetry', 'wedge', 'processor'):
            lines.append(f'    {pn}\n    {{\n        type {pt};\n    }}\n')
        else:
            lines.append(f'    {pn}\n    {{\n        type zeroGradient;\n    }}\n')
    lines.append('}\n')
    open(os.path.join(case, time, name), 'w').write(''.join(lines))


def filter_width(case, mesh):
    """Ancho de filtro como en cubeRootVolDelta de OpenFOAM:
    3D: V^(1/3);  2D (una celda de espesor): sqrt(V/espesor)."""
    if mesh_dimension(case) == 2:
        lz = mesh['bbox'][1][2] - mesh['bbox'][0][2]
        return np.sqrt(mesh['V'] / lz)
    return np.cbrt(mesh['V'])
