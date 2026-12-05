"""Synthetic Mpro-like structures for offline tests (no network, no real PDB data).

Geometry: catalytic-dyad C-alphas (HIS41 / CYS145) sit at (-2,0,0) / (2,0,0) so the
binding-site centre is the origin.  Five "hotspots" are placed 5-7 Å from it, each
with a backbone carbonyl O 3.25 Å away (so a water there has an H-bond partner and
passes the 1.5 Å surface-clearance filter).  Apo structures hold a water at every
hotspot; "fragment" structures hold a small ligand across hotspots 0 and 1 instead.
Every non-reference structure is rigidly rotated/translated so alignment is exercised.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

HOTSPOTS = np.array([[0.0, 5.0, 0.0], [5.0, 3.0, 3.0], [-5.0, 3.0, -3.0],
                     [3.0, -3.0, 5.0], [-3.0, -4.0, -5.0]])
AAS = ["ALA", "GLY", "SER", "VAL", "LEU", "THR", "ASP", "GLU", "LYS", "PHE"]


def _random_rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def _fmt(rec, serial, name, resn, chain, resi, xyz, elem):
    nm = f" {name:<3s}" if len(elem) == 1 and len(name) < 4 else f"{name:<4s}"
    return (f"{rec:<6s}{serial:5d} {nm} {resn:>3s} {chain}{resi:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 20.00          {elem:>2s}")


def base_protein(seed=0):
    """Return list of (name, resn, resi, xyz, elem) heavy atoms of the fixed protein."""
    rng = np.random.default_rng(seed)
    atoms = []
    partner_res = {50 + i: i for i in range(len(HOTSPOTS))}
    for resi in range(1, 151):
        resn = AAS[resi % len(AAS)]
        if resi == 41:
            ca = np.array([-2.0, 0, 0]); resn = "HIS"
        elif resi == 145:
            ca = np.array([2.0, 0, 0]); resn = "CYS"
        if resi in (41, 145):
            atoms += [("N", resn, resi, ca + [0, -1.4, -0.5], "N"), ("CA", resn, resi, ca, "C"),
                      ("C", resn, resi, ca + [0, -1.4, 0.8], "C"), ("O", resn, resi, ca + [0, -2.4, 1.4], "O")]
        elif resi in partner_res:
            u = HOTSPOTS[partner_res[resi]]
            u = u / np.linalg.norm(u)
            o = HOTSPOTS[partner_res[resi]] + 3.25 * u
            c = o + 1.23 * u
            ca = c + 1.52 * u
            n = ca + 1.46 * u
            atoms += [("O", resn, resi, o, "O"), ("C", resn, resi, c, "C"),
                      ("CA", resn, resi, ca, "C"), ("N", resn, resi, n, "N")]
        else:
            d = rng.normal(size=3); d /= np.linalg.norm(d)
            ca = d * rng.uniform(16, 32)
            atoms += [("N", resn, resi, ca + rng.normal(scale=0.8, size=3), "N"),
                      ("CA", resn, resi, ca, "C"),
                      ("C", resn, resi, ca + rng.normal(scale=0.8, size=3), "C"),
                      ("O", resn, resi, ca + rng.normal(scale=0.8, size=3), "O")]
    return atoms


def fragment_atoms():
    """O=C-C-C-C-N chain running from hotspot 0 to hotspot 1."""
    a, b = HOTSPOTS[0], HOTSPOTS[1]
    pts = [a + (b - a) * t for t in np.linspace(0, 1, 6)]
    names = ["O1", "C1", "C2", "C3", "C4", "N1"]
    elems = ["O", "C", "C", "C", "C", "N"]
    return list(zip(names, pts, elems))


def build_pdb_text(kind, seed, transform=True, p_water=0.9):
    """kind: 'apo' | 'fragment' | 'inhibitor' | 'reference'."""
    rng = np.random.default_rng(seed)
    prot = base_protein()
    waters, ligand = [], []
    for k, h in enumerate(HOTSPOTS):
        occupied_by_fragment = kind == "fragment" and k in (0, 1)
        if occupied_by_fragment:
            continue
        if kind == "reference" or rng.random() < p_water:
            waters.append(h + rng.normal(scale=0.05, size=3))
    for _ in range(10):                               # bulk waters, far from the site
        d = rng.normal(size=3); d /= np.linalg.norm(d)
        waters.append(d * rng.uniform(25, 40))
    if kind == "fragment":
        ligand = fragment_atoms()
    elif kind == "inhibitor":
        ligand = [(f"C{i}", HOTSPOTS[0] + [0.9 * i, 0.4 * i, 0.3 * i], "C") for i in range(1, 30)]
    if transform and kind != "reference":
        R, t = _random_rotation(rng), rng.normal(scale=10, size=3)
    else:
        R, t = np.eye(3), np.zeros(3)
    tf = lambda x: R @ np.asarray(x, float) + t
    lines, serial = [], 1
    for name, resn, resi, xyz, el in prot:
        lines.append(_fmt("ATOM", serial, name, resn, "A", resi, tf(xyz), el)); serial += 1
    lines.append("TER")
    if ligand:
        resn = "FRG" if kind == "fragment" else "INH"
        for name, xyz, el in ligand:
            lines.append(_fmt("HETATM", serial, name, resn, "A", 301, tf(xyz), el)); serial += 1
    for i, w in enumerate(waters):
        lines.append(_fmt("HETATM", serial, "O", "HOH", "A", 401 + i, tf(w), "O")); serial += 1
    lines.append("END")
    return "\n".join(lines) + "\n"


def write_dataset(out_dir: Path, n_apo=12, n_frag=12, n_inhib=1, as_cif=True):
    """Write structures as ``download.<id>.cif`` (what ISDA serves). Returns (ids, csv_text)."""
    from io import StringIO
    from Bio.PDB import PDBParser, MMCIFIO
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    spec = [("REF1", "reference", 0)]
    spec += [(f"A{i:03d}", "apo", 100 + i) for i in range(n_apo)]
    spec += [(f"F{i:03d}", "fragment", 200 + i) for i in range(n_frag)]
    spec += [(f"I{i:03d}", "inhibitor", 300 + i) for i in range(n_inhib)]
    rows = ["pdb_id,class"]
    for pid, kind, seed in spec:
        text = build_pdb_text(kind, seed)
        if as_cif:
            s = PDBParser(QUIET=True).get_structure(pid, StringIO(text))
            io = MMCIFIO(); io.set_structure(s)
            buf = StringIO(); io.save(buf)
            text = buf.getvalue()
        (out_dir / f"download.{pid.lower()}.{'cif' if as_cif else 'pdb'}").write_text(text)
        if kind != "reference":
            rows.append(f"{pid},{'inhibitor' if kind == 'inhibitor' else kind}")
    return [s[0] for s in spec], "\n".join(rows) + "\n"
