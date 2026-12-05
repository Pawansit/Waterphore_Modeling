"""Molecule-level RDKit helpers: coarse feature perception and Butina clustering."""
from __future__ import annotations

import os
import warnings

from rdkit import Chem, RDConfig
from rdkit.Chem import ChemicalFeatures, DataStructs
from rdkit.ML.Cluster import Butina

# Use RDKit's maintained BaseFeatures definitions instead of copied SMARTS.
# Some copied hydrophobe SMARTS contained feature-definition atom-map suffixes
# (e.g. _100/_101), which are not valid standalone SMARTS and caused parse errors.
_FEATURE_FACTORY = None


def _get_feature_factory():
    """Create/cache RDKit's standard pharmacophore feature factory."""
    global _FEATURE_FACTORY
    if _FEATURE_FACTORY is None:
        fdef = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
        _FEATURE_FACTORY = ChemicalFeatures.BuildFeatureFactory(fdef)
    return _FEATURE_FACTORY


def compute_pharm_features(smiles: str):
    """Return coarse molecule-level RDKit feature families for a SMILES.

    This is a 2D, molecule-level summary (not a 3D pharmacophore fit). Uses
    RDKit's maintained BaseFeatures.fdef patterns, avoiding fragile hand-copied
    SMARTS. Invalid SMILES return an empty list and are reported by the caller.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return []
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    try:
        rd_features = _get_feature_factory().GetFeaturesForMol(mol)
    except Exception as exc:
        warnings.warn(f"RDKit feature perception failed for SMILES {smiles!r}: {exc}")
        return []

    families = {feature.GetFamily() for feature in rd_features}
    features = []
    if "Donor" in families:
        features.append("HBD")
    if "Acceptor" in families:
        features.append("HBA")
    if "Hydrophobe" in families or "LumpedHydrophobe" in families:
        features.append("Hydrophobic")
    if "Aromatic" in families:
        features.append("Ring")
    elif mol.GetRingInfo().NumRings() > 0:
        # Retain a coarse ring-presence signal for non-aromatic rings.
        features.append("Ring")
    return features


# Representative DrugBank / PubChem protease inhibitor SMILES used in the paper
# (Table 1 + additional protease-inhibitor hits)
DRUGBANK_HIT_SMILES = {
    "Nelfinavir":
        "CC1=CC=CC=C1S(=O)(=O)N[C@@H](CSC2=CC=CC=C2)[C@@H](O)CN3CC4=CC=CC=C4C[C@H]3C(=O)NC(C)(C)C",
    "Lopinavir":
        "CC1=CC=CC(=C1)C(=O)N[C@H](CC2=CC=CC=C2)[C@H](O)C[NH2+][C@H](CC(C)C)[C@@H](CC3=CC=CC=C3)"
        "OC(=O)N4CCCNC4=O",
    "Saquinavir":
        "CC(C)(C)C(=O)N[C@@H]1C[C@@H]2CCCC[C@@H]2CN1CC(O)[C@@H](CC3=CC=CC=C3)NC(=O)[C@@H]"
        "(CC(N)=O)NC(=O)C4=NC5=CC=CC=C5C=C4",
    "Tipranavir":
        "CCCCC(=C1C(=O)OC(=C1C(=O)C2=CC=C(C=C2)NS(=O)(=O)C3=CC=C(C=C3)F)CC4=CC=CC=C4)C",
    "Amprenavir":
        "CC(C)CN(C[C@@H](O)[C@H](CC1=CC=CC=C1)NC(=O)O[C@@H]2CCOC2)S(=O)(=O)C3=CC=C(N)C=C3",
    "Darunavir":
        "CC(C)CN(C[C@@H](O)[C@H](CC1=CC=CC=C1)NC(=O)O[C@H]2CO[C@@H]3OCC[C@@H]23)S(=O)(=O)C4=CC=C(N)C=C4",
    "Indinavir":
        "CC(C)(C)NC(=O)[C@@H]1CN(CC[C@H]1NC(=O)[C@H](CC2=CC=CN=C2)NC3=NC=CS3)"
        "C[C@@H](O)[C@H](CC4=CC=CC=C4)N5CC6=CC=CC=C6C5",
    "Boceprevir":
        "CC(C)(C)[C@@H](NC(=O)[C@@H]1[C@@H]2CC[C@@H](C2)NC1=O)C(=O)N[C@H](CC(C)C)C(=O)C3=NC(=O)CS3",
    "Telaprevir":
        "CC[C@@H]([C@H]1C(=O)N2CCC[C@H]2[C@@H](NC(=O)[C@@H]3CCCN3C(=O)C(=O)NC4CCCCC4)"
        "C(=O)N[C@@H]([C@H](C[C@H]1=O)C)CC)C",
    "Remikiren":
        "CC(C)[C@@H](NC(=O)[C@@H](CC1=CC=CC=C1)NC(=O)[C@H](CCCN=C(N)N)NC(=O)C2=CC=CO2)"
        "C(=O)N[C@@H](CC3=CC=CC=C3)[C@H](O)C(C)(C)C",
    # Additional protease hits from paper
    "Batimastat":   "CC[C@@H](C)[C@H](NC(=O)CCS(=O)(=O)CC(C)(C)C)C(=O)NC(C)(C)C(=O)NO",
    "Phosphoramidon":"CC(C)(C)OC(=O)NP(=O)(OCC1=CC=CC=C1)O[C@@H](CC2=CC=CC=C2)C(=O)O",
    "Ritonavir":
        "CC(C)C1=NC(=CS1)[C@@H](CC2=CC=CC=C2)NC(=O)N[C@H](CC3=CC=CC=C3)[C@@H](O)C[NH2+]"
        "[C@@H](CC(C)C)C(=O)N[C@H](CC4=CC=CC=C4)C(=O)N5CCNC5=S",
    "Atazanavir":
        "COC(=O)N[C@@H](C(=O)N[C@H]1CC2=CC=CC=C2N1)[C@@H](O)[C@H](CC3=CC=CC=C3)NC(=O)"
        "[C@@H](NC(=O)OC)[C@@H](C)C4=CC=CC=N4",
    "Fosamprenavir":
        "CC(C)CN(C[C@@H](O)[C@H](CC1=CC=CC=C1)NC(=O)O[C@@H]2CCOC2)S(=O)(=O)C3=CC=C(N)C=C3",
}


def morgan_fp(smiles: str, radius: int = 2, nbits: int = 1024):
    """Morgan bit-vector fingerprint, or None for unparseable SMILES."""
    from rdkit.Chem import rdFingerprintGenerator
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nbits).GetFingerprint(mol)


def butina_cluster_smiles(smiles_dict: dict,
                           cutoff= 0.20):
    """
    Tanimoto-based Butina clustering at `cutoff` dissimilarity (=1−similarity).
    Returns cluster_id → list of molecule names.
    """
    names = list(smiles_dict.keys())
    fps = [morgan_fp(smiles_dict[n]) for n in names]
    valid = [(n, fp) for n, fp in zip(names, fps) if fp is not None]
    if not valid:
        return {}
    v_names, v_fps = zip(*valid)

    dists = []
    n = len(v_fps)
    for i in range(n):
        for j in range(i + 1, n):
            sim = DataStructs.FingerprintSimilarity(v_fps[i], v_fps[j])
            dists.append(1.0 - sim)

    cluster_indices = Butina.ClusterData(dists, n, cutoff, isDistData=True)
    clusters = {}
    for cid, members in enumerate(cluster_indices):
        clusters[cid + 1] = [v_names[m] for m in members]
    return clusters
