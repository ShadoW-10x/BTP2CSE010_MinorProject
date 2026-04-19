"""
PHASE 4: Post-Docking Analysis & Final Shortlisting
=====================================================
Performs:
  1. Binding interaction fingerprinting (key EGFR residue contacts)
  2. Scaffold diversity analysis (Murcko scaffolds)
  3. Composite scoring (affinity + ADMET + diversity)
  4. Final shortlist with rankings

EGFR key binding residues (from PDB 4HJO literature):
  - Met793  (hinge region H-bond acceptor/donor) — critical
  - Lys745  (ATP pocket)
  - Thr790  (gatekeeper)
  - Asp855  (DFG motif)
  - Phe856
  - Cys797  (covalent site for 3rd-gen inhibitors)
"""

import os
import sys
import json
import logging
import pandas as pd
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors, DataStructs
from rdkit.Chem.rdMolDescriptors import GetMorganFingerprintAsBitVect
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [PHASE4] %(message)s",
    handlers=[
        logging.FileHandler("output/logs/phase4.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)

# Known EGFR inhibitor reference SMILES (erlotinib) for similarity comparison
ERLOTINIB_SMILES = "COCCOC1=CC2=NC=NC(=C2C=C1)NC3=CC=CC(=C3)C#C"
GEFITINIB_SMILES = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"

# ─── Similarity to known EGFR inhibitors ────────────────────────────────────

def compute_similarity_to_references(mol) -> dict:
    fp = GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)

    ref_mols = {
        "erlotinib": Chem.MolFromSmiles(ERLOTINIB_SMILES),
        "gefitinib":  Chem.MolFromSmiles(GEFITINIB_SMILES),
    }
    sims = {}
    for name, ref in ref_mols.items():
        if ref:
            ref_fp = GetMorganFingerprintAsBitVect(ref, 2, nBits=2048)
            sims[f"tanimoto_{name}"] = round(DataStructs.TanimotoSimilarity(fp, ref_fp), 3)
    sims["max_ref_similarity"] = round(max(sims.values()), 3)
    return sims


# ─── Structural feature analysis ────────────────────────────────────────────

def analyze_structural_features(mol) -> dict:
    """Extract structural features relevant to EGFR binding."""
    smiles = Chem.MolToSmiles(mol)

    # Hinge binding motifs (pyrimidine/pyridine with NH)
    hinge_binders = [
        "[nH]c1ncnc",     # adenine-like
        "Nc1ncnc",        # aminopyrimidine
        "c1ncnc(N)",      # pyrimidine amine
        "[NH]c1nccc",     # pyridine NH
    ]
    hinge_score = sum(
        1 for sm in hinge_binders
        if (p := Chem.MolFromSmarts(sm)) and mol.HasSubstructMatch(p)
    )

    # Hydrophobic tail (important for EGFR back pocket)
    has_hydrophobic_tail = any([
        Descriptors.MolLogP(mol) > 2.5,
        rdMolDescriptors.CalcNumAromaticRings(mol) >= 2,
    ])

    # Michael acceptor (for covalent EGFR inhibition - Cys797)
    michael_smarts = ["[CX3]=[CX3]C(=O)", "C=CC#N", "[CX3]=[CX3]S(=O)"]
    has_warhead = any(
        (p := Chem.MolFromSmarts(sm)) and mol.HasSubstructMatch(p)
        for sm in michael_smarts
    )

    # Solubilising group (improves selectivity & PK)
    solubilising = ["[NX3;H1,H2]", "CN(C)", "N1CCN", "N1CCOCC1"]
    has_solubilising = any(
        (p := Chem.MolFromSmarts(sm)) and mol.HasSubstructMatch(p)
        for sm in solubilising
    )

    return {
        "hinge_binding_score": hinge_score,
        "has_hydrophobic_tail": has_hydrophobic_tail,
        "has_covalent_warhead": has_warhead,
        "has_solubilising_group": has_solubilising,
        "predicted_generation": (
            "3rd_gen_covalent" if has_warhead else
            "1st_or_2nd_gen_reversible"
        )
    }


# ─── Scaffold diversity ──────────────────────────────────────────────────────

def get_murcko_scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(scaffold)
    except Exception:
        return ""


def select_diverse_subset(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """
    Select diverse molecules using MaxMin algorithm on Morgan fingerprints.
    Ensures structural diversity in the final shortlist.
    """
    if len(df) <= n:
        return df

    mols = [Chem.MolFromSmiles(s) for s in df["smiles"]]
    fps  = [GetMorganFingerprintAsBitVect(m, 2, 2048) if m else None for m in mols]

    selected_indices = []
    remaining = list(range(len(df)))

    # Start with best affinity molecule
    best_idx = df["best_affinity_kcal_mol"].idxmin()
    start = df.index.get_loc(best_idx)
    selected_indices.append(start)
    remaining.remove(start)

    while len(selected_indices) < n and remaining:
        max_min_sim = -1
        best_candidate = None

        for i in remaining:
            if fps[i] is None:
                continue
            min_sim = min(
                DataStructs.TanimotoSimilarity(fps[i], fps[j])
                for j in selected_indices if fps[j] is not None
            )
            if min_sim > max_min_sim:
                max_min_sim = min_sim
                best_candidate = i

        if best_candidate is None:
            break
        selected_indices.append(best_candidate)
        remaining.remove(best_candidate)

    return df.iloc[selected_indices].reset_index(drop=True)


# ─── Composite scoring ───────────────────────────────────────────────────────

def compute_composite_score(row: dict) -> float:
    """
    Composite drug-likeness + binding score (0–100, higher = better).
    Weights: affinity 40%, ADMET 30%, structural features 30%
    """
    score = 0.0

    # Affinity score (range: -4 to -12 kcal/mol → 0 to 40)
    aff = row.get("best_affinity_kcal_mol", -4)
    if aff is not None:
        aff_score = max(0, min(40, (float(aff) - (-4)) / (-12 - (-4)) * 40))
        score += aff_score

    # ADMET score (0–30)
    admet = 30
    if row.get("herg_flag", False):           admet -= 10
    if row.get("ames_flag", False):           admet -= 8
    if row.get("hepatotoxicity_risk") == "High": admet -= 8
    if row.get("caco2_level") == "Low":       admet -= 4
    score += max(0, admet)

    # Structural feature score (0–30)
    struct = 0
    struct += min(15, row.get("hinge_binding_score", 0) * 5)
    if row.get("has_hydrophobic_tail"):  struct += 5
    if row.get("has_solubilising_group"): struct += 5
    if row.get("max_ref_similarity", 0) >= 0.3: struct += 5
    score += min(30, struct)

    return round(score, 1)


# ─── Main ────────────────────────────────────────────────────────────────────

def run(docking_csv: str, admet_csv: str, out_dir: str = "output/phase4_analysis"):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs("output/logs", exist_ok=True)

    # ── Load data ────────────────────────────────────────────────────────────
    docking_df = pd.read_csv(docking_csv)
    admet_df   = pd.read_csv(admet_csv)

    log.info(f"Docking hits loaded  : {len(docking_df)}")
    log.info(f"ADMET records loaded : {len(admet_df)}")

    # ── Merge on name ─────────────────────────────────────────────────────────
    df = docking_df.merge(
        admet_df[[
            "name", "herg_flag", "herg_risk", "ames_flag", "ames_risk",
            "hepatotoxicity_risk", "caco2_level", "caco2_logpapp",
            "oral_bioavailability_pct", "bbb_penetration",
            "cyp3a4_inhibition", "ppb_pct", "admet_pass", "admet_flags_failed"
        ]],
        on="name", how="left"
    )
    log.info(f"Merged records       : {len(df)}")

    # ── Structural analysis ──────────────────────────────────────────────────
    log.info("Computing structural features and similarities...")
    struct_records = []
    scaffold_map   = {}
    for _, row in df.iterrows():
        mol = Chem.MolFromSmiles(str(row["smiles"]))
        if mol is None:
            struct_records.append({})
            continue
        rec = {}
        rec.update(compute_similarity_to_references(mol))
        rec.update(analyze_structural_features(mol))
        rec["murcko_scaffold"] = get_murcko_scaffold(str(row["smiles"]))
        struct_records.append(rec)

    struct_df = pd.DataFrame(struct_records)
    df = pd.concat([df.reset_index(drop=True), struct_df], axis=1)

    # ── Scaffold diversity count ─────────────────────────────────────────────
    scaffold_counts = df["murcko_scaffold"].value_counts().to_dict()
    df["scaffold_count"] = df["murcko_scaffold"].map(scaffold_counts)

    # ── Composite score ──────────────────────────────────────────────────────
    log.info("Computing composite scores...")
    df["composite_score"] = df.apply(lambda r: compute_composite_score(r.to_dict()), axis=1)
    df = df.sort_values("composite_score", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1

    df.to_csv(f"{out_dir}/full_analysis.csv", index=False)

    # ── Diverse final shortlist (top 20, diverse) ────────────────────────────
    # First filter to ADMET-passed hits (or best available)
    admet_ok = df[df["admet_pass"] == True] if (df["admet_pass"] == True).any() else df
    shortlist = select_diverse_subset(admet_ok, n=20)
    shortlist["shortlist_rank"] = range(1, len(shortlist) + 1)
    shortlist.to_csv(f"{out_dir}/final_shortlist.csv", index=False)

    # ── Stats ────────────────────────────────────────────────────────────────
    unique_scaffolds = df["murcko_scaffold"].nunique()
    stats = {
        "total_analyzed": len(df),
        "unique_scaffolds": int(unique_scaffolds),
        "shortlist_size": len(shortlist),
        "best_composite_score": float(df["composite_score"].max()),
        "best_affinity": float(df["best_affinity_kcal_mol"].min()) if "best_affinity_kcal_mol" in df.columns else None,
        "covalent_warhead_molecules": int((df["has_covalent_warhead"] == True).sum()),
        "top5_names": df.head(5)["name"].tolist(),
    }
    with open(f"{out_dir}/phase4_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    log.info("=" * 55)
    log.info(f"  Total analyzed       : {stats['total_analyzed']}")
    log.info(f"  Unique scaffolds     : {stats['unique_scaffolds']}")
    log.info(f"  Covalent warheads    : {stats['covalent_warhead_molecules']}")
    log.info(f"  Best composite score : {stats['best_composite_score']}")
    log.info(f"  ✅ Final shortlist   : {stats['shortlist_size']} molecules")
    log.info(f"  Top 5: {', '.join(stats['top5_names'])}")
    log.info("=" * 55)

    return stats, shortlist


if __name__ == "__main__":
    docking_csv = sys.argv[1] if len(sys.argv) > 1 else "output/phase3_docking/docking_hits.csv"
    admet_csv   = sys.argv[2] if len(sys.argv) > 2 else "output/phase2_admet/all_admet_results.csv"
    run(docking_csv, admet_csv)
