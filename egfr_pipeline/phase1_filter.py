"""
PHASE 1: Validity, Uniqueness & Drug-likeness Filtering
========================================================
Filters GraphInvent-generated SMILES using:
  - RDKit validity check
  - Deduplication (canonical SMILES)
  - Lipinski Ro5
  - Veber rules
  - PAINS filters
"""

import os
import sys
import json
import logging
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, FilterCatalog
from rdkit.Chem.FilterCatalog import FilterCatalogParams
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [PHASE1] %(message)s",
    handlers=[
        logging.FileHandler("output/logs/phase1.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)

# ── PAINS catalog setup ──────────────────────────────────────────────────────
params = FilterCatalogParams()
params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_A)
params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_B)
params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_C)
PAINS_CATALOG = FilterCatalog.FilterCatalog(params)

# ── Thresholds ────────────────────────────────────────────────────────────────
LIPINSKI = dict(mw_max=500, logp_max=5, hbd_max=5, hba_max=10)
VEBER    = dict(rotbonds_max=10, tpsa_max=140)


def load_smiles(path: str) -> pd.DataFrame:
    """Load .smi file (SMILES [name]) or .csv with a 'smiles' column."""
    rows = []
    if path.endswith(".csv"):
        df = pd.read_csv(path)
        col = next((c for c in df.columns if c.lower() == "smiles"), df.columns[0])
        for i, row in df.iterrows():
            name = row.get("name", row.get("id", f"mol_{i:04d}"))
            rows.append({"name": str(name), "smiles": str(row[col])})
    else:
        with open(path) as fh:
            for i, line in enumerate(fh):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                smi  = parts[0]
                name = parts[1] if len(parts) > 1 else f"mol_{i:04d}"
                rows.append({"name": name, "smiles": smi})
    return pd.DataFrame(rows)


def compute_props(mol) -> dict:
    return {
        "mw":       round(Descriptors.ExactMolWt(mol), 2),
        "logp":     round(Descriptors.MolLogP(mol), 2),
        "hbd":      rdMolDescriptors.CalcNumHBD(mol),
        "hba":      rdMolDescriptors.CalcNumHBA(mol),
        "tpsa":     round(rdMolDescriptors.CalcTPSA(mol), 2),
        "rotbonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "rings":    rdMolDescriptors.CalcNumRings(mol),
        "arom_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "heavy_atoms": mol.GetNumHeavyAtoms(),
        "frac_csp3":  round(rdMolDescriptors.CalcFractionCSP3(mol), 3),
    }


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    results = []
    seen_canonical = set()

    for _, row in df.iterrows():
        entry = {"name": row["name"], "smiles_input": row["smiles"]}

        # ── 1. Validity ──────────────────────────────────────────────────────
        mol = Chem.MolFromSmiles(row["smiles"])
        if mol is None:
            entry.update({"valid": False, "reason": "invalid_smiles"})
            results.append(entry)
            continue
        entry["valid"] = True

        # ── 2. Canonical SMILES & dedup ──────────────────────────────────────
        canon = Chem.MolToSmiles(mol)
        entry["smiles_canonical"] = canon
        if canon in seen_canonical:
            entry.update({"passed": False, "reason": "duplicate"})
            results.append(entry)
            continue
        seen_canonical.add(canon)

        # ── 3. Compute properties ────────────────────────────────────────────
        props = compute_props(mol)
        entry.update(props)

        # ── 4. Lipinski Ro5 ─────────────────────────────────────────────────
        ro5_fail = []
        if props["mw"]  > LIPINSKI["mw_max"]:  ro5_fail.append(f"MW={props['mw']}")
        if props["logp"] > LIPINSKI["logp_max"]: ro5_fail.append(f"LogP={props['logp']}")
        if props["hbd"] > LIPINSKI["hbd_max"]:  ro5_fail.append(f"HBD={props['hbd']}")
        if props["hba"] > LIPINSKI["hba_max"]:  ro5_fail.append(f"HBA={props['hba']}")
        entry["ro5_violations"] = len(ro5_fail)
        entry["ro5_pass"] = len(ro5_fail) <= 1   # allow 1 violation (Ro5 convention)

        # ── 5. Veber rules ───────────────────────────────────────────────────
        veber_fail = []
        if props["rotbonds"] > VEBER["rotbonds_max"]: veber_fail.append(f"RotBonds={props['rotbonds']}")
        if props["tpsa"]     > VEBER["tpsa_max"]:     veber_fail.append(f"TPSA={props['tpsa']}")
        entry["veber_pass"] = len(veber_fail) == 0

        # ── 6. PAINS ─────────────────────────────────────────────────────────
        pains_matches = PAINS_CATALOG.GetMatches(mol)
        entry["pains_pass"] = len(pains_matches) == 0
        entry["pains_alerts"] = ", ".join(m.GetDescription() for m in pains_matches) if pains_matches else ""

        # ── Overall pass ─────────────────────────────────────────────────────
        entry["passed"] = entry["ro5_pass"] and entry["veber_pass"] and entry["pains_pass"]
        if not entry["passed"]:
            reasons = []
            if not entry["ro5_pass"]:   reasons.append("ro5:" + "|".join(ro5_fail))
            if not entry["veber_pass"]: reasons.append("veber:" + "|".join(veber_fail))
            if not entry["pains_pass"]: reasons.append("pains")
            entry["reason"] = "; ".join(reasons)
        else:
            entry["reason"] = ""

        results.append(entry)

    return pd.DataFrame(results)


def run(input_path: str, out_dir: str = "output/phase1_filtered"):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs("output/logs", exist_ok=True)

    log.info(f"Loading molecules from: {input_path}")
    raw = load_smiles(input_path)
    log.info(f"Total input molecules: {len(raw)}")

    df = apply_filters(raw)

    # ── Save full results ────────────────────────────────────────────────────
    df.to_csv(f"{out_dir}/all_molecules_phase1.csv", index=False)

    # ── Save passed ─────────────────────────────────────────────────────────
    passed = df[df["passed"] == True].copy()
    passed.to_csv(f"{out_dir}/passed_phase1.csv", index=False)

    # ── Save passed SMILES for Phase 2 ──────────────────────────────────────
    with open(f"{out_dir}/passed_for_phase2.smi", "w") as f:
        for _, r in passed.iterrows():
            f.write(f"{r['smiles_canonical']} {r['name']}\n")

    # ── Stats ────────────────────────────────────────────────────────────────
    total     = len(df)
    invalid   = len(df[df["valid"] == False])
    dupes     = len(df[(df["valid"] == True) & (df.get("reason", "") == "duplicate")])
    n_passed  = len(passed)

    stats = {
        "total_input": total,
        "invalid_smiles": int(invalid),
        "duplicates_removed": int(dupes),
        "ro5_failed": int(len(df[(df["valid"] == True) & (df.get("ro5_pass", True) == False)])),
        "veber_failed": int(len(df[(df["valid"] == True) & (df.get("veber_pass", True) == False)])),
        "pains_flagged": int(len(df[(df["valid"] == True) & (df.get("pains_pass", True) == False)])),
        "passed": n_passed,
        "pass_rate_pct": round(100 * n_passed / max(total, 1), 1),
    }
    with open(f"{out_dir}/phase1_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    log.info("=" * 50)
    log.info(f"  Total input      : {total}")
    log.info(f"  Invalid SMILES   : {invalid}")
    log.info(f"  Duplicates       : {dupes}")
    log.info(f"  Ro5 failed       : {stats['ro5_failed']}")
    log.info(f"  Veber failed     : {stats['veber_failed']}")
    log.info(f"  PAINS flagged    : {stats['pains_flagged']}")
    log.info(f"  ✅ PASSED        : {n_passed} ({stats['pass_rate_pct']}%)")
    log.info(f"  Output saved to  : {out_dir}/")
    log.info("=" * 50)

    return stats, passed


if __name__ == "__main__":
    input_file = sys.argv[1] if len(sys.argv) > 1 else "input/generated_molecules.smi"
    run(input_file)
