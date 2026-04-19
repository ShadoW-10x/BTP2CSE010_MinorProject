"""
PHASE 2: ADMET Property Prediction
====================================
Predicts ADMET properties using RDKit descriptors + empirical models.
Properties predicted:
  Absorption  : Caco-2 permeability (LogPapp), oral bioavailability
  Distribution: BBB penetration, PPB%, VD
  Metabolism  : CYP3A4/2D6/2C9 inhibition likelihood
  Excretion   : renal clearance estimate
  Toxicity    : hERG risk, AMES mutagenicity risk, hepatotoxicity risk

NOTE: These are structure-based heuristic/QSAR estimates. For publication-
grade predictions, submit your passed_for_phase2.smi to:
  - ADMETlab 2.0 : https://admetmesh.scbdd.com
  - pkCSM        : https://biosig.lab.uq.edu.au/pkcsm/prediction
  - SwissADME    : https://www.swissadme.ch
"""
import rdkit
import os
import sys
import json
import logging
import math
import pandas as pd
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors, AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [PHASE2] %(message)s",
    handlers=[
        logging.FileHandler("output/logs/phase2.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  ADMET prediction functions (QSAR/heuristic models based on literature)
# ─────────────────────────────────────────────────────────────────────────────

def predict_caco2(mol) -> dict:
    """
    Caco-2 permeability estimate (LogPapp cm/s).
    Model based on: Palm et al., J Med Chem 1997; Hou et al., J Chem Inf 2004.
    LogPapp ~ 0.5*LogP - 0.01*TPSA - 0.1*MW/100 + correction
    """
    logp   = Descriptors.MolLogP(mol)
    tpsa   = rdMolDescriptors.CalcTPSA(mol)
    mw     = Descriptors.MolWt(mol)
    hbd    = rdMolDescriptors.CalcNumHBD(mol)

    log_papp = 0.5 * logp - 0.015 * tpsa - 0.003 * mw - 0.15 * hbd - 5.5
    # High > -5.15, Medium -5.15 to -6.0, Low < -6.0
    if log_papp > -5.15:
        level = "High"
    elif log_papp > -6.0:
        level = "Medium"
    else:
        level = "Low"
    return {"caco2_logpapp": round(log_papp, 2), "caco2_level": level}


def predict_oral_bioavailability(mol) -> dict:
    """
    Oral bioavailability heuristic (Egan, Veber, Lipinski composite).
    """
    logp    = Descriptors.MolLogP(mol)
    tpsa    = rdMolDescriptors.CalcTPSA(mol)
    mw      = Descriptors.MolWt(mol)
    rotb    = rdMolDescriptors.CalcNumRotatableBonds(mol)
    hbd     = rdMolDescriptors.CalcNumHBD(mol)
    hba     = rdMolDescriptors.CalcNumHBA(mol)

    score = 0
    if 0.5 <= logp <= 4.5:  score += 2
    elif -0.5 <= logp <= 5: score += 1
    if tpsa < 90:   score += 2
    elif tpsa < 140: score += 1
    if mw < 450:    score += 2
    elif mw < 500:  score += 1
    if rotb <= 7:   score += 1
    if hbd <= 3:    score += 1
    if hba <= 7:    score += 1

    pct = min(95, max(5, score * 9.5))
    return {
        "oral_bioavailability_pct": round(pct, 1),
        "oral_bioavailability_pass": pct >= 30
    }


def predict_bbb(mol) -> dict:
    """
    BBB penetration (CNS MPO-inspired model).
    Ref: Wager et al., ACS Chem Neurosci 2010.
    """
    logp    = Descriptors.MolLogP(mol)
    logd    = logp - 0.5 * rdMolDescriptors.CalcNumHBD(mol)  # rough LogD proxy
    tpsa    = rdMolDescriptors.CalcTPSA(mol)
    mw      = Descriptors.MolWt(mol)
    hbd     = rdMolDescriptors.CalcNumHBD(mol)
    pka_est = 7.4 + logp * 0.2  # rough estimate

    # CNS MPO score (0-6)
    cns_mpo = 0
    if 3.0 <= logd <= 5.0: cns_mpo += 1
    elif 0 < logd < 3:     cns_mpo += 0.5
    if mw <= 360:    cns_mpo += 1
    elif mw <= 500:  cns_mpo += 0.5
    if tpsa <= 60:   cns_mpo += 1
    elif tpsa <= 90: cns_mpo += 0.5
    if hbd <= 0:     cns_mpo += 1
    elif hbd <= 1:   cns_mpo += 0.5
    if 4 <= pka_est <= 10: cns_mpo += 0.5
    cns_mpo = min(cns_mpo, 4)

    penetrates = tpsa < 90 and mw < 450 and hbd <= 2
    return {
        "bbb_penetration": "Yes" if penetrates else "No",
        "cns_mpo_score": round(cns_mpo, 1)
    }


def predict_ppb(mol) -> dict:
    """Plasma protein binding estimate (Colmenarejo 2003 QSAR model)."""
    logp  = Descriptors.MolLogP(mol)
    mw    = Descriptors.MolWt(mol)
    rings = rdMolDescriptors.CalcNumRings(mol)
    ppb   = min(99, max(0, 60 + 7.5 * logp + 0.02 * mw + 3 * rings))
    return {
        "ppb_pct": round(ppb, 1),
        "ppb_flag": "High (>90%)" if ppb > 90 else ("Medium" if ppb > 70 else "Low")
    }


def predict_cyp(mol) -> dict:
    """
    CYP450 inhibition likelihood heuristics.
    Based on: Gleeson 2008, Arimoto 2006, literature rules.
    """
    logp   = Descriptors.MolLogP(mol)
    mw     = Descriptors.MolWt(mol)
    rings  = rdMolDescriptors.CalcNumAromaticRings(mol)
    hba    = rdMolDescriptors.CalcNumHBA(mol)
    
    # CYP3A4: large, lipophilic molecules
    cyp3a4_risk = "High" if (mw > 400 and logp > 3 and rings >= 3) else \
                  "Medium" if (mw > 300 and logp > 2) else "Low"
    
    # CYP2D6: basic nitrogen + aromatic
    basic_n = sum(1 for a in mol.GetAtoms()
                  if a.GetAtomicNum() == 7 and a.GetTotalValence() <= 3)
    cyp2d6_risk = "High" if (basic_n >= 1 and rings >= 2 and logp > 1) else \
                  "Medium" if basic_n >= 1 else "Low"
    
    # CYP2C9: acidic + lipophilic
    cyp2c9_risk = "High" if (logp > 3 and hba >= 3 and mw > 300) else \
                  "Medium" if logp > 2 else "Low"

    return {
        "cyp3a4_inhibition": cyp3a4_risk,
        "cyp2d6_inhibition": cyp2d6_risk,
        "cyp2c9_inhibition": cyp2c9_risk,
        "cyp_concern": any(r == "High" for r in [cyp3a4_risk, cyp2d6_risk, cyp2c9_risk])
    }


def predict_herg(mol) -> dict:
    """
    hERG cardiotoxicity risk.
    Ref: Aronov 2008; Roche & Prasad 2002.
    High risk: basic amine + hydrophobic + MW > 300
    """
    logp  = Descriptors.MolLogP(mol)
    mw    = Descriptors.MolWt(mol)
    rings = rdMolDescriptors.CalcNumAromaticRings(mol)
    basic_n = sum(1 for a in mol.GetAtoms()
                  if a.GetAtomicNum() == 7 and a.GetTotalValence() <= 3
                  and not a.GetIsAromatic())

    herg_score = 0
    if basic_n >= 1:   herg_score += 2
    if logp > 3.5:     herg_score += 2
    if mw > 400:       herg_score += 1
    if rings >= 3:     herg_score += 1

    risk = "High" if herg_score >= 4 else "Medium" if herg_score >= 2 else "Low"
    return {
        "herg_risk": risk,
        "herg_score": herg_score,
        "herg_flag": risk == "High"
    }


def predict_ames(mol) -> dict:
    """
    AMES mutagenicity heuristic.
    Uses validated structural alerts from the literature.
    Note: aromatic amines that are part of heterocyclic drug scaffolds
    (e.g. aminopyrimidines in kinase inhibitors) are NOT flagged as
    the mutagenicity risk is primarily for unsubstituted anilines.
    """
    # High-concern structural alerts (Kazius/Brenk SMARTS)
    high_alerts = {
        "nitroarene":       "[$(c[N+](=O)[O-])]",
        "nitrosamine":      "[N;!$(N=O)]-[N;$(N=O)]",
        "epoxide":          "[OX2r3]",
        "aziridine":        "[NX3r3]",
        "beta_propiolactam":"[C;r4](=O)[N;r4]",
        "hydrazine":        "[NX3][NX3]",
    }
    # Medium-concern alerts (context-dependent)
    medium_alerts = {
        "unsubstituted_aniline": "[NH2]c1ccccc1",   # unsubstituted only
        "primary_aliphatic_amine_on_reactive": "[CH2][NH2]",
        "aldehyde":         "[CH]=O",
    }
    high_found = [n for n, s in high_alerts.items()
                  if (p := Chem.MolFromSmarts(s)) and mol.HasSubstructMatch(p)]
    medium_found = [n for n, s in medium_alerts.items()
                    if (p := Chem.MolFromSmarts(s)) and mol.HasSubstructMatch(p)]
    alerts_found = high_found + medium_found

    risk = "High" if high_found else \
           "Medium" if medium_found else "Low"
    return {
        "ames_risk": risk,
        "ames_alerts": ", ".join(alerts_found) if alerts_found else "",
        "ames_flag": risk == "High"   # only flag HIGH risk
    }


def predict_hepatotoxicity(mol) -> dict:
    """
    DILI (Drug-Induced Liver Injury) risk heuristic.
    Ref: Xu et al. 2015; Chen et al. 2016.
    """
    logp  = Descriptors.MolLogP(mol)
    mw    = Descriptors.MolWt(mol)
    rings = rdMolDescriptors.CalcNumAromaticRings(mol)
    tpsa  = rdMolDescriptors.CalcTPSA(mol)

    # Reactive metabolite alerts
    reactive_smarts = [
        "[$(CC(=O)[OX2H])]",   # carboxylic acid → acyl glucuronide
        "[$(cNH2)]",            # aniline
        "[$(c1ccc(N)cc1)]",     # para-aminophenol type
        "[CX3](=O)[NX3]",       # amide (some reactive)
    ]
    reactive_hits = sum(
        1 for s in reactive_smarts
        if (patt := Chem.MolFromSmarts(s)) and mol.HasSubstructMatch(patt)
    )

    score = 0
    if logp > 3:      score += 1
    if mw > 400:      score += 1
    if rings >= 3:    score += 1
    if reactive_hits >= 1: score += 2

    risk = "High" if score >= 4 else "Medium" if score >= 2 else "Low"
    return {
        "hepatotoxicity_risk": risk,
        "dili_score": score
    }


def compute_all_admet(mol, name: str) -> dict:
    result = {"name": name, "smiles": Chem.MolToSmiles(mol)}
    result.update(predict_caco2(mol))
    result.update(predict_oral_bioavailability(mol))
    result.update(predict_bbb(mol))
    result.update(predict_ppb(mol))
    result.update(predict_cyp(mol))
    result.update(predict_herg(mol))
    result.update(predict_ames(mol))
    result.update(predict_hepatotoxicity(mol))

    # ── Overall ADMET pass ─────────────────────────────────────────────────
    # Hard filters (knockouts):
    hard_fail = [
        not result.get("oral_bioavailability_pass", True),   # < 30% oral bioavail
        result.get("ames_flag", False),                       # HIGH mutagenicity only
        result.get("caco2_level") == "Low",                   # very poor permeability
        result.get("dili_score", 0) >= 5,                     # very high hepatotox
    ]
    # Soft warnings (penalise but don't knockout — known class liability for EGFR inhibitors):
    soft_warn = [
        result.get("herg_risk") == "High",
        result.get("hepatotoxicity_risk") == "High",
        result.get("cyp_concern", False),
    ]
    result["admet_pass"] = not any(hard_fail)
    result["admet_flags_failed"] = sum(1 for f in hard_fail if f)
    result["admet_warnings"] = sum(1 for w in soft_warn if w)
    return result


def run(input_path: str, out_dir: str = "output/phase2_admet"):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs("output/logs", exist_ok=True)

    log.info(f"Loading phase1 passed molecules: {input_path}")
    rows = []
    with open(input_path) as fh:
        for line in fh:
            parts = line.strip().split()
            if parts:
                rows.append({"smiles": parts[0], "name": parts[1] if len(parts) > 1 else "mol"})
    log.info(f"Molecules to evaluate: {len(rows)}")

    records = []
    for row in rows:
        mol = Chem.MolFromSmiles(row["smiles"])
        if mol is None:
            continue
        records.append(compute_all_admet(mol, row["name"]))

    df = pd.DataFrame(records)
    df.to_csv(f"{out_dir}/all_admet_results.csv", index=False)

    passed = df[df["admet_pass"] == True].copy()
    passed.to_csv(f"{out_dir}/passed_phase2.csv", index=False)
    with open(f"{out_dir}/passed_for_phase3.smi", "w") as f:
        for _, r in passed.iterrows():
            f.write(f"{r['smiles']} {r['name']}\n")

    stats = {
        "total_evaluated": len(df),
        "admet_passed": len(passed),
        "herg_flagged": int((df["herg_flag"] == True).sum()),
        "ames_flagged": int((df["ames_flag"] == True).sum()),
        "hepatotox_high": int((df["hepatotoxicity_risk"] == "High").sum()),
        "low_caco2": int((df["caco2_level"] == "Low").sum()),
        "low_oral_bio": int((df["oral_bioavailability_pass"] == False).sum()),
    }
    with open(f"{out_dir}/phase2_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    log.info("=" * 50)
    log.info(f"  Evaluated        : {stats['total_evaluated']}")
    log.info(f"  hERG flagged     : {stats['herg_flagged']}")
    log.info(f"  AMES flagged     : {stats['ames_flagged']}")
    log.info(f"  Hepatotox High   : {stats['hepatotox_high']}")
    log.info(f"  Low oral bioavail: {stats['low_oral_bio']}")
    log.info(f"  ✅ ADMET passed  : {stats['admet_passed']}")
    log.info("=" * 50)

    return stats, passed


if __name__ == "__main__":
    input_file = sys.argv[1] if len(sys.argv) > 1 else "output/phase1_filtered/passed_for_phase2.smi"
    run(input_file)
