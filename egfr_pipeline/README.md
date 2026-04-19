# EGFR Drug Discovery Pipeline
### GraphInvent Molecules → Binding + ADMET Evaluation

---

## Overview

This pipeline takes **GraphInvent-generated SMILES** and evaluates them for EGFR (PDB: 4HJO)
drug candidacy through 4 sequential phases:

```
Input SMILES
    │
    ▼
Phase 1 ─── Validity + Drug-likeness (RDKit, Ro5, Veber, PAINS)
    │
    ▼
Phase 2 ─── ADMET Prediction (QSAR models: hERG, AMES, DILI, Caco-2, BBB, CYP)
    │
    ▼
Phase 3 ─── Molecular Docking (AutoDock Vina, EGFR 4HJO, binding box pre-set)
    │
    ▼
Phase 4 ─── Post-Docking Analysis (Interaction scoring, scaffold diversity, composite ranking)
    │
    ▼
Final Shortlist (CSV + dashboard)
```

---

## Installation

```bash
# Python 3.10+
pip install rdkit vina meeko openbabel-wheel pandas numpy scipy scikit-learn
```

---

## Quick Start

### 1. Prepare your input
Put your SMILES in one of these formats:

**Option A** — `.smi` file (one SMILES per line, optional name):
```
CC1=CC2=C(NC3=NC...)C=CC2=CC1   mol_001
COC1=CC=C(C=C1)NC1=NC...         mol_002
```

**Option B** — `.csv` file with a `smiles` column:
```
smiles,name
CC1=CC2=C...,mol_001
```

### 2. Download the EGFR protein structure
```bash
# Download from RCSB PDB (required for real docking)
wget https://files.rcsb.org/download/4HJO.pdb -O protein/4HJO.pdb
```
> ⚠️ Without this, Phase 3 uses a stub structure. ADMET (Phase 1+2) still works fully.

### 3. Run the full pipeline
```bash
python run_pipeline.py input/your_molecules.smi
```

### 4. View results
```
output/
├── dashboard.html                    ← Open in browser for interactive results
├── phase1_filtered/
│   ├── passed_phase1.csv             ← Filtered molecules + properties
│   └── all_molecules_phase1.csv      ← All molecules + filter reasons
├── phase2_admet/
│   ├── all_admet_results.csv         ← Full ADMET profile for all molecules
│   └── passed_phase2.csv             ← ADMET-passed molecules
├── phase3_docking/
│   ├── all_docking_results.csv       ← All docking scores
│   ├── docking_hits.csv              ← Hits ≤ −7.0 kcal/mol
│   └── docked_poses/                 ← PDBQT pose files
├── phase4_analysis/
│   ├── final_shortlist.csv           ← MAIN RESULT: ranked shortlist
│   └── full_analysis.csv             ← All scores + features merged
└── pipeline_summary.json             ← Run statistics
```

---

## Run Options

```bash
# Full pipeline (default)
python run_pipeline.py input/molecules.smi

# Skip docking (fast ADMET-only mode, ~30 seconds)
python run_pipeline.py input/molecules.smi --skip-docking

# Higher-quality docking (slower, better poses)
python run_pipeline.py input/molecules.smi --exhaustiveness 16

# Run individual phases
python phase1_filter.py   input/molecules.smi
python phase2_admet.py    output/phase1_filtered/passed_for_phase2.smi
python phase3_docking.py  output/phase2_admet/passed_for_phase3.smi
python phase4_analysis.py output/phase3_docking/docking_hits.csv output/phase2_admet/all_admet_results.csv
```

---

## Phase Details

### Phase 1 — Drug-likeness Filtering
| Filter         | Criteria                           | Tool  |
|----------------|------------------------------------|-------|
| SMILES validity| RDKit parse                        | RDKit |
| Deduplication  | Canonical SMILES                   | RDKit |
| Lipinski Ro5   | MW≤500, LogP≤5, HBD≤5, HBA≤10     | RDKit |
| Veber rules    | RotBonds≤10, TPSA≤140              | RDKit |
| PAINS filter   | PAINS_A/B/C catalogs               | RDKit |

### Phase 2 — ADMET Prediction
| Property             | Model                     | Hard Fail Threshold   |
|----------------------|---------------------------|-----------------------|
| Caco-2 permeability  | QSAR (LogP/TPSA/MW)       | LogPapp < −6.0        |
| Oral bioavailability | MPO-inspired composite    | < 30%                 |
| hERG cardiotoxicity  | Structural alert score    | Warning only (class)  |
| AMES mutagenicity    | Kazius/Brenk SMARTS       | High risk = fail      |
| Hepatotoxicity (DILI)| Reactive metabolite model | Score ≥ 5 = fail      |
| BBB penetration      | TPSA/HBD/MW heuristic     | Informational         |
| CYP inhibition       | Lipophilicity rules       | Warning               |

> **Note for EGFR inhibitor class**: hERG risk and hepatotoxicity are known class liabilities
> (erlotinib, gefitinib are also flagged). These are treated as warnings, not knockouts.
> Always validate experimentally.

### Phase 3 — Molecular Docking (AutoDock Vina)
- **Target**: EGFR kinase domain, PDB: 4HJO (erlotinib co-crystal)
- **Binding box**: center (22.6, 3.0, 51.8), size 25×25×25 Å
- **Key residues**: Met793 (hinge), Lys745 (ATP pocket), Thr790 (gatekeeper), Cys797 (covalent)
- **Hit cutoff**: ≤ −7.0 kcal/mol
- **Exhaustiveness**: 8 (default), 16 recommended for publication

### Phase 4 — Post-Docking Analysis
- Tanimoto similarity to erlotinib/gefitinib
- Hinge-binding motif detection (aminopyrimidine/aminopyridine patterns)
- Michael acceptor detection (covalent warhead — 3rd gen potential)
- Murcko scaffold diversity (MaxMin selection)
- Composite score (affinity 40% + ADMET 30% + structural features 30%)

---

## EGFR Binding Site Reference

| Residue | Role              | Interaction Type    | Notes                        |
|---------|-------------------|---------------------|------------------------------|
| Met793  | Hinge             | H-bond              | Critical — all approved drugs|
| Lys745  | ATP pocket        | Salt bridge/H-bond  | Positioning                  |
| Thr790  | Gatekeeper        | H-bond/hydrophobic  | T790M = resistance           |
| Cys797  | Covalent site     | Covalent/H-bond     | 3rd gen target               |
| Asp855  | DFG motif         | Coordination        | Inactive conformation        |
| Phe856  | Hydrophobic       | π-stacking          | Back pocket                  |

---

## Recommended Online Validation Tools

After running this pipeline, validate your top candidates with:

| Tool         | URL                                | Use Case                    |
|--------------|------------------------------------|-----------------------------|
| ADMETlab 2.0 | admetmesh.scbdd.com                | Comprehensive ADMET profiling|
| pkCSM        | biosig.lab.uq.edu.au/pkcsm         | ADMET + toxicity             |
| SwissADME    | swissadme.ch                       | Drug-likeness + BOILED-egg  |
| ProTox-II    | tox-new.charite.de                 | Toxicity prediction          |
| PLIP         | plip-web.biotec.tu-dresden.de      | Protein-ligand interactions  |

---

## Files

```
egfr_pipeline/
├── run_pipeline.py          # Master runner
├── phase1_filter.py         # RDKit drug-likeness filtering
├── phase2_admet.py          # ADMET property prediction
├── phase3_docking.py        # AutoDock Vina docking
├── phase4_analysis.py       # Post-docking analysis
├── input/
│   └── generated_molecules.smi   # Your GraphInvent output goes here
├── protein/
│   └── 4HJO.pdb             # Download from RCSB and place here
└── output/
    └── dashboard.html        # Interactive results dashboard
```

---

*Pipeline version 1.0 · EGFR target · GraphInvent integration*
