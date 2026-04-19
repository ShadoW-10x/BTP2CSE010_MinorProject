"""
PHASE 3: Molecular Docking against EGFR (PDB: 4HJO)
=====================================================
Windows-compatible version — uses AutoDock Vina EXECUTABLE (not the
Python vina package which doesn't install on Windows).

SETUP (one-time, choose your method):
-------------------------------------
METHOD A — AutoDock Vina executable (Recommended, free)
  1. Download from: https://github.com/ccsb-scripps/AutoDock-Vina/releases
     -> Windows: vina_1.2.7_windows_x86_64.exe
     -> Linux:   vina_1.2.7_linux_x86_64
     -> macOS:   vina_1.2.7_mac_x86_64
  2. Rename to:  vina.exe  (Windows)  or  vina  (Linux/Mac)
  3. Place in:   this project folder  OR  add to PATH

METHOD B — DiffDock (Google Colab, no install needed)
  Run the helper notebook this script generates: tools/diffdock_colab.ipynb
  Then paste results back into output/phase3_docking/docking_hits.csv

METHOD C — GNINA (Linux only, GPU-accelerated)
  pip install gnina  or  conda install -c conda-forge gnina

PROTEIN STRUCTURE (required for real scores):
  Download 4HJO.pdb from https://files.rcsb.org/download/4HJO.pdb
  Place at: protein/4HJO.pdb
"""

import os
import sys
import json
import logging
import subprocess
import shutil
import platform
import urllib.request
import pandas as pd
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.rdForceFieldHelpers import MMFFOptimizeMolecule

RDLogger.DisableLog("rdApp.*")

import sys, io
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [PHASE3] %(message)s",
    handlers=[
        logging.FileHandler("output/logs/phase3.log", encoding="utf-8"),
        # Force UTF-8 on Windows stdout to prevent cp1252 UnicodeEncodeError
        logging.StreamHandler(io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
                              if hasattr(sys.stdout, "buffer") else sys.stdout)
    ]
)
log = logging.getLogger(__name__)

# --- EGFR Binding Box (PDB: 4HJO, erlotinib co-crystal centroid) ------------
EGFR_BOX = {
    "center_x": 22.6, "center_y": 3.0,  "center_z": 51.8,
    "size_x":   25.0, "size_y":   25.0, "size_z":   25.0,
}
EGFR_PDB_ID   = "4HJO"
PROTEIN_DIR   = "protein"
DOCKING_DIR   = "output/phase3_docking"
TOOLS_DIR     = "tools"


# ===============================================================================
#  TOOL DETECTION
# ===============================================================================

def find_vina():
    """
    Find the AutoDock Vina executable.
    Searches: project folder, PATH, common install locations.
    """
    is_win = platform.system() == "Windows"

    candidates = (
        ["vina.exe", "vina_1.2.7_windows_x86_64.exe", "vina_win32.exe"] if is_win
        else ["vina", "vina_1.2.7_linux_x86_64", "vina_1.2.5_linux_x86_64",
              "vina_1.2.7_mac_x86_64", "autodock_vina"]
    )

    # Search project folder first
    for name in candidates:
        local = Path(name)
        if local.exists():
            log.info(f"  Found Vina in project folder: {local}")
            return str(local.resolve())

    # Search PATH
    for name in candidates:
        path = shutil.which(name)
        if path:
            log.info(f"  Found Vina in PATH: {path}")
            return path

    # Common install dirs (Windows)
    if is_win:
        search_dirs = [
            r"C:\Program Files\AutoDock Vina",
            r"C:\tools",
            os.path.expanduser(r"~\Downloads"),
            os.path.expanduser(r"~\Desktop"),
        ]
        for d in search_dirs:
            for name in candidates:
                p = Path(d) / name
                if p.exists():
                    log.info(f"  Found Vina at: {p}")
                    return str(p)

    return None


def find_obabel():
    """Find OpenBabel executable (cross-platform)."""
    candidates = ["obabel.exe", "obabel"] if platform.system() == "Windows" else ["obabel"]
    for name in candidates:
        path = shutil.which(name)
        if path:
            return path
    if platform.system() == "Windows":
        for d in [r"C:\Program Files\OpenBabel-3.1.1",
                  r"C:\Program Files (x86)\OpenBabel-3.1.1"]:
            p = Path(d) / "obabel.exe"
            if p.exists():
                return str(p)
    return None


# ===============================================================================
#  PROTEIN PREPARATION
# ===============================================================================

def download_pdb(pdb_id, out_path):
    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    log.info(f"  Downloading {pdb_id} from RCSB...")
    try:
        urllib.request.urlretrieve(url, out_path)
        log.info(f"  Saved to: {out_path}")
        return True
    except Exception as e:
        log.warning(f"  Download failed: {e}")
        log.warning(f"  Please manually download: {url}")
        log.warning(f"  and save to: {out_path}")
        return False


def prepare_receptor_pdbqt(pdb_path, pdbqt_path):
    """Prepare receptor PDBQT — tries obabel first, then manual fallback."""
    obabel = find_obabel()
    if obabel:
        try:
            result = subprocess.run(
                [obabel, pdb_path, "-O", pdbqt_path, "-xr",
                 "--partialcharge", "gasteiger"],
                capture_output=True, text=True, timeout=120
            )
            if os.path.exists(pdbqt_path) and os.path.getsize(pdbqt_path) > 100:
                log.info("  Receptor prepared with OpenBabel")
                return True
        except Exception as e:
            log.warning(f"  obabel receptor prep failed: {e}")

    log.warning("  Using basic PDB->PDBQT fallback (install OpenBabel for better results)")
    log.warning("  OpenBabel Windows download: https://github.com/openbabel/openbabel/releases")
    _manual_receptor_pdbqt(pdb_path, pdbqt_path)
    return os.path.exists(pdbqt_path)


def _manual_receptor_pdbqt(pdb_path, pdbqt_path):
    """Minimal PDB -> PDBQT: keep ATOM lines, add charge/type columns."""
    atom_type_map = {
        "C": "C",  "N": "N",  "O": "OA", "S": "SA",
        "H": "HD", "P": "P",  "F": "F",  "CL": "CL",
        "BR": "BR","I": "I",  "ZN": "ZN","MG": "MG",
    }
    lines_out = []
    with open(pdb_path) as fh:
        for line in fh:
            rec = line[:6].strip()
            if rec == "ATOM":
                elem = line[76:78].strip().upper() if len(line) > 76 else ""
                if not elem:
                    raw = line[12:16].strip().lstrip("0123456789")
                    elem = raw[0].upper() if raw else "C"
                at = atom_type_map.get(elem, "C")
                lines_out.append(f"{line[:66].rstrip():<66}  0.000 {at}\n")
    lines_out.append("END\n")
    with open(pdbqt_path, "w") as fh:
        fh.writelines(lines_out)


# ===============================================================================
#  LIGAND PREPARATION  (no meeko, no vina Python package needed)
# ===============================================================================

def smiles_to_pdbqt(smiles, name, out_path):
    """
    SMILES -> 3D conformer (RDKit) -> PDBQT (obabel or RDKit fallback)
    Fully cross-platform, no meeko/vina Python package required.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False

    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    if AllChem.EmbedMolecule(mol, params) == -1:
        if AllChem.EmbedMolecule(mol, AllChem.ETKDGv2()) == -1:
            AllChem.EmbedMolecule(mol, AllChem.ETDG())

    try:
        MMFFOptimizeMolecule(mol, maxIters=2000)
    except Exception:
        try:
            AllChem.UFFOptimizeMolecule(mol)
        except Exception:
            pass

    if mol.GetNumConformers() == 0:
        log.warning(f"    Could not generate 3D conformer for {name}")
        return False

    # Write SDF
    sdf_path = out_path.replace(".pdbqt", ".sdf")
    writer = Chem.SDWriter(sdf_path)
    mol.SetProp("_Name", name)
    writer.write(mol)
    writer.close()

    # Try obabel SDF -> PDBQT
    obabel = find_obabel()
    if obabel:
        try:
            result = subprocess.run(
                [obabel, sdf_path, "-O", out_path,
                 "--partialcharge", "gasteiger", "-h"],
                capture_output=True, text=True, timeout=30
            )
            if os.path.exists(out_path) and os.path.getsize(out_path) > 50:
                return True
        except Exception:
            pass

    # Fallback: pure RDKit PDBQT writer (no external tools needed)
    return _rdkit_to_pdbqt(mol, name, out_path)


def _rdkit_to_pdbqt(mol, name, out_path):
    """Write a Vina-compatible PDBQT from an RDKit mol (zero external dependencies)."""
    from rdkit.Chem import rdPartialCharges
    try:
        rdPartialCharges.ComputeGasteigerCharges(mol)
    except Exception:
        pass

    conf = mol.GetConformer()

    def get_ad_type(atom):
        sym = atom.GetSymbol()#.upper()
        h_donor = atom.GetTotalNumHs() > 0
        return {"C": "C", "N": "NA" if h_donor else "N", "O": "OA",
                "S": "SA", "H": "HD", "P": "P", "F": "F",
                "CL": "CL", "BR": "BR", "I": "I"}.get(sym, "C")

    non_h = [a for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
    lines = [f"REMARK  Name = {name}", "ROOT"]

    for i, atom in enumerate(non_h):
        idx = atom.GetIdx()
        pos = conf.GetAtomPosition(idx)
        try:
            charge = float(atom.GetPropsAsDict().get("_GasteigerCharge", 0.0))
            if charge != charge:
                charge = 0.0
        except Exception:
            charge = 0.0
        sym    = atom.GetSymbol()
        ad_t   = get_ad_type(atom)
        # Vina requires atom type at cols 78-79 (0-indexed 77-78), line must be 79+ chars
        # Format: 66 cols standard PDB | 10 cols charge | space | 2 cols atom type
        lines.append(
            f"ATOM  {i+1:5d}  {sym:<3} LIG A   1    "
            f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}"
            f"  1.00  0.00    {charge:6.3f} {ad_t:<2}"
        )

    lines += ["ENDROOT", "TORSDOF 0"]
    with open(out_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return True


# ===============================================================================
#  DOCKING  — Vina subprocess (Windows/Linux/Mac)
# ===============================================================================

def dock_vina_exe(vina_exe, receptor, ligand, out, box,
                  exhaustiveness=8, n_poses=5):
    cmd = [
        vina_exe,
        "--receptor",      receptor,
        "--ligand",        ligand,
        "--out",           out,
        "--center_x",      str(box["center_x"]),
        "--center_y",      str(box["center_y"]),
        "--center_z",      str(box["center_z"]),
        "--size_x",        str(box["size_x"]),
        "--size_y",        str(box["size_y"]),
        "--size_z",        str(box["size_z"]),
        "--exhaustiveness",str(exhaustiveness),
        "--num_modes",     str(n_poses),
        "--energy_range",  "5",
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, timeout=300,
            # Explicit utf-8 encoding prevents cp1252 crash on Windows
            encoding="utf-8", errors="replace"
        )
        affinities = _parse_vina_stdout(result.stdout + result.stderr)
        if not affinities and os.path.exists(out):
            affinities = _parse_vina_pdbqt(out)
        return affinities
    except subprocess.TimeoutExpired:
        log.warning("    Vina timeout")
        return []
    except Exception as e:
        log.warning(f"    Vina error: {e}")
        return []


def _parse_vina_stdout(text):
    affinities = []
    in_table = False
    for line in text.splitlines():
        if "-----+------------" in line:
            in_table = True
            continue
        if in_table:
            parts = line.strip().split()
            if parts and parts[0].isdigit():
                try:
                    affinities.append(round(float(parts[1]), 2))
                except (ValueError, IndexError):
                    break
    return affinities


def _parse_vina_pdbqt(pdbqt_path):
    affinities = []
    with open(pdbqt_path) as fh:
        for line in fh:
            if "REMARK VINA RESULT" in line:
                try:
                    affinities.append(round(float(line.split()[3]), 2))
                except Exception:
                    pass
    return affinities


# ===============================================================================
#  DIFFDOCK COLAB NOTEBOOK GENERATOR
# ===============================================================================

def generate_diffdock_notebook(smiles_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    with open(smiles_path) as f:
        lines = [l.strip() for l in f if l.strip()]
    smiles_list = []
    for line in lines[:20]:
        parts = line.split()
        smiles_list.append({
            "smiles": parts[0],
            "name": parts[1] if len(parts) > 1 else f"mol_{len(smiles_list):03d}"
        })

    nb = {
        "nbformat": 4, "nbformat_minor": 4,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "accelerator": "GPU"
        },
        "cells": [
            {
                "cell_type": "markdown", "metadata": {},
                "source": [
                    "# DiffDock — EGFR Docking (Google Colab)\n\n",
                    "**Runtime -> Change runtime type -> T4 GPU** before running.\n\n",
                    "After running all cells, download `diffdock_results.csv`\n",
                    "and place it at `output/phase3_docking/docking_hits.csv` in your pipeline folder."
                ]
            },
            {
                "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": [
                    "# Install DiffDock\n",
                    "!git clone https://github.com/gcorso/DiffDock.git\n",
                    "%cd DiffDock\n",
                    "!pip install -q -r requirements.txt\n",
                    "!pip install -q biopython e3nn spyrmsd pandas rdkit\n",
                ]
            },
            {
                "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": [
                    "# Download EGFR structure & clean it\n",
                    "import urllib.request\n",
                    "urllib.request.urlretrieve('https://files.rcsb.org/download/4HJO.pdb', '4HJO.pdb')\n",
                    "with open('4HJO.pdb') as f:\n",
                    "    lines = [l for l in f if l.startswith('ATOM') or l.startswith('END')]\n",
                    "with open('4HJO_clean.pdb', 'w') as f:\n",
                    "    f.writelines(lines)\n",
                    "print('Protein ready OK')\n",
                ]
            },
            {
                "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": [
                    "# Prepare molecule input\n",
                    "import pandas as pd\n",
                    f"smiles_data = {json.dumps(smiles_list, indent=2)}\n",
                    "df = pd.DataFrame(smiles_data)\n",
                    "df['protein_path'] = '4HJO_clean.pdb'\n",
                    "df.to_csv('input_molecules.csv', index=False)\n",
                    "print(f'Prepared {len(df)} molecules')\n",
                    "df\n",
                ]
            },
            {
                "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": [
                    "# Run DiffDock\n",
                    "!python inference.py \\\n",
                    "  --protein_ligand_csv input_molecules.csv \\\n",
                    "  --out_dir diffdock_output \\\n",
                    "  --inference_steps 20 \\\n",
                    "  --samples_per_complex 10 \\\n",
                    "  --batch_size 6\n",
                ]
            },
            {
                "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": [
                    "# Collect results\n",
                    "import os, re, pandas as pd\n",
                    "results = []\n",
                    "for mol_dir in os.listdir('diffdock_output'):\n",
                    "    full = os.path.join('diffdock_output', mol_dir)\n",
                    "    if not os.path.isdir(full): continue\n",
                    "    scores = []\n",
                    "    for cf in os.listdir(full):\n",
                    "        if cf.endswith('.sdf'):\n",
                    "            m = re.search(r'confidence([-\\d.]+)', cf)\n",
                    "            if m: scores.append(float(m.group(1)))\n",
                    "    if scores:\n",
                    "        name = mol_dir.split('_')[0]\n",
                    "        row = next((r for r in smiles_data if r['name']==name), {})\n",
                    "        results.append({'name': name, 'smiles': row.get('smiles',''),\n",
                    "            'best_confidence': max(scores), 'best_affinity_kcal_mol': None,\n",
                    "            'docking_status': 'success', 'n_poses': len(scores)})\n",
                    "df_r = pd.DataFrame(results).sort_values('best_confidence', ascending=False)\n",
                    "df_r.to_csv('diffdock_results.csv', index=False)\n",
                    "print(f'Results for {len(df_r)} molecules')\n",
                    "df_r\n",
                ]
            },
            {
                "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": [
                    "# Download results\n",
                    "from google.colab import files\n",
                    "files.download('diffdock_results.csv')\n",
                    "print('Download complete!')\n",
                    "print('Place at: output/phase3_docking/docking_hits.csv')\n",
                ]
            }
        ]
    }

    nb_path = f"{out_dir}/diffdock_colab.ipynb"
    with open(nb_path, "w") as f:
        json.dump(nb, f, indent=2)
    log.info(f"  DiffDock notebook saved: {nb_path}")
    return nb_path


# ===============================================================================
#  MAIN
# ===============================================================================

def run(input_path, out_dir=DOCKING_DIR, vina_path=None,
        exhaustiveness=8, max_molecules=None):

    for d in [out_dir, PROTEIN_DIR, TOOLS_DIR, "output/logs",
              f"{out_dir}/ligands", f"{out_dir}/docked_poses"]:
        os.makedirs(d, exist_ok=True)

    is_win = platform.system() == "Windows"

    # -- Find Vina ---------------------------------------------------------
    vina_exe = vina_path or find_vina()

    if not vina_exe:
        log.warning("")
        log.warning("+------------------------------------------------------+")
        log.warning("|      AutoDock Vina executable NOT FOUND              |")
        log.warning("+------------------------------------------------------+")
        log.warning("")
        log.warning("  OPTION 1: Download Vina (5 min, recommended)")
        log.warning("    URL: https://github.com/ccsb-scripps/AutoDock-Vina/releases")
        if is_win:
            log.warning("    Download : vina_1.2.7_windows_x86_64.exe")
            log.warning("    Rename to: vina.exe")
        else:
            log.warning("    Download : vina_1.2.7_linux_x86_64  (or mac)")
            log.warning("    Run      : chmod +x vina_1.2.7_linux_x86_64 && mv vina_1.2.7_linux_x86_64 vina")
        log.warning("    Place in : egfr_pipeline/ (this folder)")
        log.warning("    Then re-run: python phase3_docking.py")
        log.warning("")
        log.warning("  OPTION 2: DiffDock on Google Colab (no install)")
        nb = generate_diffdock_notebook(input_path, TOOLS_DIR)
        log.warning(f"    Notebook : {nb}")
        log.warning("    Upload to Colab, run all cells, download results")
        log.warning("    Place CSV at: output/phase3_docking/docking_hits.csv")
        log.warning("")
        log.warning("  OPTION 3: Skip docking entirely")
        log.warning("    python run_pipeline.py --skip-docking")
        log.warning("    (Phases 1+2+4 still run -- ADMET shortlist generated)")
        log.warning("")
        return None, None

    log.info(f"Using Vina executable: {vina_exe}")

    # -- Protein -----------------------------------------------------------
    pdb_path   = f"{PROTEIN_DIR}/{EGFR_PDB_ID}.pdb"
    pdbqt_path = f"{PROTEIN_DIR}/{EGFR_PDB_ID}.pdbqt"

    if not os.path.exists(pdb_path):
        ok = download_pdb(EGFR_PDB_ID, pdb_path)
        if not ok:
            log.error(f"Protein file missing. Download 4HJO.pdb -> {pdb_path}")
            return None, None

    if not os.path.exists(pdbqt_path):
        log.info("Preparing receptor PDBQT...")
        prepare_receptor_pdbqt(pdb_path, pdbqt_path)

    # -- Load ligands ------------------------------------------------------
    rows = []
    with open(input_path) as fh:
        for line in fh:
            parts = line.strip().split()
            if parts:
                rows.append({
                    "smiles": parts[0],
                    "name": parts[1] if len(parts) > 1 else f"mol_{len(rows):04d}"
                })
    if max_molecules:
        rows = rows[:max_molecules]
    log.info(f"Molecules to dock: {len(rows)}")

    # -- Dock each ligand --------------------------------------------------
    results = []
    lig_dir   = f"{out_dir}/ligands"
    poses_dir = f"{out_dir}/docked_poses"

    for i, row in enumerate(rows, 1):
        name, smiles = row["name"], row["smiles"]
        log.info(f"  [{i}/{len(rows)}] {name}...")

        lig_pdbqt  = f"{lig_dir}/{name}.pdbqt"
        pose_pdbqt = f"{poses_dir}/{name}_docked.pdbqt"

        if not os.path.exists(lig_pdbqt):
            ok = smiles_to_pdbqt(smiles, name, lig_pdbqt)
            if not ok:
                log.warning(f"    Ligand prep failed — skipping")
                results.append({"name": name, "smiles": smiles,
                                 "best_affinity_kcal_mol": None,
                                 "docking_status": "prep_failed"})
                continue

        affinities = dock_vina_exe(vina_exe, pdbqt_path, lig_pdbqt,
                                    pose_pdbqt, EGFR_BOX, exhaustiveness)
        if affinities:
            results.append({
                "name": name, "smiles": smiles,
                "best_affinity_kcal_mol": affinities[0],
                "pose2_affinity": affinities[1] if len(affinities) > 1 else None,
                "pose3_affinity": affinities[2] if len(affinities) > 2 else None,
                "n_poses": len(affinities),
                "docking_status": "success",
                "pose_file": pose_pdbqt,
            })
            log.info(f"    Best: {affinities[0]} kcal/mol")
        else:
            log.warning(f"    Docking failed")
            results.append({"name": name, "smiles": smiles,
                             "best_affinity_kcal_mol": None,
                             "docking_status": "docking_failed"})

    # -- Save results ------------------------------------------------------
    df = pd.DataFrame(results)
    df.to_csv(f"{out_dir}/all_docking_results.csv", index=False)

    docked = df[df["docking_status"] == "success"].copy()
    docked = docked.sort_values("best_affinity_kcal_mol")

    hits = docked[docked["best_affinity_kcal_mol"] <= -7.0].copy()
    hits.to_csv(f"{out_dir}/docking_hits.csv", index=False)

    with open(f"{out_dir}/passed_for_phase4.smi", "w") as f:
        for _, r in hits.iterrows():
            f.write(f"{r['smiles']} {r['name']}\n")

    stats = {
        "total_submitted": len(rows),
        "successfully_docked": len(docked),
        "hits_le_minus7": len(hits),
        "best_affinity": float(docked["best_affinity_kcal_mol"].min()) if len(docked) else None,
        "mean_affinity": round(float(docked["best_affinity_kcal_mol"].mean()), 2) if len(docked) else None,
    }
    with open(f"{out_dir}/phase3_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    log.info("=" * 55)
    log.info(f"  Submitted           : {stats['total_submitted']}")
    log.info(f"  Successfully docked : {stats['successfully_docked']}")
    log.info(f"  Hits (<= -7 kcal/mol): {stats['hits_le_minus7']}")
    log.info(f"  Best affinity       : {stats['best_affinity']} kcal/mol")
    log.info("=" * 55)

    return stats, hits


# --- CLI --------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Phase 3: EGFR Docking (Windows-compatible)")
    parser.add_argument("input", nargs="?",
                        default="output/phase2_admet/passed_for_phase3.smi",
                        help="Input .smi file from Phase 2")
    parser.add_argument("--vina", default=None,
                        help="Path to Vina executable (optional if in PATH or project folder)")
    parser.add_argument("--exhaustiveness", type=int, default=8,
                        help="Vina exhaustiveness (default 8, higher=slower+better)")
    parser.add_argument("--max-mols", type=int, default=None,
                        help="Limit number of molecules to dock (for testing)")
    args = parser.parse_args()

    run(args.input, vina_path=args.vina,
        exhaustiveness=args.exhaustiveness,
        max_molecules=args.max_mols)
