"""
debug_vina.py — Run this to diagnose why docking is failing.
Usage:  python debug_vina.py

It will:
  1. Show you what Vina executable is found
  2. Prepare ONE test ligand (gefitinib — a known EGFR inhibitor)
  3. Run Vina on it with full raw output printed
  4. Tell you exactly what is wrong
"""

import os, sys, subprocess, platform, shutil
from pathlib import Path

# ── Make sure we can import rdkit ────────────────────────────────────────────
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Chem.rdForceFieldHelpers import MMFFOptimizeMolecule
    from rdkit.Chem import rdPartialCharges
except ImportError:
    print("ERROR: RDKit not installed. Run: pip install rdkit")
    sys.exit(1)

print("=" * 60)
print("  VINA DOCKING DEBUGGER")
print("=" * 60)
print(f"  Platform : {platform.system()} {platform.release()}")
print(f"  Python   : {sys.version.split()[0]}")
print(f"  CWD      : {os.getcwd()}")
print()

# ── Step 1: Find Vina ────────────────────────────────────────────────────────
print("[1] Searching for Vina executable...")

is_win = platform.system() == "Windows"
candidates = (["vina.exe", "vina_1.2.7_windows_x86_64.exe"] if is_win
              else ["vina", "vina_1.2.7_linux_x86_64", "vina_1.2.7_mac_x86_64"])

vina_exe = None
for name in candidates:
    if Path(name).exists():
        vina_exe = str(Path(name).resolve())
        print(f"    Found in project folder: {vina_exe}")
        break
    path = shutil.which(name)
    if path:
        vina_exe = path
        print(f"    Found in PATH: {vina_exe}")
        break

if not vina_exe:
    print("    ERROR: Vina not found!")
    print("    Download from: https://github.com/ccsb-scripps/AutoDock-Vina/releases")
    if is_win:
        print("    Get: vina_1.2.7_windows_x86_64.exe  -> rename to vina.exe")
        print("    Place vina.exe in this folder:", os.getcwd())
    sys.exit(1)

# ── Step 2: Check Vina runs at all ───────────────────────────────────────────
print()
print("[2] Testing Vina executable runs...")
try:
    r = subprocess.run([vina_exe, "--version"],
                       capture_output=True, encoding="utf-8", errors="replace", timeout=10)
    out = (r.stdout + r.stderr).strip()
    print(f"    Vina version output: {out[:80]}")
    if r.returncode != 0 and not out:
        print("    WARNING: Vina returned no output — may be corrupted or wrong architecture")
except Exception as e:
    print(f"    ERROR running Vina: {e}")
    sys.exit(1)

# ── Step 3: Check protein file ───────────────────────────────────────────────
print()
print("[3] Checking EGFR protein file...")

pdb_path   = "protein/4HJO.pdb"
pdbqt_path = "protein/4HJO.pdbqt"

if not os.path.exists(pdb_path):
    print(f"    ERROR: {pdb_path} not found!")
    print("    Download from: https://files.rcsb.org/download/4HJO.pdb")
    sys.exit(1)
print(f"    PDB file found: {pdb_path} ({os.path.getsize(pdb_path)//1024} KB)")

if not os.path.exists(pdbqt_path):
    print(f"    WARNING: {pdbqt_path} not found — will attempt to create it")
else:
    print(f"    PDBQT found: {pdbqt_path} ({os.path.getsize(pdbqt_path)//1024} KB)")
    # Check it has ATOM lines
    with open(pdbqt_path) as f:
        atom_lines = [l for l in f if l.startswith("ATOM")]
    print(f"    PDBQT ATOM lines: {len(atom_lines)}")
    if len(atom_lines) == 0:
        print("    ERROR: PDBQT has no ATOM lines — it is invalid! Delete it and re-run the pipeline.")
        sys.exit(1)
    # Sample atom line
    sample = atom_lines[0].rstrip()
    print(f"    Sample ATOM line (len={len(sample)}): {sample[:79]}")

# ── Step 4: Prepare test ligand (gefitinib) ───────────────────────────────────
print()
print("[4] Preparing test ligand (gefitinib)...")

os.makedirs("debug_output", exist_ok=True)

GEFITINIB = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"
mol = Chem.MolFromSmiles(GEFITINIB)
mol = Chem.AddHs(mol)
params = AllChem.ETKDGv3()
params.randomSeed = 42
result = AllChem.EmbedMolecule(mol, params)
if result == -1:
    AllChem.EmbedMolecule(mol, AllChem.ETKDGv2())
MMFFOptimizeMolecule(mol, maxIters=2000)
rdPartialCharges.ComputeGasteigerCharges(mol)
conf = mol.GetConformer()

def get_ad_type(atom):
    sym = atom.GetSymbol()#.upper()
    h_donor = atom.GetTotalNumHs() > 0
    return {"C": "C", "N": "NA" if h_donor else "N", "O": "OA",
            "S": "SA", "H": "HD", "P": "P", "F": "F",
            "CL": "CL", "BR": "BR", "I": "I"}.get(sym, "C")

non_h = [a for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
lines = ["REMARK  Name = gefitinib", "ROOT"]
for i, atom in enumerate(non_h):
    idx = atom.GetIdx()
    pos = conf.GetAtomPosition(idx)
    try:
        charge = float(atom.GetPropsAsDict().get("_GasteigerCharge", 0.0))
        if charge != charge: charge = 0.0
    except: charge = 0.0
    sym  = atom.GetSymbol()
    ad_t = get_ad_type(atom)
    lines.append(
        f"ATOM  {i+1:5d}  {sym:<3} LIG A   1    "
        f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}"
        f"  1.00  0.00    {charge:6.3f} {ad_t:<2}"
    )
lines += ["ENDROOT", "TORSDOF 0"]

lig_path = "debug_output/gefitinib_test.pdbqt"
out_path = "debug_output/gefitinib_docked.pdbqt"
with open(lig_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print(f"    Written: {lig_path}")
print(f"    ATOM lines: {len([l for l in lines if l.startswith('ATOM')])}")
sample_atom = [l for l in lines if l.startswith("ATOM")][0]
print(f"    Sample line (len={len(sample_atom)}): {sample_atom}")

# ── Step 5: Run Vina with FULL output ────────────────────────────────────────
print()
print("[5] Running Vina docking (this takes ~30 seconds)...")
print("    Command:")

cmd = [
    vina_exe,
    "--receptor", pdbqt_path,
    "--ligand",   lig_path,
    "--out",      out_path,
    "--center_x", "22.6",
    "--center_y", "3.0",
    "--center_z", "51.8",
    "--size_x",   "25",
    "--size_y",   "25",
    "--size_z",   "25",
    "--exhaustiveness", "4",
    "--num_modes", "5",
]
print("   ", " ".join(cmd))
print()

try:
    result = subprocess.run(
        cmd, capture_output=True,
        encoding="utf-8", errors="replace",
        timeout=120
    )
    stdout = result.stdout
    stderr = result.stderr
    combined = stdout + stderr

    print("    --- RAW VINA STDOUT ---")
    print(stdout if stdout else "(empty)")
    print("    --- RAW VINA STDERR ---")
    print(stderr if stderr else "(empty)")
    print("    --- END RAW OUTPUT ---")
    print()
    print(f"    Return code: {result.returncode}")

except subprocess.TimeoutExpired:
    print("    ERROR: Vina timed out after 120 seconds")
    sys.exit(1)
except Exception as e:
    print(f"    ERROR: {e}")
    sys.exit(1)

# ── Step 6: Parse results ─────────────────────────────────────────────────────
print()
print("[6] Parsing results...")

# Try stdout parse
affinities = []
in_table = False
for line in combined.splitlines():
    if "-----+------------" in line:
        in_table = True
        continue
    if in_table:
        parts = line.strip().split()
        if parts and parts[0].isdigit():
            try:
                affinities.append(float(parts[1]))
            except:
                break

print(f"    Affinities from stdout: {affinities}")

# Try output PDBQT parse
if os.path.exists(out_path):
    pdbqt_affinities = []
    with open(out_path) as f:
        for line in f:
            if "REMARK VINA RESULT" in line:
                try:
                    pdbqt_affinities.append(float(line.split()[3]))
                except:
                    pass
    print(f"    Affinities from output PDBQT: {pdbqt_affinities}")
    print(f"    Output file size: {os.path.getsize(out_path)} bytes")
else:
    print("    Output PDBQT was NOT created by Vina")

# ── Step 7: Diagnosis ─────────────────────────────────────────────────────────
print()
print("=" * 60)
print("  DIAGNOSIS")
print("=" * 60)

all_affinities = affinities or (pdbqt_affinities if os.path.exists(out_path) else [])

if all_affinities:
    print(f"  SUCCESS! Docking works. Best affinity: {all_affinities[0]:.2f} kcal/mol")
    print()
    print("  The pipeline should work now. If you still see 'Docking failed',")
    print("  the issue is specific to individual molecule PDBQT preparation.")
    print("  Check output/phase3_docking/ligands/ for malformed .pdbqt files.")
elif result.returncode != 0:
    print(f"  Vina returned error code {result.returncode}")
    if "Cannot read receptor" in combined or "Cannot open" in combined:
        print("  -> PROBLEM: Receptor PDBQT is invalid or missing")
        print("  -> FIX: Delete protein/4HJO.pdbqt and re-run the pipeline")
    elif "Cannot read ligand" in combined:
        print("  -> PROBLEM: Ligand PDBQT format is rejected by Vina")
        print("  -> FIX: Install OpenBabel for better ligand preparation:")
        print("     https://github.com/openbabel/openbabel/releases")
    elif "ERROR" in combined.upper():
        print("  -> Vina error message found in output above — read it carefully")
    else:
        print("  -> Unknown error — read the raw output above")
else:
    print("  Vina ran (return code 0) but produced no affinity scores.")
    if not combined.strip():
        print("  -> PROBLEM: Vina output is completely empty")
        print("  -> This usually means the receptor PDBQT has no ATOM lines")
        print("  -> FIX: Delete protein/4HJO.pdbqt and re-run pipeline to regenerate it")
        print("  -> OR: Install OpenBabel and run:")
        print(f"     obabel protein/4HJO.pdb -O protein/4HJO.pdbqt -xr")
    else:
        print("  -> Vina ran but scoring table is missing from output")
        print("  -> Read the raw output above to understand why")

print()
print("  Save this full output and share it if you need further help.")
print("=" * 60)
