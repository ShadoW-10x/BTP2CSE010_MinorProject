"""
EGFR Drug Discovery Pipeline — Master Runner
=============================================
Run all phases sequentially:
  Phase 1: Validity + Drug-likeness filtering
  Phase 2: ADMET prediction
  Phase 3: Molecular docking (AutoDock Vina vs EGFR PDB:4HJO)
  Phase 4: Post-docking analysis & final shortlisting

Usage:
  python run_pipeline.py                          # use default input file
  python run_pipeline.py input/my_molecules.smi   # specify SMILES file
  python run_pipeline.py input/my_molecules.csv   # CSV with 'smiles' column
  python run_pipeline.py input/mols.smi --skip-docking   # skip phase 3 (fast mode)
  python run_pipeline.py input/mols.smi --exhaustiveness 16  # deeper docking search
"""

import os
import sys
import json
import time
import argparse
import logging
from datetime import datetime

# ── Setup ────────────────────────────────────────────────────────────────────
os.makedirs("output/logs", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [PIPELINE] %(message)s",
    handlers=[
        logging.FileHandler("output/logs/pipeline.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)


def banner(text: str):
    width = 60
    log.info("=" * width)
    log.info(f"  {text}")
    log.info("=" * width)


def run_pipeline(input_file: str, skip_docking: bool = False,
                  exhaustiveness: int = 8):

    start_time = time.time()
    summary = {"input": input_file, "timestamp": datetime.now().isoformat(), "phases": {}}

    # ═══════════════════════════════════════════════════════════════════════
    banner("PHASE 1 — Validity & Drug-likeness Filtering")
    # ═══════════════════════════════════════════════════════════════════════
    t0 = time.time()
    try:
        import phase1_filter as p1
        stats1, passed1 = p1.run(input_file)
        summary["phases"]["phase1"] = {**stats1, "time_sec": round(time.time() - t0, 1), "status": "ok"}
        log.info(f"Phase 1 complete ✅ — {stats1['passed']} molecules passed")
    except Exception as e:
        log.error(f"Phase 1 FAILED: {e}")
        summary["phases"]["phase1"] = {"status": "failed", "error": str(e)}
        return summary

    phase2_input = "output/phase1_filtered/passed_for_phase2.smi"
    if not os.path.exists(phase2_input) or os.path.getsize(phase2_input) == 0:
        log.error("No molecules passed Phase 1. Stopping pipeline.")
        return summary

    # ═══════════════════════════════════════════════════════════════════════
    banner("PHASE 2 — ADMET Property Prediction")
    # ═══════════════════════════════════════════════════════════════════════
    t0 = time.time()
    try:
        import phase2_admet as p2
        stats2, passed2 = p2.run(phase2_input)
        summary["phases"]["phase2"] = {**stats2, "time_sec": round(time.time() - t0, 1), "status": "ok"}
        log.info(f"Phase 2 complete ✅ — {stats2['admet_passed']} molecules passed")
    except Exception as e:
        log.error(f"Phase 2 FAILED: {e}")
        summary["phases"]["phase2"] = {"status": "failed", "error": str(e)}
        return summary

    phase3_input = "output/phase2_admet/passed_for_phase3.smi"
    if not os.path.exists(phase3_input) or os.path.getsize(phase3_input) == 0:
        log.warning("No molecules passed Phase 2 ADMET filters.")
        log.info("Falling back to all Phase 1 passed molecules for docking...")
        phase3_input = phase2_input

    # ═══════════════════════════════════════════════════════════════════════
    if skip_docking:
        banner("PHASE 3 — Molecular Docking [SKIPPED]")
        log.info("Docking skipped (--skip-docking flag). Running Phase 4 on ADMET results.")

        # Create dummy docking file from ADMET passed molecules for Phase 4
        import pandas as pd
        admet_df = pd.read_csv("output/phase2_admet/passed_phase2.csv")
        admet_df["best_affinity_kcal_mol"] = None
        admet_df["docking_status"] = "skipped"
        os.makedirs("output/phase3_docking", exist_ok=True)
        admet_df.to_csv("output/phase3_docking/docking_hits.csv", index=False)
        summary["phases"]["phase3"] = {"status": "skipped"}

    else:
        banner("PHASE 3 — Molecular Docking (EGFR / AutoDock Vina)")
        # ═══════════════════════════════════════════════════════════════════════
        t0 = time.time()
        try:
            import phase3_docking as p3
            stats3, hits3 = p3.run(phase3_input, exhaustiveness=exhaustiveness)
            if stats3:
                summary["phases"]["phase3"] = {**stats3, "time_sec": round(time.time() - t0, 1), "status": "ok"}
                log.info(f"Phase 3 complete ✅ — {stats3.get('hits_le_minus7', 0)} docking hits")
            else:
                summary["phases"]["phase3"] = {"status": "failed", "error": "No results"}
        except Exception as e:
            log.error(f"Phase 3 FAILED: {e}")
            log.info("Continuing to Phase 4 with available docking data...")
            summary["phases"]["phase3"] = {"status": "failed", "error": str(e)}

    # ═══════════════════════════════════════════════════════════════════════
    banner("PHASE 4 — Post-Docking Analysis & Final Shortlist")
    # ═══════════════════════════════════════════════════════════════════════
    t0 = time.time()
    docking_csv = "output/phase3_docking/docking_hits.csv"
    admet_csv   = "output/phase2_admet/all_admet_results.csv"

    # If docking failed/skipped, use ADMET results directly
    if not os.path.exists(docking_csv):
        import shutil
        admet_for_p4 = pd.read_csv(admet_csv)
        admet_for_p4["best_affinity_kcal_mol"] = None
        admet_for_p4["docking_status"] = "not_run"
        os.makedirs("output/phase3_docking", exist_ok=True)
        admet_for_p4.to_csv(docking_csv, index=False)

    try:
        import phase4_analysis as p4
        stats4, shortlist = p4.run(docking_csv, admet_csv)
        summary["phases"]["phase4"] = {**stats4, "time_sec": round(time.time() - t0, 1), "status": "ok"}
        log.info(f"Phase 4 complete ✅ — {stats4['shortlist_size']} molecules shortlisted")
    except Exception as e:
        log.error(f"Phase 4 FAILED: {e}")
        summary["phases"]["phase4"] = {"status": "failed", "error": str(e)}

    # ═══════════════════════════════════════════════════════════════════════
    summary["total_time_sec"] = round(time.time() - start_time, 1)
    banner("PIPELINE COMPLETE")

    # ── Print final summary ───────────────────────────────────────────────
    p1s = summary["phases"].get("phase1", {})
    p2s = summary["phases"].get("phase2", {})
    p3s = summary["phases"].get("phase3", {})
    p4s = summary["phases"].get("phase4", {})

    log.info(f"\n{'─'*60}")
    log.info(f"  📥 Input molecules        : {p1s.get('total_input', '?')}")
    log.info(f"  🔬 Phase 1 passed         : {p1s.get('passed', '?')}")
    log.info(f"  💊 Phase 2 ADMET passed   : {p2s.get('admet_passed', '?')}")
    log.info(f"  🎯 Phase 3 docking hits   : {p3s.get('hits_le_minus7', 'skipped')}")
    log.info(f"  🏆 Final shortlist        : {p4s.get('shortlist_size', '?')} molecules")
    log.info(f"  ⏱  Total time            : {summary['total_time_sec']}s")
    log.info(f"{'─'*60}")
    log.info(f"\n  Output files:")
    log.info(f"    output/phase1_filtered/passed_phase1.csv")
    log.info(f"    output/phase2_admet/all_admet_results.csv")
    log.info(f"    output/phase3_docking/docking_hits.csv")
    log.info(f"    output/phase4_analysis/final_shortlist.csv   ← MAIN RESULT")
    log.info(f"    output/phase4_analysis/full_analysis.csv")

    with open("output/pipeline_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return summary


# ─── CLI ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EGFR Drug Discovery Pipeline")
    parser.add_argument("input", nargs="?",
                        default="input/generated_molecules.smi",
                        help="Path to input SMILES file (.smi or .csv)")
    parser.add_argument("--skip-docking", action="store_true",
                        help="Skip Phase 3 docking (fast ADMET-only mode)")
    parser.add_argument("--exhaustiveness", type=int, default=8,
                        help="AutoDock Vina exhaustiveness (default 8, higher=slower+better)")
    args = parser.parse_args()

    run_pipeline(
        input_file=args.input,
        skip_docking=args.skip_docking,
        exhaustiveness=args.exhaustiveness
    )
