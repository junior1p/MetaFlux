# Copyright 2024 MetaFlux Authors
# Apache 2.0

"""
Main orchestration pipeline for MetaFlux.
"""

import os
import json

from metaflux.ecoli_core import build_ecoli_core_model
from metaflux.fba import run_fba, print_fba_summary
from metaflux.fva import run_fva
from metaflux.gene_ko import gene_deletion_screen
from metaflux.synthetic_lethality import synthetic_lethality_screen
from metaflux.mfa_13c import run_13C_MFA
from metaflux.visualization import visualize_metaflux


def run_metaflux(
    model=None,
    out_dir: str = "metaflux_output",
    carbon_sources: list = None,
    run_fva: bool = True,
    run_ko: bool = True,
    run_sl: bool = False,
    run_mfa: bool = True,
    fva_fraction: float = 1.0,
) -> dict:
    """
    Full MetaFlux analysis pipeline.

    Args:
        model:          MetabolicModel (None = use built-in E. coli core)
        out_dir:        output directory
        carbon_sources: list of exchange reaction IDs to test as alt carbon sources
        run_fva:        run Flux Variability Analysis
        run_ko:         run single-gene KO screen
        run_sl:         run synthetic lethality screen (slow: O(n²))
        run_mfa:        run 13C MFA with example labeling data
        fva_fraction:   fraction of optimal biomass for FVA constraint

    Returns:
        dict with summary of all results
    """
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 60)
    print("  MetaFlux — Genome-Scale Metabolic Network Analysis")
    print("  FBA + FVA + Gene KO + Synthetic Lethality + 13C MFA")
    print("=" * 60)

    # ── Load model ─────────────────────────────────────────────────────
    if model is None:
        model = build_ecoli_core_model()

    # ── 1. FBA ─────────────────────────────────────────────────────────
    print("\n[1/6] Flux Balance Analysis...")
    fba_result = run_fba(model)
    print_fba_summary(fba_result, model)

    # Carbon source comparison
    cs_results = {}
    if carbon_sources:
        print("\n  Carbon source comparison:")
        for cs_rxn in carbon_sources:
            cs_model = model.copy()
            try:
                cs_model.set_bounds("EX_glc__D_e", 0.0, 0.0)
                cs_model.set_bounds(cs_rxn, -10.0, 0.0)
                cs_fba = run_fba(cs_model)
                cs_results[cs_rxn] = cs_fba["objective"]
                print(f"    {cs_rxn}: {cs_fba['objective']:.4f} h⁻¹")
            except Exception as e:
                print(f"    {cs_rxn}: failed ({e})")
                cs_results[cs_rxn] = None

    # ── 2. FVA ─────────────────────────────────────────────────────────
    fva_df = __import__('pandas').DataFrame()
    if run_fva:
        print("\n[2/6] Flux Variability Analysis...")
        fva_df = run_fva(model, fraction_of_optimum=fva_fraction)
        fva_df.to_csv(f"{out_dir}/fva_results.csv", index=False)
        print(f"  FVA results saved: {out_dir}/fva_results.csv")

    # ── 3. Gene KO screen ───────────────────────────────────────────────
    ko_df = __import__('pandas').DataFrame()
    if run_ko:
        print("\n[3/6] Single-gene knockout screen...")
        ko_df = gene_deletion_screen(model)
        ko_df.to_csv(f"{out_dir}/gene_ko_screen.csv", index=False)
        print(f"  KO screen saved: {out_dir}/gene_ko_screen.csv")

    # ── 4. Synthetic lethality ──────────────────────────────────────────
    sl_df = __import__('pandas').DataFrame()
    if run_sl and len(ko_df) > 0:
        print("\n[4/6] Synthetic lethality screen...")
        lethal = ko_df[ko_df["classification"] == "lethal"]["gene"].tolist()
        sl_df = synthetic_lethality_screen(model, lethal_genes=lethal, max_pairs=200)
        if len(sl_df) > 0:
            sl_df.to_csv(f"{out_dir}/synthetic_lethal_pairs.csv", index=False)

    # ── 5. 13C MFA ─────────────────────────────────────────────────────
    mfa_result = None
    if run_mfa:
        print("\n[5/6] 13C Metabolic Flux Analysis...")
        example_labeling = {
            "pyr_c":   0.65,
            "accoa_c": 0.58,
            "oaa_c":   0.42,
            "akg_c":   0.55,
            "mal__L_c": 0.40,
            "6pgc_c":  0.62,
        }
        mfa_result = run_13C_MFA(model, example_labeling)
        save_dict = {k: v for k, v in mfa_result.items()
                     if k != "confidence_intervals_95"}
        with open(f"{out_dir}/mfa_results.json", "w") as f:
            json.dump(save_dict, f, indent=2, default=str)
        print(f"  MFA results saved: {out_dir}/mfa_results.json")

    # ── 6. Visualization ────────────────────────────────────────────────
    print("\n[6/6] Generating visualization...")
    visualize_metaflux(
        model=model,
        fba_result=fba_result,
        fva_df=fva_df,
        ko_df=ko_df,
        mfa_result=mfa_result,
        output_path=f"{out_dir}/metaflux.html"
    )
    print(f"  Visualization saved: {out_dir}/metaflux.html")

    # ── Summary ────────────────────────────────────────────────────────
    summary = {
        "model": {
            "metabolites": model.n_metabolites,
            "reactions": model.n_reactions,
            "genes": model.n_genes,
        },
        "fba": {
            "growth_rate": fba_result["objective"],
            "status": fba_result["status"],
        },
        "fva": {
            "essential": int(fva_df["essential"].sum()) if len(fva_df) > 0 else 0,
            "blocked": int(fva_df["blocked"].sum()) if len(fva_df) > 0 else 0,
        },
        "ko_screen": {
            "lethal_genes": (
                ko_df[ko_df["classification"] == "lethal"]["gene"].tolist()
                if len(ko_df) > 0 else []
            ),
        },
        "synthetic_lethality": {"n_sl_pairs": len(sl_df)},
        "carbon_sources": cs_results,
        "mfa": {
            "chi_squared": (
                mfa_result["chi_squared"]
                if mfa_result and mfa_result.get("status") == "optimal"
                else None
            ),
        },
    }
    with open(f"{out_dir}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  MetaFlux Complete | {out_dir}/")
    print(f"  Growth rate: {fba_result['objective']:.4f} h⁻¹")
    print(f"{'='*60}")
    return summary


# ── DEMO ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    summary = run_metaflux(
        out_dir="metaflux_output",
        carbon_sources=["EX_ac_e"],
        run_fva=True,
        run_ko=True,
        run_sl=False,
        run_mfa=True,
    )
