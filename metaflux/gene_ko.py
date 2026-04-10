# Copyright 2024 MetaFlux Authors
# Apache 2.0

"""
Gene knockout analysis module.
"""

import pandas as pd
from metaflux.fba import run_fba


def gene_deletion_screen(model, genes=None, growth_threshold: float = 0.01) -> pd.DataFrame:
    """
    Single-gene deletion analysis (in silico KO screen).

    For each gene:
      1. Apply GPR rules to block affected reactions
      2. Run FBA on modified model
      3. Record growth rate and growth/WT ratio

    Classifies deletions as:
      - Lethal:    growth < growth_threshold × WT_growth
      - Reduced:   growth_threshold ≤ growth < 0.9 × WT_growth
      - Neutral:   growth ≥ 0.9 × WT_growth

    Args:
        model:            MetabolicModel instance
        genes:            list of genes to test (default: all model.genes)
        growth_threshold: fraction of WT growth below which KO is lethal

    Returns:
        DataFrame: gene, ko_growth, growth_ratio, classification
    """
    if genes is None:
        genes = model.genes

    wt = run_fba(model)
    wt_growth = wt["objective"]
    print(f"WT growth rate: {wt_growth:.4f} h⁻¹")
    print(f"Single-gene deletion screen: {len(genes)} genes...")

    results = []
    for i, gene in enumerate(genes):
        ko_model = model.knockout_gene(gene)
        ko_fba = run_fba(ko_model)
        ko_growth = ko_fba["objective"] if ko_fba["status"] == "optimal" else 0.0
        ratio = ko_growth / wt_growth if wt_growth > 1e-10 else 0.0

        if ratio < growth_threshold:
            classification = "lethal"
        elif ratio < 0.9:
            classification = "reduced"
        else:
            classification = "neutral"

        results.append({
            "gene": gene,
            "ko_growth": round(ko_growth, 6),
            "growth_ratio": round(ratio, 4),
            "classification": classification,
        })

        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(genes)} genes processed")

    df = pd.DataFrame(results).sort_values("growth_ratio")
    lethal = df[df["classification"] == "lethal"]
    reduced = df[df["classification"] == "reduced"]
    print(f"\nKO screen: {len(lethal)} lethal, {len(reduced)} reduced, "
          f"{len(df)-len(lethal)-len(reduced)} neutral")
    if len(lethal) > 0:
        print(f"  Lethal genes: {lethal['gene'].tolist()[:10]}")
    return df
