# Copyright 2024 MetaFlux Authors
# Apache 2.0

"""
Synthetic lethality screen module.
"""

import pandas as pd
from metaflux.fba import run_fba


def synthetic_lethality_screen(
    model,
    lethal_genes: list,
    candidate_genes: list = None,
    growth_threshold: float = 0.01,
    max_pairs: int = 500
) -> pd.DataFrame:
    """
    Pairwise synthetic lethality screen.

    For each non-lethal gene pair (A, B) where single KOs are both viable:
      - Double KO = knockout both A and B
      - If growth drops to lethal threshold → synthetic lethal pair

    Complexity: O(n²) LP solves. Capped at max_pairs.

    Args:
        model:            MetabolicModel instance
        lethal_genes:     already-known single-KO lethal genes (skip)
        candidate_genes:  genes to test (default: all non-lethal genes)
        growth_threshold: fraction of WT growth for lethality
        max_pairs:        maximum number of pairs to test

    Returns:
        DataFrame: gene_A, gene_B, dko_growth, growth_ratio, synthetic_lethal
    """
    if candidate_genes is None:
        candidate_genes = [g for g in model.genes if g not in lethal_genes]

    wt = run_fba(model)
    wt_growth = wt["objective"]

    pairs = []
    for i in range(len(candidate_genes)):
        for j in range(i + 1, len(candidate_genes)):
            pairs.append((candidate_genes[i], candidate_genes[j]))
            if len(pairs) >= max_pairs:
                break
        if len(pairs) >= max_pairs:
            break

    print(f"Synthetic lethality screen: {len(pairs)} gene pairs...")
    results = []

    for k, (gene_a, gene_b) in enumerate(pairs):
        dko_model = model.knockout_gene(gene_a).knockout_gene(gene_b)
        dko_fba = run_fba(dko_model)
        dko_growth = dko_fba["objective"] if dko_fba["status"] == "optimal" else 0.0
        ratio = dko_growth / wt_growth if wt_growth > 1e-10 else 0.0

        if ratio < growth_threshold:
            results.append({
                "gene_A": gene_a,
                "gene_B": gene_b,
                "dko_growth": round(dko_growth, 6),
                "growth_ratio": round(ratio, 4),
                "synthetic_lethal": True,
            })

        if (k + 1) % 100 == 0:
            print(f"  {k+1}/{len(pairs)} pairs tested, {len(results)} SL pairs found")

    df = pd.DataFrame(results)
    print(f"\nSynthetic lethality: {len(df)} SL pairs found")
    if len(df) > 0:
        print(df[["gene_A", "gene_B", "growth_ratio"]].head(10).to_string(index=False))
    return df
