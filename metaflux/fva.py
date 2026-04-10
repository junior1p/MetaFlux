# Copyright 2024 MetaFlux Authors
# Apache 2.0

"""
Flux Variability Analysis (FVA) module.
"""

import numpy as np
import pandas as pd
from scipy.optimize import linprog


def run_fva(model, fraction_of_optimum: float = 1.0, reactions: list = None) -> pd.DataFrame:
    """
    Flux Variability Analysis (FVA).

    For each reaction j, computes [v_j_min, v_j_max] subject to:
        S · v = 0
        lb ≤ v ≤ ub
        c^T v ≥ fraction_of_optimum × c^T v*   (FBA optimal constraint)

    Args:
        model:               MetabolicModel instance
        fraction_of_optimum: enforce biomass ≥ this fraction of optimal (default 1.0)
        reactions:           list of reaction IDs to analyze (default: all)

    Returns:
        DataFrame with columns: reaction, min_flux, max_flux, range, essential, blocked
    """
    # First run FBA
    from metaflux.fba import run_fba
    fba = run_fba(model)
    if fba["status"] != "optimal":
        print(f"FVA skipped: FBA status = {fba['status']}")
        return pd.DataFrame()

    obj_optimal = fba["objective"]

    # Build constrained model
    model_c = model.copy()
    biomass_rxn = [r for r in model.reactions if "BIOMASS" in r.upper()][0]
    bm_idx = model.reactions.index(biomass_rxn)
    model_c.lb[bm_idx] = max(model_c.lb[bm_idx], fraction_of_optimum * obj_optimal - 1e-6)

    if reactions is None:
        reactions = model.reactions

    print(f"FVA on {len(reactions)} reactions (fraction_opt={fraction_of_optimum})...")

    results = []
    for rxn_id in reactions:
        j = model.reactions.index(rxn_id)

        # Minimize
        res_min = linprog(
            np.eye(model_c.n_reactions)[j],
            A_eq=model_c.S, b_eq=np.zeros(model_c.n_metabolites),
            bounds=list(zip(model_c.lb, model_c.ub)),
            method="highs", options={"disp": False}
        )
        v_min = float(res_min.fun) if res_min.status == 0 else np.nan

        # Maximize
        res_max = linprog(
            -np.eye(model_c.n_reactions)[j],
            A_eq=model_c.S, b_eq=np.zeros(model_c.n_metabolites),
            bounds=list(zip(model_c.lb, model_c.ub)),
            method="highs", options={"disp": False}
        )
        v_max = -float(res_max.fun) if res_max.status == 0 else np.nan

        results.append({
            "reaction": rxn_id,
            "min_flux": v_min,
            "max_flux": v_max,
            "range": (v_max - v_min) if not np.isnan(v_min) else np.nan,
            "essential": (v_min > 1e-6) or (v_max < -1e-6),
            "blocked": (abs(v_min) < 1e-6 and abs(v_max) < 1e-6
                        if not np.isnan(v_min) else False),
        })

    df = pd.DataFrame(results)
    n_ess = df["essential"].sum()
    n_blk = df["blocked"].sum()
    print(f"FVA complete: {n_ess} essential, {n_blk} blocked reactions")
    return df
