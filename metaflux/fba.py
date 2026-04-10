# Copyright 2024 MetaFlux Authors
# Apache 2.0

"""
Flux Balance Analysis (FBA) module.
"""

import numpy as np
from scipy.optimize import linprog


def run_fba(model, objective_sense: str = "maximize") -> dict:
    """
    Flux Balance Analysis via Linear Programming.

    Solves:
        maximize  c^T v  (or minimize if objective_sense="minimize")
        s.t.      S · v = 0       (mass balance)
                  lb ≤ v ≤ ub     (flux bounds)

    Uses scipy.optimize.linprog with HiGHS solver.

    Args:
        model:           MetabolicModel instance
        objective_sense: "maximize" or "minimize"

    Returns:
        dict with keys:
            status:         "optimal", "infeasible", "unbounded"
            objective:      optimal objective value
            fluxes:         {reaction_id: flux_value}
            shadow_prices:  {metabolite_id: dual variable}
            reduced_costs:  {reaction_id: reduced cost}
    """
    n_rxn = model.n_reactions
    n_met = model.n_metabolites

    # linprog minimizes → negate for maximization
    c_lp = -model.c if objective_sense == "maximize" else model.c.copy()

    result = linprog(
        c=c_lp,
        A_eq=model.S,
        b_eq=np.zeros(n_met),
        bounds=list(zip(model.lb, model.ub)),
        method="highs",
        options={"disp": False, "time_limit": 60.0}
    )

    if result.status == 0:
        status = "optimal"
        obj = -result.fun if objective_sense == "maximize" else result.fun
        fluxes = {model.reactions[j]: float(result.x[j]) for j in range(n_rxn)}
        shadow = {}
        redcost = {}
        if hasattr(result, 'eqlin') and result.eqlin is not None:
            shadow = {model.metabolites[i]: float(result.eqlin.marginals[i])
                      for i in range(n_met)}
        if hasattr(result, 'lower') and result.lower is not None:
            redcost = {model.reactions[j]: float(result.lower.marginals[j])
                       for j in range(n_rxn)}
    elif result.status == 2:
        status = "infeasible"
        obj = 0.0
        fluxes = {r: 0.0 for r in model.reactions}
        shadow, redcost = {}, {}
    else:
        status = "unbounded" if result.status == 3 else f"failed (status={result.status})"
        obj = 0.0
        fluxes = {r: 0.0 for r in model.reactions}
        shadow, redcost = {}, {}

    return {
        "status": status,
        "objective": obj,
        "fluxes": fluxes,
        "shadow_prices": shadow,
        "reduced_costs": redcost,
    }


def print_fba_summary(fba_result: dict, model, top_n: int = 15):
    """Print a human-readable FBA summary."""
    print(f"\n{'─' * 55}")
    print(f"  FBA Result: {fba_result['status'].upper()}")
    print(f"  Objective (biomass): {fba_result['objective']:.4f} h⁻¹")
    print(f"{'─' * 55}")

    fluxes = fba_result["fluxes"]
    active = {r: v for r, v in fluxes.items() if abs(v) > 1e-6}
    sorted_rxns = sorted(active.items(), key=lambda x: abs(x[1]), reverse=True)

    print(f"\n  Top {top_n} active reactions:")
    print(f"  {'Reaction':<28} {'Flux':>10}  {'Pathway'}")
    print(f"  {'─' * 55}")
    for rxn, flux in sorted_rxns[:top_n]:
        subsys = model.subsystems.get(rxn, "")
        print(f"  {rxn:<28} {flux:>10.4f}  {subsys}")
