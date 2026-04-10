# Copyright 2024 MetaFlux Authors
# Apache 2.0

"""
13C Metabolic Flux Analysis (MFA) module.
"""

import numpy as np
from scipy.optimize import minimize


def run_13C_MFA(
    model,
    labeling_data: dict,
    labeled_substrate: str = "glc__D_c",
    label_fraction: float = 1.0,
    n_bootstrap: int = 100
) -> dict:
    """
    Simplified 13C Metabolic Flux Analysis using isotopomer balancing.

    Given measured 13C labeling fractions for key metabolites
    (e.g. from GC-MS fragment ions), finds the flux distribution that
    best explains the observed labeling patterns.

    Method: Iterative label propagation through metabolic network,
    weighted by flux magnitudes. Fits flux perturbations to minimize
    residuals between measured and predicted labeling.

    Args:
        model:             MetabolicModel instance
        labeling_data:     {metabolite_id: measured_13C_fraction}
                          e.g. {"pyr_c": 0.65, "oaa_c": 0.45}
        labeled_substrate: metabolite ID for labeled substrate
        label_fraction:   fraction of substrate that is labeled (default 1.0 = 100% [U-13C])
        n_bootstrap:      bootstrap iterations for confidence intervals

    Returns:
        dict with:
            status: "optimal"
            fitted_fluxes: {reaction_id: flux_value}
            predicted_labeling: {metabolite_id: predicted_13C_fraction}
            measured_labeling: original labeling_data
            residuals: {metabolite: residual}
            chi_squared: goodness of fit
            confidence_intervals_95: {reaction: (lower, upper)}
    """
    from metaflux.fba import run_fba

    print(f"13C MFA: fitting {len(labeling_data)} labeling measurements")
    print(f"Substrate: {labeled_substrate}, label fraction: {label_fraction*100:.0f}%")

    # Get WT flux distribution
    fba_wt = run_fba(model)
    if fba_wt["status"] != "optimal":
        return {"status": "fba_failed"}

    v_wt = np.array([fba_wt["fluxes"].get(r, 0.0) for r in model.reactions])

    def simulate_labeling(v: np.ndarray) -> dict:
        """
        Compute predicted 13C fraction in each metabolite given flux vector.
        Iterative label propagation: 5 passes through all reactions.
        """
        label = {m: 0.0 for m in model.metabolites}

        if labeled_substrate in model.metabolites:
            label[labeled_substrate] = label_fraction

        for _ in range(5):
            new_label = dict(label)
            for j, rxn_id in enumerate(model.reactions):
                vj = v[j]
                if abs(vj) < 1e-8:
                    continue

                col = model.S[:, j]
                substrates = [
                    model.metabolites[i] for i in range(model.n_metabolites)
                    if col[i] < 0
                ]
                products = [
                    model.metabolites[i] for i in range(model.n_metabolites)
                    if col[i] > 0
                ]

                if not substrates or not products:
                    continue

                avg_sub_label = np.mean([label.get(s, 0.0) for s in substrates])
                flux_weight = min(abs(vj) / 10.0, 1.0)

                for p in products:
                    new_label[p] = (
                        new_label.get(p, 0.0) * (1 - flux_weight)
                        + avg_sub_label * flux_weight
                    )

            label = new_label

        return label

    def objective(v_delta: np.ndarray) -> float:
        v_trial = np.clip(v_wt + v_delta, model.lb, model.ub)
        pred = simulate_labeling(v_trial)
        residuals = sum(
            (pred.get(m, 0.0) - measured) ** 2
            for m, measured in labeling_data.items()
        )
        # Regularization: stay close to FBA-optimal flux
        residuals += 0.01 * np.sum(v_delta ** 2)
        return residuals

    # Optimize flux perturbation
    v_delta0 = np.zeros(model.n_reactions)
    result = minimize(
        objective,
        v_delta0,
        method="L-BFGS-B",
        bounds=[
            (model.lb[j] - v_wt[j], model.ub[j] - v_wt[j])
            for j in range(model.n_reactions)
        ],
        options={"maxiter": 200, "ftol": 1e-8}
    )

    v_mfa = v_wt + result.x
    pred_labeling = simulate_labeling(v_mfa)

    residuals = {}
    chi_sq = 0.0
    for met, measured in labeling_data.items():
        pred = pred_labeling.get(met, 0.0)
        res = pred - measured
        residuals[met] = res
        chi_sq += res ** 2

    print(f"\n13C MFA Results:")
    print(f"  Chi-squared: {chi_sq:.4f}")
    print(f"\n  {'Metabolite':<20} {'Measured':>10} {'Predicted':>10} {'Residual':>10}")
    print(f"  {'─' * 55}")
    for met, measured in labeling_data.items():
        pred = pred_labeling.get(met, 0.0)
        print(f"  {met:<20} {measured:>10.3f} {pred:>10.3f} {residuals.get(met, 0):>10.3f}")

    # Bootstrap confidence intervals
    ci = {}
    rng = np.random.default_rng(42)
    boot_fluxes = {r: [] for r in model.reactions}

    for b in range(n_bootstrap):
        noisy_data = {
            met: np.clip(measured + rng.normal(0, 0.02), 0, 1)
            for met, measured in labeling_data.items()
        }

        def obj_boot(vd):
            vt = np.clip(v_wt + vd, model.lb, model.ub)
            pred = simulate_labeling(vt)
            return sum(
                (pred.get(m, 0) - v) ** 2
                for m, v in noisy_data.items()
            ) + 0.01 * np.sum(vd ** 2)

        res_b = minimize(
            obj_boot, result.x, method="L-BFGS-B",
            bounds=[
                (model.lb[j] - v_wt[j], model.ub[j] - v_wt[j])
                for j in range(model.n_reactions)
            ],
            options={"maxiter": 50}
        )
        v_b = v_wt + res_b.x
        for j, rxn in enumerate(model.reactions):
            boot_fluxes[rxn].append(v_b[j])

    for rxn in model.reactions:
        vals = boot_fluxes[rxn]
        ci[rxn] = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))

    return {
        "status": "optimal",
        "fitted_fluxes": {r: float(v_mfa[j]) for j, r in enumerate(model.reactions)},
        "predicted_labeling": pred_labeling,
        "measured_labeling": labeling_data,
        "residuals": residuals,
        "chi_squared": chi_sq,
        "confidence_intervals_95": ci,
    }
