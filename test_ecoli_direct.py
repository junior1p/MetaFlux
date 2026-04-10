"""Test E. coli model directly with linprog."""
import numpy as np
from scipy.optimize import linprog

# Import the E. coli model
import sys
sys.path.insert(0, '/root/MetaFlux')
from metaflux.core import build_ecoli_core_model
from metaflux.fba import run_fba

model = build_ecoli_core_model()
print(f"S shape: {model.S.shape}, rank: {np.linalg.matrix_rank(model.S)}")

# Direct linprog call
c_lp = -model.c.copy()  # maximize
result = linprog(
    c_lp,
    A_eq=model.S,
    b_eq=np.zeros(model.n_metabolites),
    bounds=list(zip(model.lb, model.ub)),
    method="highs",
    options={"disp": False, "presolve": False}  # try disabling presolve
)
print(f"Direct linprog (presolve=False): status={result.status}, fun={result.fun:.6f}")
if result.status == 0:
    fluxes = {model.reactions[j]: float(result.x[j]) for j in range(model.n_reactions)}
    active = {r: v for r, v in fluxes.items() if abs(v) > 1e-6}
    print(f"Active reactions: {len(active)}")
    for r, v in sorted(active.items(), key=lambda x: abs(x[1]), reverse=True)[:10]:
        print(f"  {r}: {v:.4f}")

# Try with highs-ipm
result2 = linprog(
    c_lp,
    A_eq=model.S,
    b_eq=np.zeros(model.n_metabolites),
    bounds=list(zip(model.lb, model.ub)),
    method="highs-ipm"
)
print(f"\nhighs-ipm: status={result2.status}, fun={result2.fun:.6f}")
if result2.status == 0:
    fluxes2 = {model.reactions[j]: float(result2.x[j]) for j in range(model.n_reactions)}
    active2 = {r: v for r, v in fluxes2.items() if abs(v) > 1e-6}
    print(f"Active reactions: {len(active2)}")
    for r, v in sorted(active2.items(), key=lambda x: abs(x[1]), reverse=True)[:10]:
        print(f"  {r}: {v:.4f}")
    bm = fluxes2.get("BIOMASS_Ecoli_core_w_GAM", 0)
    print(f"BIOMASS: {bm:.6f}")

# Try with a simple constraint: biomass must be >= 1
print("\n--- With biomass >= 1 constraint ---")
from scipy.optimize import linprog, LinearConstraint

# Add biomass lower bound constraint
bm_idx = model.reactions.index("BIOMASS_Ecoli_core_w_GAM")
constraints = LinearConstraint(model.S, lb=np.zeros(model.n_metabolites), ub=np.zeros(model.n_metabolites))
# Add biomass >= 1 constraint
biomass_constraint = np.zeros(model.n_reactions)
biomass_constraint[bm_idx] = 1.0

# Stack with existing equality constraints
A_biomass = np.vstack([model.S, biomass_constraint.reshape(1, -1)])
b_biomass = np.append(np.zeros(model.n_metabolites), 1.0)

result3 = linprog(
    c_lp,
    A_eq=A_biomass,
    b_eq=b_biomass,
    bounds=list(zip(model.lb, model.ub)),
    method="highs"
)
print(f"With biomass>=1: status={result3.status}, fun={result3.fun:.6f}")
if result3.status == 0:
    fluxes3 = {model.reactions[j]: float(result3.x[j]) for j in range(model.n_reactions)}
    bm3 = fluxes3.get("BIOMASS_Ecoli_core_w_GAM", 0)
    print(f"BIOMASS: {bm3:.6f}")
    active3 = {r: v for r, v in fluxes3.items() if abs(v) > 1e-6}
    print(f"Active reactions: {len(active3)}")
    for r, v in sorted(active3.items(), key=lambda x: abs(x[1]), reverse=True)[:15]:
        print(f"  {r}: {v:.4f}")
