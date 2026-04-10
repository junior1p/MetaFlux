"""Debug growth rate."""
import numpy as np
import cobra

# Compare COBRApy's model with ours
import sys
sys.path.insert(0, '/root/MetaFlux')
from metaflux.ecoli_core import build_ecoli_core_model
from metaflux.fba import run_fba

cobra_model = cobra.io.load_model("textbook")
cobra_sol = cobra_model.optimize()
print(f"COBRApy growth: {cobra_sol.objective_value:.4f}")

our_model = build_ecoli_core_model()
our_fba = run_fba(our_model)
print(f"Our growth: {our_fba['objective']:.4f}")

# Compare S matrices
cobra_S = cobra.util.create_stoichiometric_matrix(cobra_model, array_type='dense')
our_S = our_model.S

print(f"\nCOBRApy S: {cobra_S.shape}, rank={np.linalg.matrix_rank(cobra_S)}")
print(f"Our S: {our_S.shape}, rank={np.linalg.matrix_rank(our_S)}")

# Compare metabolites
cobra_mets = [m.id for m in cobra_model.metabolites]
our_mets = our_model.metabolites
print(f"\nCOBRApy metabolites ({len(cobra_mets)}): {sorted(cobra_mets)[:10]}...")
print(f"Our metabolites ({len(our_mets)}): {sorted(our_mets)[:10]}...")

# Find missing metabolites
cobra_set = set(cobra_mets)
our_set = set(our_mets)
missing_in_ours = cobra_set - our_set
extra_in_ours = our_set - cobra_set
print(f"\nMissing in ours: {missing_in_ours}")
print(f"Extra in ours: {extra_in_ours}")

# Compare reactions
cobra_rxns = [r.id for r in cobra_model.reactions]
our_rxns = our_model.reactions
print(f"\nCOBRApy reactions: {len(cobra_rxns)}, Our reactions: {len(our_rxns)}")
missing_rxns = set(cobra_rxns) - set(our_rxns)
extra_rxns = set(our_rxns) - set(cobra_rxns)
print(f"Missing reactions: {missing_rxns}")
print(f"Extra reactions: {extra_rxns}")

# Compare biomass reaction coefficients
bm_id = "Biomass_Ecoli_core"
j_cobra = cobra_rxns.index(bm_id)
j_ours = our_rxns.index(bm_id)
cobra_bm_col = cobra_S[:, j_cobra]
our_bm_col = our_S[:, j_ours]

print(f"\n--- Biomass reaction comparison ---")
for i, met_id in enumerate(cobra_mets):
    c_cobra = cobra_bm_col[i]
    if met_id in our_mets:
        j_our = our_mets.index(met_id)
        c_ours = our_bm_col[j_our]
        if abs(c_cobra - c_ours) > 1e-9:
            print(f"  {met_id}: COBRApy={c_cobra:.4f}, ours={c_ours:.4f}  *** MISMATCH ***")
    else:
        print(f"  {met_id}: COBRApy={c_cobra:.4f}, ours=MISSING")

# Check our biomass col for metabolites not in cobra
print(f"\nOur biomass mets not in COBRApy:")
for j, met_id in enumerate(our_mets):
    if our_bm_col[j] != 0 and met_id not in cobra_set:
        print(f"  {met_id}: {our_bm_col[j]:.4f}")

# Compare key reactions
for rxn_id in ["ATPS4r", "NADH16", "PFK", "PYK", "ATPM"]:
    if rxn_id in cobra_rxns and rxn_id in our_rxns:
        j_c = cobra_rxns.index(rxn_id)
        j_o = our_rxns.index(rxn_id)
        c_c = cobra_S[:, j_c]
        c_o = our_S[:, j_o]
        diff = [cobra_mets[i] for i in range(len(cobra_mets))
                if abs(c_c[i] - (c_o[our_mets.index(cobra_mets[i])] if cobra_mets[i] in our_mets else 0)) > 1e-9]
        if diff:
            print(f"\n{rxn_id} differs at: {diff}")
            for met in diff:
                i = cobra_mets.index(met)
                j_o2 = our_mets.index(met)
                print(f"  {met}: COBRApy={c_c[i]:.4f}, ours={c_o[j_o2]:.4f}")
