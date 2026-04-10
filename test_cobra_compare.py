"""Compare COBRApy textbook model vs our model."""
import cobra
import numpy as np

cobra_model = cobra.io.load_model("textbook")
print("=== COBRApy Textbook Model ===")
print(f"Metabolites: {len(cobra_model.metabolites)}")
print(f"Reactions: {len(cobra_model.reactions)}")
print(f"Genes: {len(cobra_model.genes)}")

# Print all reactions
print("\n--- Reactions (id, name, formula, lb, ub) ---")
for rxn in cobra_model.reactions:
    formula = " + ".join([f"{c} {m.id}" for m, c in rxn.metabolites.items()])
    print(f"  {rxn.id}: {formula}, lb={rxn.lower_bound:.1f}, ub={rxn.upper_bound:.1f}")

# Check biomass reaction
print("\n--- Biomass reaction ---")
for rxn in cobra_model.reactions:
    if "biomass" in rxn.id.lower():
        print(f"  {rxn.id}: {rxn.name}")
        for m, c in rxn.metabolites.items():
            print(f"    {m.id}: {c}")

# Check NADH16
print("\n--- NADH16 reaction ---")
for rxn in cobra_model.reactions:
    if rxn.id == "NADH16":
        print(f"  {rxn.id}: {rxn.name}")
        for m, c in rxn.metabolites.items():
            print(f"    {m.id}: {c}")
        print(f"  lb={rxn.lower_bound}, ub={rxn.upper_bound}")

# Check ATPS4r
print("\n--- ATPS4r reaction ---")
for rxn in cobra_model.reactions:
    if rxn.id == "ATPS4r":
        print(f"  {rxn.id}: {rxn.name}")
        for m, c in rxn.metabolites.items():
            print(f"    {m.id}: {c}")
        print(f"  lb={rxn.lower_bound}, ub={rxn.upper_bound}")

# Build S matrix from COBRApy model
print("\n--- Our S matrix vs COBRApy's S ---")
# Get our model
import sys
sys.path.insert(0, '/root/MetaFlux')
from metaflux.core import build_ecoli_core_model

our_model = build_ecoli_core_model()

# COBRApy S matrix
S_cobra = cobra.util.create_stoichiometric_matrix(cobra_model, array_type='dense')
print(f"COBRApy S shape: {S_cobra.shape}")
print(f"Our S shape: {our_model.S.shape}")

# Compare ranks
print(f"COBRApy S rank: {np.linalg.matrix_rank(S_cobra)}")
print(f"Our S rank: {np.linalg.matrix_rank(our_model.S)}")

# Compare a few reactions
print("\n--- Reaction-by-reaction comparison ---")
for rxn in cobra_model.reactions:
    if rxn.id in our_model.reactions:
        j = our_model.reactions.index(rxn.id)
        our_S_col = our_model.S[:, j]
        cobra_S_col = S_cobra[:, list(cobra_model.metabolites).index(our_model.metabolites[0])]  # need to match metabolites

# Actually, let's just print COBRApy's S column for a few key reactions
for rxn_id in ["NADH16", "ATPS4r", "BIOMASS_Ecoli_core_w_GAM", "PFK", "PYK", "ATPM"]:
    if rxn_id in [r.id for r in cobra_model.reactions]:
        rxn = cobra_model.reactions.get_by_id(rxn_id)
        j_cobra = list(cobra_model.reactions).index(rxn)
        # Print which metabolites this reaction affects
        print(f"\n{rxn_id} (col {j_cobra} in COBRApy):")
        for m, c in rxn.metabolites.items():
            if m.id in our_model.metabolites:
                j_our = our_model.metabolites.index(m.id)
                our_c = our_model.S[j_our, our_model.reactions.index(rxn_id)]
                print(f"  {m.id}: cobra={c:.4f}, our={our_c:.4f}, match={abs(c-our_c)<1e-9}")
            else:
                print(f"  {m.id}: cobra={c:.4f}, our=MISSING")
