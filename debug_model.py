"""Extract exact COBRApy textbook model for comparison."""
import cobra
import numpy as np

model = cobra.io.load_model('textbook')

print("=== COBRApy Textbook ===")
print(f"Metabolites: {len(model.metabolites)}")
print(f"Reactions: {len(model.reactions)}")
print(f"Genes: {len(model.genes)}")

# List all metabolites
print("\n--- Metabolites ---")
for m in sorted(model.metabolites, key=lambda x: x.id):
    print(f"  {m.id}")

# List all reactions
print("\n--- Reactions ---")
for r in sorted(model.reactions, key=lambda x: x.id):
    stoich = {m.id: c for m, c in r.metabolites.items()}
    print(f"  {r.id}: {stoich}, lb={r.lower_bound:.1f}, ub={r.upper_bound:.1f}")

# S matrix
S = cobra.util.create_stoichiometric_matrix(model, array_type='dense')
print(f"\nS shape: {S.shape}, rank: {np.linalg.matrix_rank(S)}")
print(f"Metabolite order: {[m.id for m in model.metabolites]}")
print(f"Reaction order: {[r.id for r in model.reactions]}")

# Check NADH16 and ATPS4r specifically
for rxn_id in ['NADH16', 'ATPS4r', 'Biomass_Ecoli_core_NAD83']:
    if rxn_id in [r.id for r in model.reactions]:
        print(f"\n{rxn_id}:")
        rxn = model.reactions.get_by_id(rxn_id)
        for m, c in rxn.metabolites.items():
            print(f"  {m.id}: {c}")
        print(f"  lb={rxn.lower_bound}, ub={rxn.upper_bound}")

# Check what GLCpts produces
if 'GLCpts' in [r.id for r in model.reactions]:
    rxn = model.reactions.get_by_id('GLCpts')
    print(f"\nGLCpts: {dict(rxn.metabolites)}")
