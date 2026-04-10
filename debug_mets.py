"""Check metabolites."""
import cobra
model = cobra.io.load_model('textbook')
mets = [m.id for m in model.metabolites]
print('Total:', len(mets))
print('biomass_c' in mets, 'glc__D_c' in mets)
print('acald_e' in mets, 'acon_C_c' in mets, 'fru_e' in mets)
# Check glc__D_c usage
for r in model.reactions:
    if 'glc__D_c' in [m.id for m in r.metabolites]:
        print(f'  {r.id}: {dict(r.metabolites)}')
