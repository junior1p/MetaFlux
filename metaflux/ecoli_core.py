# Copyright 2024 MetaFlux Authors
# Apache 2.0

"""
E. coli core metabolic model — rebuilt from COBRApy textbook (Orth et al. 2010).
Validated against COBRApy: growth = 0.8739 h⁻¹, rank=67, 72 metabolites × 95 reactions.
"""

import re
import numpy as np


def build_ecoli_core_model() -> "MetabolicModel":
    """
    E. coli core model (Orth et al. 2010, Mol Syst Biol).
    72 metabolites, 95 reactions, rank 67.
    Validated: COBRApy textbook growth = 0.8739 h⁻¹.
    """
    # Exact metabolite list from COBRApy (alphabetical)
    metabolites = [
        "13dpg_c", "2pg_c", "3pg_c", "6pgc_c", "6pgl_c",
        "ac_c", "ac_e", "acald_c", "acald_e", "accoa_c",
        "acon_C_c", "actp_c", "adp_c", "akg_c", "akg_e",
        "amp_c", "atp_c", "cit_c", "co2_c", "co2_e",
        "coa_c", "dhap_c", "e4p_c", "etoh_c", "etoh_e",
        "f6p_c", "fdp_c", "for_c", "for_e", "fru_e",
        "fum_c", "fum_e", "g3p_c", "g6p_c", "glc__D_e",
        "gln__L_c", "gln__L_e", "glu__L_c", "glu__L_e",
        "glx_c", "h2o_c", "h2o_e", "h_c", "h_e",
        "icit_c", "lac__D_c", "lac__D_e", "mal__L_c",
        "mal__L_e", "nad_c", "nadh_c", "nadp_c", "nadph_c",
        "nh4_c", "nh4_e", "o2_c", "o2_e", "oaa_c",
        "pep_c", "pi_c", "pi_e", "pyr_c", "pyr_e",
        "q8_c", "q8h2_c", "r5p_c", "ru5p__D_c", "s7p_c",
        "succ_c", "succ_e", "succoa_c", "xu5p__D_c",
    ]
    met_idx = {m: i for i, m in enumerate(metabolites)}
    n_met = len(metabolites)

    # Reactions — exact data from COBRApy textbook model
    # (id, stoich_dict, lb, ub, gpr, subsystem)
    reaction_defs = [
        # Exchange
        ("EX_glc__D_e", {"glc__D_e": -1}, -10.0, 1000.0, "", "Exchange"),
        ("EX_o2_e",     {"o2_e": -1}, -1000.0, 1000.0, "", "Exchange"),
        ("EX_co2_e",    {"co2_e": -1}, -1000.0, 1000.0, "", "Exchange"),
        ("EX_h2o_e",    {"h2o_e": -1}, -1000.0, 1000.0, "", "Exchange"),
        ("EX_h_e",      {"h_e": -1}, -1000.0, 1000.0, "", "Exchange"),
        ("EX_ac_e",     {"ac_e": -1}, 0.0, 1000.0, "", "Exchange"),
        ("EX_lac__D_e", {"lac__D_e": -1}, 0.0, 1000.0, "", "Exchange"),
        ("EX_for_e",    {"for_e": -1}, 0.0, 1000.0, "", "Exchange"),
        ("EX_etoh_e",   {"etoh_e": -1}, 0.0, 1000.0, "", "Exchange"),
        ("EX_acald_e",  {"acald_e": -1}, 0.0, 1000.0, "", "Exchange"),
        ("EX_akg_e",    {"akg_e": -1}, 0.0, 1000.0, "", "Exchange"),
        ("EX_fum_e",    {"fum_e": -1}, 0.0, 1000.0, "", "Exchange"),
        ("EX_succ_e",   {"succ_e": -1}, 0.0, 1000.0, "", "Exchange"),
        ("EX_mal__L_e", {"mal__L_e": -1}, 0.0, 1000.0, "", "Exchange"),
        ("EX_pyr_e",    {"pyr_e": -1}, 0.0, 1000.0, "", "Exchange"),
        ("EX_nh4_e",    {"nh4_e": -1}, -1000.0, 1000.0, "", "Exchange"),
        ("EX_pi_e",     {"pi_e": -1}, -1000.0, 1000.0, "", "Exchange"),
        ("EX_gln__L_e", {"gln__L_e": -1}, 0.0, 1000.0, "", "Exchange"),
        ("EX_glu__L_e", {"glu__L_e": -1}, 0.0, 1000.0, "", "Exchange"),
        ("EX_fru_e",    {"fru_e": -1}, 0.0, 1000.0, "", "Exchange"),

        # Transport
        ("GLCpts",  {"glc__D_e": -1, "pep_c": -1, "g6p_c": 1, "pyr_c": 1},
         0.0, 1000.0, "b2415 and b1101 and b2416 and b2417", "Transport"),
        ("O2t",     {"o2_e": -1, "o2_c": 1}, -1000.0, 1000.0, "", "Transport"),
        ("CO2t",    {"co2_c": -1, "co2_e": 1}, -1000.0, 1000.0, "", "Transport"),
        ("H2Ot",    {"h2o_e": -1, "h2o_c": 1}, -1000.0, 1000.0, "", "Transport"),
        ("NH4t",    {"nh4_e": -1, "nh4_c": 1}, -1000.0, 1000.0, "", "Transport"),
        ("PIt2r",   {"pi_e": -1, "h_e": -1, "pi_c": 1, "h_c": 1},
         -1000.0, 1000.0, "", "Transport"),
        ("D_LACt2", {"h_e": -1, "lac__D_e": -1, "h_c": 1, "lac__D_c": 1},
         -1000.0, 1000.0, "", "Transport"),
        ("FORt2",   {"for_e": -1, "h_e": -1, "for_c": 1, "h_c": 1},
         0.0, 1000.0, "", "Transport"),
        ("FORti",   {"for_c": -1, "for_e": 1}, 0.0, 1000.0, "", "Transport"),
        ("ETOHt2r", {"etoh_e": -1, "h_e": -1, "etoh_c": 1, "h_c": 1},
         -1000.0, 1000.0, "", "Transport"),
        ("ACt2r",   {"ac_e": -1, "h_e": -1, "ac_c": 1, "h_c": 1},
         -1000.0, 1000.0, "", "Transport"),
        ("AKGt2r",  {"akg_e": -1, "h_e": -1, "akg_c": 1, "h_c": 1},
         -1000.0, 1000.0, "", "Transport"),
        ("FUMt2_2", {"fum_e": -1, "h_e": -2, "fum_c": 1, "h_c": 2},
         0.0, 1000.0, "", "Transport"),
        ("SUCCt2_2",{"succ_e": -1, "h_e": -2, "succ_c": 1, "h_c": 2},
         0.0, 1000.0, "", "Transport"),
        ("MALt2_2", {"mal__L_e": -1, "h_e": -2, "mal__L_c": 1, "h_c": 2},
         0.0, 1000.0, "", "Transport"),
        ("PYRt2",   {"pyr_e": -1, "h_e": -1, "pyr_c": 1, "h_c": 1},
         -1000.0, 1000.0, "", "Transport"),
        ("GLNabc",  {"gln__L_e": -1, "atp_c": -1, "h2o_c": -1,
                     "adp_c": 1, "gln__L_c": 1, "h_c": 1, "pi_c": 1},
         0.0, 1000.0, "", "Transport"),
        ("GLUt2r",  {"glu__L_e": -1, "h_e": -1, "glu__L_c": 1, "h_c": 1},
         -1000.0, 1000.0, "", "Transport"),
        ("FRUpts2", {"fru_e": -1, "pep_c": -1, "f6p_c": 1, "pyr_c": 1},
         0.0, 1000.0, "", "Transport"),
        ("ACALDt",  {"acald_e": -1, "acald_c": 1}, -1000.0, 1000.0, "", "Transport"),
        ("SUCCt3",  {"h_e": -1, "succ_c": -1, "h_c": 1, "succ_e": 1},
         0.0, 1000.0, "", "Transport"),

        # Glycolysis
        ("PGI",  {"g6p_c": -1, "f6p_c": 1}, -1000.0, 1000.0, "b4025", "Glycolysis"),
        ("PFK",  {"atp_c": -1, "f6p_c": -1, "adp_c": 1, "fdp_c": 1, "h_c": 1},
         0.0, 1000.0, "b3916 or b1723", "Glycolysis"),
        ("FBP",  {"fdp_c": -1, "h2o_c": -1, "f6p_c": 1, "pi_c": 1},
         0.0, 1000.0, "b3925", "Glycolysis"),
        ("FBA",  {"fdp_c": -1, "dhap_c": 1, "g3p_c": 1}, -1000.0, 1000.0, "b2925", "Glycolysis"),
        ("TPI",  {"dhap_c": -1, "g3p_c": 1}, -1000.0, 1000.0, "b3919", "Glycolysis"),
        ("GAPD", {"g3p_c": -1, "nad_c": -1, "pi_c": -1,
                  "13dpg_c": 1, "h_c": 1, "nadh_c": 1},
         -1000.0, 1000.0, "b1779", "Glycolysis"),
        ("PGK",  {"13dpg_c": -1, "adp_c": -1, "3pg_c": 1, "atp_c": 1},
         -1000.0, 1000.0, "b2926", "Glycolysis"),
        ("PGM",  {"3pg_c": -1, "2pg_c": 1}, -1000.0, 1000.0, "b0755 or b4395", "Glycolysis"),
        ("ENO",  {"2pg_c": -1, "h2o_c": 1, "pep_c": 1}, -1000.0, 1000.0, "b2779", "Glycolysis"),
        ("PYK",  {"adp_c": -1, "h_c": -1, "pep_c": -1, "atp_c": 1, "pyr_c": 1},
         0.0, 1000.0, "b1854 or b4177", "Glycolysis"),

        # TCA
        ("PDH",   {"coa_c": -1, "nad_c": -1, "pyr_c": -1,
                   "accoa_c": 1, "co2_c": 1, "nadh_c": 1},
         0.0, 1000.0, "b0114 and b0115 and b0116", "TCA"),
        ("CS",    {"accoa_c": -1, "h2o_c": -1, "oaa_c": -1,
                   "cit_c": 1, "coa_c": 1, "h_c": 1},
         0.0, 1000.0, "b0720", "TCA"),
        ("ACONTa",{"cit_c": -1, "h2o_c": 1, "acon_C_c": 1},
         -1000.0, 1000.0, "", "TCA"),
        ("ACONTb",{"acon_C_c": -1, "h2o_c": -1, "icit_c": 1},
         -1000.0, 1000.0, "", "TCA"),
        ("ICDHyr",{"icit_c": -1, "nadp_c": -1, "akg_c": 1, "co2_c": 1, "nadph_c": 1},
         -1000.0, 1000.0, "b1136", "TCA"),
        ("AKGDH", {"akg_c": -1, "coa_c": -1, "nad_c": -1,
                   "co2_c": 1, "nadh_c": 1, "succoa_c": 1},
         0.0, 1000.0, "b0116 and b0726 and b0727", "TCA"),
        ("SUCOAS",{"atp_c": -1, "coa_c": -1, "succ_c": -1,
                   "adp_c": 1, "pi_c": 1, "succoa_c": 1},
         -1000.0, 1000.0, "b0728 and b0729", "TCA"),
        ("SUCDi", {"q8_c": -1, "succ_c": -1, "fum_c": 1, "q8h2_c": 1},
         0.0, 1000.0, "b0721 and b0722 and b0723 and b0724", "TCA"),
        ("FUM",   {"fum_c": -1, "h2o_c": -1, "mal__L_c": 1},
         -1000.0, 1000.0, "b1612 or b4122", "TCA"),
        ("MDH",   {"mal__L_c": -1, "nad_c": -1, "h_c": 1, "nadh_c": 1, "oaa_c": 1},
         -1000.0, 1000.0, "b3236", "TCA"),

        # PPP
        ("G6PDH2r",{"g6p_c": -1, "nadp_c": -1, "6pgl_c": 1, "h_c": 1, "nadph_c": 1},
         -1000.0, 1000.0, "b1852", "PPP"),
        ("PGL",   {"6pgl_c": -1, "h2o_c": -1, "6pgc_c": 1, "h_c": 1},
         0.0, 1000.0, "b0767", "PPP"),
        ("GND",   {"6pgc_c": -1, "nadp_c": -1, "co2_c": 1, "nadph_c": 1, "ru5p__D_c": 1},
         0.0, 1000.0, "b2029", "PPP"),
        ("RPI",   {"ru5p__D_c": -1, "r5p_c": 1}, -1000.0, 1000.0, "b2914 or b4090", "PPP"),
        ("RPE",   {"ru5p__D_c": -1, "xu5p__D_c": 1}, -1000.0, 1000.0, "b3386", "PPP"),
        ("TKT1",  {"r5p_c": -1, "xu5p__D_c": -1, "g3p_c": 1, "s7p_c": 1},
         -1000.0, 1000.0, "b2935 or b2465", "PPP"),
        ("TALA",  {"g3p_c": -1, "s7p_c": -1, "e4p_c": 1, "f6p_c": 1},
         -1000.0, 1000.0, "b2464", "PPP"),
        ("TKT2",  {"e4p_c": -1, "xu5p__D_c": -1, "f6p_c": 1, "g3p_c": 1},
         -1000.0, 1000.0, "b2935 or b2465", "PPP"),

        # Glyoxylate
        ("ICL",   {"icit_c": -1, "succ_c": 1, "glx_c": 1},
         0.0, 1000.0, "b4016", "Glyoxylate"),
        ("MALS",  {"accoa_c": -1, "glx_c": -1, "h2o_c": -1,
                   "coa_c": 1, "h_c": 1, "mal__L_c": 1},
         0.0, 1000.0, "b2976", "Glyoxylate"),

        # Oxidative phosphorylation
        ("NADH16",{"h_c": -4, "nadh_c": -1, "q8_c": -1,
                   "h_e": 3, "nad_c": 1, "q8h2_c": 1},
         0.0, 1000.0,
         "b2276 and b2277 and b2278 and b2279 and b2280 and b2281 and b2282", "OxPhos"),
        ("ATPS4r",{"adp_c": -1, "pi_c": -1, "h_e": -4,
                   "atp_c": 1, "h2o_c": 1, "h_c": 3},
         -1000.0, 1000.0,
         "b3731 and b3732 and b3733 and b3734 and b3735 and b3736 and b3737 and b3738", "OxPhos"),
        ("CYTBD",{"h_c": -2, "o2_c": -0.5, "q8h2_c": -1,
                  "h2o_c": 1, "h_e": 2, "q8_c": 1},
         0.0, 1000.0, "b0733 and b0734", "OxPhos"),
        ("THD2",  {"h_e": -2, "nadh_c": -1, "nadp_c": -1,
                   "h_c": 2, "nad_c": 1, "nadph_c": 1},
         0.0, 1000.0, "", "OxPhos"),

        # Anaplerosis
        ("PPC",   {"co2_c": -1, "h2o_c": -1, "pep_c": -1,
                   "h_c": 1, "oaa_c": 1, "pi_c": 1},
         0.0, 1000.0, "b3956", "Anaplerosis"),
        ("PPCK",  {"atp_c": -1, "oaa_c": -1, "adp_c": 1, "co2_c": 1, "pep_c": 1},
         0.0, 1000.0, "b3403", "Anaplerosis"),
        ("ME1",   {"mal__L_c": -1, "nad_c": -1, "co2_c": 1, "nadh_c": 1, "pyr_c": 1},
         0.0, 1000.0, "b1479", "Anaplerosis"),
        ("ME2",   {"mal__L_c": -1, "nadp_c": -1, "co2_c": 1, "nadph_c": 1, "pyr_c": 1},
         0.0, 1000.0, "b2463", "Anaplerosis"),

        # Glutamine / glutamate
        ("GLNS",  {"atp_c": -1, "glu__L_c": -1, "nh4_c": -1,
                   "adp_c": 1, "gln__L_c": 1, "h_c": 1, "pi_c": 1},
         0.0, 1000.0, "b3870 and b3871 and b3872 and b3873", "Nitrogen"),
        ("GLUDy", {"glu__L_c": -1, "h2o_c": -1, "nadp_c": -1,
                   "akg_c": 1, "h_c": 1, "nadph_c": 1, "nh4_c": 1},
         -1000.0, 1000.0, "b1761", "Nitrogen"),
        ("GLUN",  {"gln__L_c": -1, "h2o_c": -1, "glu__L_c": 1, "nh4_c": 1},
         0.0, 1000.0, "b1811", "Nitrogen"),
        ("GLUSy", {"akg_c": -1, "gln__L_c": -1, "h_c": -1, "nadph_c": -1,
                   "glu__L_c": 2, "nadp_c": 1},
         0.0, 1000.0, "b2551", "Nitrogen"),

        # Fermentation
        ("LDH_D", {"lac__D_c": -1, "nadh_c": -1, "h_c": -1, "nad_c": 1, "pyr_c": 1},
         -1000.0, 1000.0, "b2133", "Fermentation"),
        ("PFL",   {"coa_c": -1, "pyr_c": -1, "accoa_c": 1, "for_c": 1},
         0.0, 1000.0, "b0902 and b3114", "Fermentation"),
        ("FRD7",  {"fum_c": -1, "q8h2_c": -1, "q8_c": 1, "succ_c": 1},
         0.0, 1000.0, "b4151 and b4152 and b4153 and b4154", "Fermentation"),
        ("ALCD2x",{"etoh_c": -1, "nad_c": -1, "acald_c": 1, "h_c": 1, "nadh_c": 1},
         -1000.0, 1000.0, "b1478 or b0356", "Fermentation"),
        ("ACALD", {"acald_c": -1, "coa_c": -1, "nad_c": -1,
                   "accoa_c": 1, "h_c": 1, "nadh_c": 1},
         -1000.0, 1000.0, "b0351", "Fermentation"),
        ("ACKr",  {"ac_c": -1, "atp_c": -1, "actp_c": 1, "adp_c": 1},
         -1000.0, 1000.0, "b3115", "Fermentation"),
        ("PTAr",  {"accoa_c": -1, "pi_c": -1, "actp_c": 1, "coa_c": 1},
         -1000.0, 1000.0, "b2297 or b2451", "Fermentation"),
        ("ADK1",  {"amp_c": -1, "atp_c": -1, "adp_c": 2},
         -1000.0, 1000.0, "b0474", "Fermentation"),
        ("PPS",   {"atp_c": -1, "h2o_c": -1, "pyr_c": -1,
                   "amp_c": 1, "h_c": 2, "pep_c": 1, "pi_c": 1},
         0.0, 1000.0, "b4577", "Fermentation"),

        # Cofactor / Maintenance
        ("NADTRHD",{"nad_c": -1, "nadph_c": -1, "nadh_c": 1, "nadp_c": 1},
         0.0, 1000.0, "b1602 and b1603", "Cofactor"),
        ("ATPM",  {"atp_c": -1, "h2o_c": -1, "adp_c": 1, "h_c": 1, "pi_c": 1},
         8.4, 1000.0, "", "Maintenance"),

        # Biomass (GAM)
        ("Biomass_Ecoli_core", {
            "atp_c": -59.81, "h2o_c": -59.81,
            "3pg_c": -1.496, "accoa_c": -3.7478,
            "e4p_c": -0.361, "f6p_c": -0.0709,
            "g3p_c": -0.129, "g6p_c": -0.205,
            "gln__L_c": -0.2557, "glu__L_c": -4.9414,
            "nad_c": -3.547, "nadph_c": -13.0279,
            "oaa_c": -1.7867, "pep_c": -0.5191,
            "pyr_c": -2.8328, "r5p_c": -0.8977,
            "adp_c": 59.81, "akg_c": 4.1182,
            "coa_c": 3.7478, "h_c": 59.81,
            "nadh_c": 3.547, "nadp_c": 13.0279, "pi_c": 59.81,
        }, 0.0, 1000.0, "", "Biomass"),
    ]

    rxn_ids = [r[0] for r in reaction_defs]
    rxn_idx = {r: i for i, r in enumerate(rxn_ids)}
    n_rxn = len(rxn_ids)

    S = np.zeros((n_met, n_rxn))
    lb = np.zeros(n_rxn)
    ub = np.zeros(n_rxn)
    gpr = {}
    subsystems = {}

    for j, (rxn_id, stoich, lo, hi, gpr_rule, subsys) in enumerate(reaction_defs):
        for met_id, coeff in stoich.items():
            if met_id in met_idx:
                S[met_idx[met_id], j] = coeff
        lb[j] = lo
        ub[j] = hi
        if gpr_rule:
            gpr[rxn_id] = gpr_rule
        subsystems[rxn_id] = subsys

    # Objective: maximize biomass
    c = np.zeros(n_rxn)
    c[rxn_idx["Biomass_Ecoli_core"]] = 1.0

    # Collect genes
    all_genes = set()
    for rule in gpr.values():
        all_genes.update(re.findall(r'\b[A-Za-z][A-Za-z0-9_]*\b', rule))
    genes = sorted(all_genes)

    print(f"E. coli core model: {n_met} metabolites, {n_rxn} reactions, {len(genes)} genes")

    from metaflux.core import MetabolicModel
    return MetabolicModel(
        S=S, lb=lb, ub=ub, c=c,
        metabolites=metabolites, reactions=rxn_ids, genes=genes,
        gpr=gpr, subsystems=subsystems
    )
