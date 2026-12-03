"""
src/literature.py
Single source of truth for every literature-derived number used in AmorphSkin-Q.

Each parameter carries:
  value, unit, source key, kind, and a note on where it appears in the source.
  kind = "reported"        -> number stated in the cited source
         "derived"         -> computed from reported numbers (formula given in note)
         "standard"        -> regulatory / standards value
         "model_estimate"  -> our own choice; the source only supports the trend/sign

Run `python -m src.literature` to write data/parameter_provenance.csv and print a table.
"""
from __future__ import annotations
from dataclasses import dataclass
import csv
import os

KJMOL_PER_EV = 96.485  # 1 eV per particle = 96.485 kJ/mol
K_B_EV = 8.617333e-5    # Boltzmann constant, eV/K
R_GAS = 8.314462        # J/(mol K)

# --------------------------------------------------------------------------------------
# References (key -> citation, URL). Keep these keys in sync with README "References".
# --------------------------------------------------------------------------------------
REFERENCES: dict[str, dict[str, str]] = {
    "zeng2026": {
        "cite": "Zeng, B.; Yang, S.; Wang, Y.; Dong, B.; Ma, F. Selenium-Induced Directional Growth of "
                "Ultrathin Nanowires with Subnano Amorphous Shells for High-Performance Multifunctional "
                "Electrocatalysis. ACS Nano 2026, 20, 20263-20276.",
        "url": "https://doi.org/10.1021/acsnano.6c05450",
    },
    "callister_mse10": {
        "cite": "Callister, W. D.; Rethwisch, D. G. Materials Science and Engineering: An Introduction, "
                "10th ed.; Wiley, 2018. Ch. 5 (Diffusion, Design Problem 5.D1) and Ch. 17 (Hydrogen "
                "embrittlement; cathodic protection).",
        "url": "https://cashmere.io/v/ztNKdrQcy",
    },
    "callister_sieverts": {
        "cite": "Callister & Rethwisch, Materials Science and Engineering, 10th ed., Wiley. Eq. 5.16a: "
                "C_H = 2.5e3 * sqrt(p_H2) * exp(-27,800 J/mol / RT).",
        "url": "https://cashmere.io/v/Lg8goAWXg",
    },
    "lippold2014": {
        "cite": "Lippold, J. C. Welding Metallurgy and Weldability; Wiley, 2014. Sec. 5.2 Hydrogen "
                "Embrittlement Theories (Troiano/Oriani decohesion; HELP).",
        "url": "https://cashmere.io/v/FVA66YmKK",
    },
    "gmehling_eps": {
        "cite": "Gmehling, J. et al. Chemical Thermodynamics for Process Simulation, 2nd ed.; Wiley. "
                "Ch. 7, Table 7.2: relative dielectric constant of water 78.54 at 298.15 K.",
        "url": "https://cashmere.io/v/MrQkn6Xf4",
    },
    "laureys2020": {
        "cite": "Laureys, A.; Claeys, L.; Pinson, M.; Depover, T.; Verbeken, K. Thermal desorption "
                "spectroscopy evaluation of hydrogen-induced damage and deformation-induced defects. "
                "Mater. Sci. Technol. 2020, 36, 1389-1397. doi:10.1080/02670836.2020.1783618",
        "url": "https://doi.org/10.1080/02670836.2020.1783618",
    },
    "findley2015": {
        "cite": "Findley, K. O.; O'Brien, M. K.; Nako, H. Critical Assessment 17: Mechanisms of hydrogen "
                "induced cracking in pipeline steels. Mater. Sci. Technol. 2015, 31, 1673-1680. "
                "doi:10.1080/02670836.2015.1121017",
        "url": "https://doi.org/10.1080/02670836.2015.1121017",
    },
    "harris2025": {
        "cite": "Harris, Z. D.; Somerday, B. P. Hydrogen embrittlement of steels: Mechanical properties "
                "in gaseous hydrogen. Int. Mater. Rev. 2025, 70, 394-421. doi:10.1177/09506608251338698",
        "url": "https://doi.org/10.1177/09506608251338698",
    },
    "sanmarchi_fugacity": {
        "cite": "San Marchi, C.; Somerday, B. P. Thermodynamics of Gaseous Hydrogen and Hydrogen "
                "Transport in Metals (Sandia). Abel-Noble EOS, f = P exp(bP/RT), b = 15.84 cm^3/mol; "
                "orig. San Marchi, Somerday, Robinson, Int. J. Hydrogen Energy 2007, 32, 100.",
        "url": "https://www.osti.gov/servlets/purl/1145508",
    },
    "liu2023_x80": {
        "cite": "Liu, W. et al. Hydrogen damage behaviour of X80 steel under high voltage direct current "
                "interference. Mater. Sci. Technol. 2023 (hydrogen trapping at dislocations).",
        "url": "https://openurl.ebsco.com/contentitem/lgd:174188013?sid=ebsco:plink:pplx",
    },
    "cheng2023_x80": {
        "cite": "Cheng, W.; Song, B.; Mao, J.; Li, L. Role of vanadium content in hydrogen diffusion "
                "behavior in X80 pipeline steel. Ironmaking & Steelmaking 2023.",
        "url": "https://openurl.ebsco.com/contentitem/lgd:163741553?sid=ebsco:plink:pplx",
    },
    "thomas2020": {
        "cite": "Thomas, A.; Szpunar, J. A. Visualisation of diffusion sites and measurement of hydrogen "
                "traps in hot-rolled pipes. Mater. Sci. Technol. 2020.",
        "url": "https://openurl.ebsco.com/contentitem/lgd:147162763?sid=ebsco:plink:pplx",
    },
    "zhou2020_x80": {
        "cite": "Zhou, C. et al. Effect of interaction between corrosion film and H2S/CO2 partial pressure "
                "ratio on the hydrogen permeation in X80 pipeline steel. Corros. Eng. Sci. Technol. 2020.",
        "url": "https://openurl.ebsco.com/contentitem/lgd:144476402?sid=ebsco:plink:pplx",
    },
    "wan2025_fes": {
        "cite": "Wan, H. et al. Electrochemical properties and hydrogen barrier properties of mixed "
                "sulphide-iron compounds. Corros. Eng. Sci. Technol. 2025.",
        "url": "https://openurl.ebsco.com/contentitem/lgd:187637837?sid=ebsco:plink:pplx",
    },
    "ma2024_inhib": {
        "cite": "Ma, C. et al. Effect of ionic liquids on the corrosion behaviour of X80 pipeline steel. "
                "Mater. Sci. Technol. 2024 (97% max inhibition at 500 mg/L, CO2 environment).",
        "url": "https://openurl.ebsco.com/contentitem/lgd:179968058?sid=ebsco:plink:pplx",
    },
    "ramlan2024_tlc": {
        "cite": "Ramlan, D. G. et al. Effect of hydrocarbon volume ratio in sweet top-of-the-line "
                "corrosion under water-hydrocarbon co-condensation. Corros. Eng. Sci. Technol. 2024.",
        "url": "https://openurl.ebsco.com/contentitem/lgd:178653670?sid=ebsco:plink:pplx",
    },
    "norskov2004_che": {
        "cite": "Norskov, J. K. et al. Origin of the Overpotential for Oxygen Reduction at a Fuel-Cell "
                "Cathode. J. Phys. Chem. B 2004, 108, 17886-17892 (computational hydrogen electrode).",
        "url": "https://doi.org/10.1021/jp047349j",
    },
    "cfr192_105": {
        "cite": "49 CFR 192.105 Design formula for steel pipe, P = (2St/D) x F x E x T.",
        "url": "https://www.ecfr.gov/current/title-49/subtitle-B/chapter-I/subchapter-D/part-192/subpart-C/section-192.105",
    },
    "api5l": {
        "cite": "API Specification 5L line pipe, SMYS by grade (X52 359, X65 448, X70 483, X80 552 MPa; "
                "US-customary conversions; X80 = PSL2 552 MPa).",
        "url": "https://www.gaslinepipe.com/api-5l-line-pipe-steel-grades-psl1-vs-psl2-specs-explained/",
    },
}


@dataclass(frozen=True)
class Param:
    value: float
    unit: str
    source: str
    kind: str
    note: str


def _kj_to_ev(kj: float) -> float:
    return kj / KJMOL_PER_EV


# --------------------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------------------
P: dict[str, Param] = {
    # ---- Nanoshell surface chemistry: Zeng et al. 2026 --------------------------------
    "DG_H_PTNI": Param(-0.35, "eV", "zeng2026", "reported", "Delta G_H* on Pt sites of PtNi (Fig. 6h)"),
    "DG_H_PTNISE": Param(-0.04, "eV", "zeng2026", "reported", "Delta G_H* on Pt sites of amorphous PtNiSe (Fig. 6h)"),
    "EA_H2O_PTNI": Param(0.50, "eV", "zeng2026", "reported", "water-dissociation barrier on PtNi (Fig. 6i)"),
    "EA_H2O_PTNISE": Param(0.26, "eV", "zeng2026", "reported", "water-dissociation barrier on PtNi-Se (Fig. 6i)"),
    "EA_H2O_PT": Param(0.62, "eV", "zeng2026", "reported", "water-dissociation barrier on Pt (Fig. 6i)"),
    "D_BAND_PTNI": Param(-2.412, "eV", "zeng2026", "reported", "d-band centre, PtNi (Fig. 6g)"),
    "D_BAND_PTNISE": Param(-2.534, "eV", "zeng2026", "reported", "d-band centre, PtNi-Se shell (Fig. 6g)"),
    "TAFEL_SLOPE_PH14": Param(30.0, "mV/dec", "zeng2026", "reported", "Tafel-step (H*+H*->H2) limited at pH 14"),
    "SHELL_NM_SE05": Param(0.4, "nm", "zeng2026", "reported", "amorphous shell thickness, PtNi-Se0.5 (Fig. 4f,g)"),
    "SHELL_NM_SE1": Param(0.7, "nm", "zeng2026", "reported", "amorphous shell thickness, PtNi-Se1 (Fig. 4k-n)"),
    "CO_WEAKER_MIN": Param(0.72, "eV", "zeng2026", "reported", "CO* adsorption weaker on PtNi-Se (lower bound, Fig. 8)"),
    "CO_WEAKER_MAX": Param(1.14, "eV", "zeng2026", "reported", "CO* adsorption weaker on PtNi-Se (upper bound, Fig. 8)"),
    "CN_PTPT": Param(8.2, "-", "zeng2026", "reported", "EXAFS Pt-Pt coordination number (Pt foil = 12)"),
    "U_NI_DFT": Param(6.4, "eV", "zeng2026", "reported", "Hubbard U for Ni in their PBE+U baseline (Methods)"),
    "DURABILITY_LOSS": Param(0.06, "fraction", "zeng2026", "reported", "activity loss after 1000 h at 400 mA/cm2, pH 14 and 0"),
    # derived from Zeng
    "DG_H_SHIFT_SE1": Param(0.31, "eV", "zeng2026", "derived", "DG_H_PTNISE - DG_H_PTNI = -0.04 - (-0.35)"),
    "D_BAND_SHIFT": Param(-0.122, "eV", "zeng2026", "derived", "D_BAND_PTNISE - D_BAND_PTNI"),
    "H2O_BARRIER_REDUCTION": Param(0.48, "fraction", "zeng2026", "derived",
                                   "(EA_PTNI - EA_PTNISE)/EA_PTNI = (0.50-0.26)/0.50"),

    # ---- Steel trap energetics (binding energies; positive kJ/mol = deeper trap) -------
    "EB_DISLOC_STRAIN": Param(_kj_to_ev(29.0), "eV", "laureys2020", "reported",
                              "29 kJ/mol, H at dislocation elastic-strain field (review, refs 30,31)"),
    "EB_VACANCY_LOW": Param(_kj_to_ev(30.0), "eV", "laureys2020", "reported", "vacancy, lower bound 30 kJ/mol"),
    "EB_VACANCY_HIGH": Param(_kj_to_ev(60.0), "eV", "laureys2020", "reported", "vacancy, upper bound 60 kJ/mol"),
    "EB_DISLOC_CORE": Param(_kj_to_ev(58.0), "eV", "laureys2020", "reported", "58 kJ/mol, dislocation core (refs 32,33)"),
    "EB_VOID": Param(_kj_to_ev(77.0), "eV", "laureys2020", "reported", "77 kJ/mol, voids and internal surfaces"),
    "EB_TIC_INCOHERENT": Param(_kj_to_ev(95.0), "eV", "findley2015", "reported", "~95 kJ/mol incoherent TiC (irreversible)"),
    "EB_IRREVERSIBLE_CUT": Param(_kj_to_ev(60.0), "eV", "findley2015", "reported",
                                 "traps above ~60 kJ/mol generally treated as irreversible"),
    "D_H_X80_LOWV": Param(1.54e-6, "cm2/s", "cheng2023_x80", "reported", "H diffusion coefficient, X80 with 0.03 wt% V"),
    "D_H_X80_HIGHV": Param(9.97e-7, "cm2/s", "cheng2023_x80", "reported", "H diffusion coefficient, X80 with 0.14 wt% V (more traps)"),

    # ---- Gas-phase thermodynamics ------------------------------------------------------
    "ABEL_NOBLE_B": Param(15.84e-6, "m3/mol", "sanmarchi_fugacity", "reported", "H2 co-volume, valid T>223 K, P<200 MPa"),
    "F_REF_MPA": Param(106.0, "MPa", "harris2025", "reported", "reference pressure for (f/f_ref)^1/2 fatigue master curve"),
    "SIEVERTS_EXPONENT": Param(0.5, "-", "callister_sieverts", "reported", "C_H proportional to p_H2^(1/2) (Eq. 5.16a)"),
    "T_SERVICE": Param(298.15, "K", "gmehling_eps", "model_estimate", "ambient pipeline temperature assumed"),
    "EPS_WATER": Param(78.4, "-", "gmehling_eps", "reported", "water relative permittivity at 25 C (78.54 in Table 7.2)"),

    # ---- Pipe mechanics / standards --------------------------------------------------
    "SMYS_X52": Param(359.0, "MPa", "api5l", "standard", "API 5L X52"),
    "SMYS_X65": Param(448.0, "MPa", "api5l", "standard", "API 5L X65"),
    "SMYS_X70": Param(483.0, "MPa", "api5l", "standard", "API 5L X70"),
    "SMYS_X80": Param(552.0, "MPa", "api5l", "standard", "API 5L X80"),
    "PIPE_OD_MM": Param(457.0, "mm", "cfr192_105", "model_estimate", "NPS 18 outside diameter used in Barlow hoop stress"),
    "YS_SUBCRIT_ONSET": Param(586.0, "MPa", "harris2025", "reported",
                              "Loginow & Phelps: subcritical cracking in H2 seen for yield strength > 586 MPa"),

    # ---- Environment / inhibitors ----------------------------------------------------
    "INHIB_MAX_EFF": Param(0.97, "fraction", "ma2024_inhib", "reported",
                           "max inhibition efficiency at 500 mg/L ionic-liquid inhibitor, X80 in CO2"),

    # ---- Model estimates (trend supported by source, magnitude is ours) --------------
    "MU_WET_COEFF": Param(0.24, "eV", "callister_mse10", "model_estimate",
                          "extra H chemical potential from water reduction in a condensed film"),
    "TRAP_SOLV_COEFF": Param(0.30, "eV", "laureys2020", "model_estimate", "trap stabilisation by wet charging"),
    "LINER_TRAP_COUPLING": Param(1.42, "eV", "zeng2026", "model_estimate",
                                 "shell raises the energy of the steel-side site (proton-permeable, not a wall)"),
    "J_TAFEL_BASE": Param(0.08, "eV", "zeng2026", "model_estimate", "recombination coupling without Se shell"),
    "J_TAFEL_SE": Param(0.48, "eV", "zeng2026", "model_estimate", "added recombination coupling at volcano peak"),
    "T_INGRESS": Param(0.26, "eV", "wan2025_fes", "model_estimate", "surface->trap hopping amplitude"),
    "T_INGRESS_SHELL_BLOCK": Param(0.72, "fraction", "wan2025_fes", "model_estimate",
                                   "fractional hopping suppression by the shell (surface films lower permeation)"),
    "CO_POISON_DG": Param(0.42, "eV", "zeng2026", "model_estimate", "H* destabilisation per unit CO coverage"),
    "CO_SHELL_RELIEF": Param(0.75, "fraction", "zeng2026", "model_estimate",
                             "fraction of CO poisoning removed at volcano peak (CO* 0.72-1.14 eV weaker)"),
    "H2S_K_PPM": Param(10.0, "ppm", "callister_mse10", "model_estimate", "half-coverage H2S level for recombination poisoning"),
    "INHIB_K_MGL": Param(100.0, "mg/L", "ma2024_inhib", "model_estimate", "Langmuir half-coverage inhibitor dose"),
}

# Trap library used by build_amorphskin_hamiltonian(trap_type=...)
TRAP_LIBRARY = {  # ordered by binding energy
    "dislocation_strain": "EB_DISLOC_STRAIN",   # 29 kJ/mol
    "vacancy_low": "EB_VACANCY_LOW",             # 30 kJ/mol
    "dislocation_core": "EB_DISLOC_CORE",        # 58 kJ/mol; default (X80 damage via dislocation trapping, liu2023_x80)
    "vacancy_high": "EB_VACANCY_HIGH",           # 60 kJ/mol
    "void": "EB_VOID",                           # 77 kJ/mol
    "tic_incoherent": "EB_TIC_INCOHERENT",       # 95 kJ/mol
}


def val(key: str) -> float:
    return P[key].value


def trap_energy_ev(trap_type: str = "dislocation_core") -> float:
    """Return the (negative) on-site energy of a trap: -E_b."""
    return -val(TRAP_LIBRARY[trap_type])


def is_reversible(trap_type: str) -> bool:
    return val(TRAP_LIBRARY[trap_type]) < val("EB_IRREVERSIBLE_CUT") - 1e-9  # >= 60 kJ/mol -> irreversible


def write_provenance(path: str = "data/parameter_provenance.csv") -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["key", "value", "unit", "kind", "source", "note", "url"])
        for k, p in P.items():
            w.writerow([k, p.value, p.unit, p.kind, p.source, p.note, REFERENCES[p.source]["url"]])
    return path


if __name__ == "__main__":
    out = write_provenance()
    counts: dict[str, int] = {}
    for k, p in P.items():
        counts[p.kind] = counts.get(p.kind, 0) + 1
        print(f"{k:24s} {p.value:>12.5g} {p.unit:9s} {p.kind:15s} {p.source}")
    print(f"\n{len(P)} parameters -> {out}  |  by kind: {counts}")
