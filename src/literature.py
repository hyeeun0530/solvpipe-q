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
# References. Single source of truth: REFERENCES.md and references.bib are generated from
# this dict by `python -m src.literature`. Every journal entry was checked against Crossref
# (2026-12-03); values marked "reported" were checked against the source text.
#   role = "parameter"   -> at least one numerical parameter below takes its value from it
#          "qualitative" -> supports the direction/form of an effect only (model estimates)
#          "method"      -> supports a model term or mechanism choice; no number is taken from it
#          "background"  -> cited for context only (none at present)
#   access = optional link to the excerpt that was actually read (not part of the citation)
# --------------------------------------------------------------------------------------
REFERENCES: dict[str, dict] = {
    "zeng2026": dict(
        type="article", role="parameter",
        authors=["Zeng, B.", "Yang, S.", "Wang, Y.", "Dong, B.", "Ma, F."],
        title="Selenium-Induced Directional Growth of Ultrathin Nanowires with Subnano Amorphous "
              "Shells for High-Performance Multifunctional Electrocatalysis",
        journal="ACS Nano", year=2026, volume="20", issue="28", pages="20263–20276",
        doi="10.1021/acsnano.6c05450",
        used_for="ΔG_H*, H2O-dissociation barriers, d-band centres (Fig. 6g–i); shell thickness "
                 "(Fig. 4); Tafel slope (Fig. 5b); CO* adsorption (Fig. 8f); EXAFS CN; PBE+U U_Ni; durability"),
    "callister2018": dict(
        type="book", role="parameter",
        authors=["Callister, W. D., Jr.", "Rethwisch, D. G."],
        title="Materials Science and Engineering: An Introduction", edition="10th",
        publisher="Wiley", address="Hoboken, NJ", year=2018, isbn="978-1-119-40549-8",
        chapter="Ch. 5 (Design Problem 5.D1, Eq. 5.16a, Sieverts' law) and Ch. 17 (Sec. 17.7, hydrogen embrittlement)",
        url="https://www.wiley.com/en-us/Materials+Science+and+Engineering%3A+An+Introduction%2C+10th+Edition-p-9781119405498",
        access=["https://cashmere.io/v/Lg8goAWXg", "https://cashmere.io/v/ztNKdrQcy"],
        used_for="Sieverts exponent 1/2 (Eq. 5.16a); H2S as a recombination poison and hydrogen "
                 "embrittlement mechanism (Sec. 17.7)"),
    "lippold2015": dict(
        type="book", role="method",
        authors=["Lippold, J. C."],
        title="Welding Metallurgy and Weldability", publisher="Wiley", address="Hoboken, NJ",
        year=2015, isbn="978-1-118-23070-1", doi="10.1002/9781118960332",
        chapter="Sec. 5.2, Hydrogen Embrittlement Theories (decohesion, HELP)",
        access=["https://cashmere.io/v/FVA66YmKK"],
        used_for="decohesion mechanism behind treating trapped H × strength as the embrittlement precursor "
                 "(hamiltonian.py q2 observable; failure_ml.py label generator)"),
    "gmehling2019": dict(
        type="book", role="parameter",
        authors=["Gmehling, J.", "Kleiber, M.", "Kolbe, B.", "Rarey, J."],
        title="Chemical Thermodynamics for Process Simulation", edition="2nd",
        publisher="Wiley-VCH", address="Weinheim", year=2019, isbn="978-3-527-34325-6",
        chapter="Table 7.2, relative dielectric constants at 298.15 K",
        url="https://www.wiley-vch.de/en/areas-interest/engineering/chemical-biochemical-engineering-10cg/"
            "process-engineering-10cg1/chemical-thermodynamics-for-process-simulation-978-3-527-34325-6",
        access=["https://cashmere.io/v/MrQkn6Xf4"],
        used_for="ε_r(water, 298.15 K) = 78.54 (Table 7.2)"),
    "laureys2020": dict(
        type="article", role="parameter",
        authors=["Laureys, A.", "Claeys, L.", "Pinson, M.", "Depover, T.", "Verbeken, K."],
        title="Thermal desorption spectroscopy evaluation of hydrogen-induced damage and "
              "deformation-induced defects",
        journal="Mater. Sci. Technol.", year=2020, volume="36", issue="13", pages="1389–1397",
        doi="10.1080/02670836.2020.1783618",
        used_for="trap binding energies compiled in the Introduction: dislocation strain field 29 kJ/mol "
                 "(their refs 30,31), dislocation core 58 kJ/mol (refs 32,33), vacancies 30–60 kJ/mol "
                 "(ab initio, refs 27,28), voids/surfaces 77 kJ/mol (ref 29)"),
    "findley2015": dict(
        type="article", role="parameter",
        authors=["Findley, K. O.", "O'Brien, M. K.", "Nako, H."],
        title="Critical Assessment 17: Mechanisms of hydrogen induced cracking in pipeline steels",
        journal="Mater. Sci. Technol.", year=2015, volume="31", issue="14", pages="1673–1680",
        doi="10.1080/02670836.2015.1121017",
        used_for="~95 kJ/mol incoherent TiC; >60 kJ/mol irreversible-trap cut-off; H2S promotes H uptake"),
    "harris2025": dict(
        type="article", role="parameter",
        authors=["Harris, Z. D.", "Somerday, B. P."],
        title="Hydrogen embrittlement of steels: Mechanical properties in gaseous hydrogen",
        journal="Int. Mater. Rev.", year=2025, volume="70", issue="5", pages="394–421",
        doi="10.1177/09506608251338698",
        used_for="(f/f_ref)^1/2 scaling with f_ref evaluated at 106 MPa; subcritical cracking for yield "
                 "strength > 586 MPa (after Loginow & Phelps)"),
    "sanmarchi2007": dict(
        type="article", role="parameter",
        authors=["San Marchi, C.", "Somerday, B. P.", "Robinson, S. L."],
        title="Permeability, solubility and diffusivity of hydrogen isotopes in stainless steels at "
              "high gas pressures",
        journal="Int. J. Hydrogen Energy", year=2007, volume="32", issue="1", pages="100–116",
        doi="10.1016/j.ijhydene.2006.05.008",
        access=["https://www.osti.gov/servlets/purl/1145508"],
        used_for="Abel–Noble H2 equation of state, f = P exp(bP/RT), b = 15.84 cm³/mol "
                 "(fit 223–473 K, P < 200 MPa)"),
    "liu2023": dict(
        type="article", role="method",
        authors=["Liu, W.", "Bi, W.", "Liu, J.", "Yan, M.", "Lan, W.", "Zhang, Y.", "Wen, W.", "Li, S.", "Yu, M."],
        title="Hydrogen damage behaviour of X80 steel under high voltage direct current interference",
        journal="Mater. Sci. Technol.", year=2023, volume="39", issue="18", pages="3177–3187",
        doi="10.1080/02670836.2023.2242722",
        used_for="choice of the dislocation-core trap as the X80 default (hydrogen damage attributed to "
                 "trapping at dislocations)"),
    "cheng2023": dict(
        type="article", role="parameter",
        authors=["Cheng, W.", "Song, B.", "Mao, J.", "Li, L."],
        title="Role of vanadium content in hydrogen diffusion behavior in X80 pipeline steel",
        journal="Ironmaking Steelmaking", year=2023, volume="50", issue="3", pages="257–265",
        doi="10.1080/03019233.2022.2103781",
        used_for="D_H in X80: 1.54×10⁻⁶ cm²/s (0.03 wt% V) and 9.97×10⁻⁷ cm²/s (0.14 wt% V)"),
    "zhou2020": dict(
        type="article", role="qualitative",
        authors=["Zhou, C.", "Fang, B.", "Wang, J.", "Hu, S.", "Ye, B.", "He, Y.", "Zheng, J.", "Zhang, L."],
        title="Effect of interaction between corrosion film and H2S/CO2 partial pressure ratio on the "
              "hydrogen permeation in X80 pipeline steel",
        journal="Corros. Eng., Sci. Technol.", year=2020, volume="55", issue="5", pages="392–399",
        doi="10.1080/1478422X.2020.1737384",
        used_for="H2S raises hydrogen permeation in X80 (direction of the H2S term)"),
    "wan2025": dict(
        type="article", role="qualitative",
        authors=["Wan, H.", "Wang, Y.", "Song, D.", "Cheng, Z.", "Cai, W.", "Chen, C."],
        title="Electrochemical properties and hydrogen barrier properties of mixed sulphide-iron compounds",
        journal="Corros. Eng., Sci. Technol.", year=2025, volume="60", issue="6", pages="462–473",
        doi="10.1177/1478422X241304217",
        used_for="surface films lower hydrogen permeation (direction of the shell-blocking term)"),
    "ma2024": dict(
        type="article", role="parameter",
        authors=["Ma, C.", "Liu, S.", "Wang, J.", "Zhao, W.", "Zhang, H.", "Gao, S.", "Rao, W."],
        title="Effect of ionic liquids on the corrosion behaviour of X80 pipeline steel",
        journal="Mater. Sci. Technol.", year=2024, volume="40", issue="14", pages="1042–1057",
        doi="10.1177/02670836241237682",
        used_for="97% maximum inhibition efficiency at 500 mg/L (X80, CO2-saturated)"),
    "ramlan2024": dict(
        type="article", role="qualitative",
        authors=["Ramlan, D. G.", "Norizan, N. A.", "Zulfaisal, N. A. Z.", "Othman, N. K.", "Yaakob, N."],
        title="Effect of hydrocarbon volume ratio in sweet top-of-the-line corrosion under "
              "water-hydrocarbon co-condensation",
        journal="Corros. Eng., Sci. Technol.", year=2024, volume="59", issue="5", pages="331–344",
        doi="10.1177/1478422X241249306",
        used_for="condensed water films in wet-gas lines (motivates the dew-margin → ε_r mapping)"),
    "norskov2004": dict(
        type="article", role="method",
        authors=["Nørskov, J. K.", "Rossmeisl, J.", "Logadottir, A.", "Lindqvist, L.", "Kitchin, J. R.",
                 "Bligaard, T.", "Jónsson, H."],
        title="Origin of the Overpotential for Oxygen Reduction at a Fuel-Cell Cathode",
        journal="J. Phys. Chem. B", year=2004, volume="108", issue="46", pages="17886–17892",
        doi="10.1021/jp047349j",
        used_for="computational hydrogen electrode: cathodic overpotential shifts μ_H by +eη "
                 "(cp_overpotential_v in hamiltonian.py)"),
    "cfr192_105": dict(
        type="regulation", role="parameter",
        authors=[], title="Design formula for steel pipe",
        container="Code of Federal Regulations, Title 49, §192.105", publisher="U.S. Government Publishing Office",
        year=2026, note_cite="accessed Dec 3, 2026",
        url="https://www.ecfr.gov/current/title-49/subtitle-B/chapter-I/subchapter-D/part-192/subpart-C/section-192.105",
        used_for="design formula P = (2St/D)·F·E·T (Barlow hoop stress)"),
    "api5l": dict(
        type="standard", role="parameter",
        authors=["American Petroleum Institute"], title="Line Pipe",
        container="API Specification 5L, 46th ed.", publisher="American Petroleum Institute",
        address="Washington, DC", year=2018, note_cite="identical requirements in ISO 3183:2019",
        url="https://www.api.org/products-and-services/standards/important-standards-announcements/standard-5l",
        used_for="SMYS (Tables 6–7): L360/X52 360 MPa, L450/X65 450 MPa, L485/X70 485 MPa, "
                 "L555/X80 555 MPa (PSL 2 only); NPS 18 = 457 mm OD"),
}

# Old keys kept as aliases so earlier notes/scripts still resolve.
_ALIASES = {"callister_mse10": "callister2018", "callister_sieverts": "callister2018",
            "lippold2014": "lippold2015", "gmehling_eps": "gmehling2019",
            "sanmarchi_fugacity": "sanmarchi2007", "liu2023_x80": "liu2023",
            "cheng2023_x80": "cheng2023", "zhou2020_x80": "zhou2020", "wan2025_fes": "wan2025",
            "ma2024_inhib": "ma2024", "ramlan2024_tlc": "ramlan2024", "norskov2004_che": "norskov2004"}


def _finalise_refs() -> None:
    for k, r in REFERENCES.items():
        if "url" not in r:
            r["url"] = f"https://doi.org/{r['doi']}"
        r["cite"] = format_acs(k)
    for old, new in _ALIASES.items():
        REFERENCES[old] = REFERENCES[new]


def _authors_acs(a: list[str]) -> str:
    return "; ".join(a)


def format_acs(key: str) -> str:
    """ACS-style citation string."""
    r = REFERENCES[key]
    au = _authors_acs(r.get("authors", []))
    if r["type"] == "article":
        s = (f"{au} {r['title']}. {r['journal']} {r['year']}, {r['volume']} ({r['issue']}), "
             f"{r['pages']}. https://doi.org/{r['doi']}")
    elif r["type"] == "book":
        ed = f", {r['edition']} ed." if r.get("edition") else ""
        s = f"{au} {r['title']}{ed}; {r['publisher']}: {r['address']}, {r['year']}"
        s += f"; {r['chapter']}." if r.get("chapter") else "."
        s += f" ISBN {r['isbn']}."
        if r.get("doi"):
            s += f" https://doi.org/{r['doi']}"
    elif r["type"] == "standard":
        s = (f"{au}. {r['title']}; {r['container']}; {r['publisher']}: {r['address']}, {r['year']}"
             f" ({r['note_cite']}).")
    else:  # regulation
        s = f"{r['title']}. {r['container']}; {r['publisher']}, {r['year']}. {r['url']} ({r['note_cite']})."
    return s


def format_bibtex(key: str) -> str:
    r = REFERENCES[key]
    def esc(t: str) -> str:
        return t.replace("&", r"\&").replace("–", "--")
    au = " and ".join(a.replace("Callister, W. D., Jr.", "Callister, Jr., W. D.") for a in r.get("authors", [])) if r["type"] not in ("standard",) else "{American Petroleum Institute}"
    f: dict[str, str] = {}
    if r["type"] == "article":
        kind = "article"
        f.update(author=au, title="{" + r["title"] + "}", journal=r["journal"], year=str(r["year"]),
                 volume=r["volume"], number=r["issue"], pages=r["pages"], doi=r["doi"])
    elif r["type"] == "book":
        kind = "book"
        f.update(author=au, title="{" + r["title"] + "}", publisher=r["publisher"], address=r["address"],
                 year=str(r["year"]), isbn=r["isbn"])
        if r.get("edition"):
            f["edition"] = r["edition"]
        if r.get("doi"):
            f["doi"] = r["doi"]
        if r.get("chapter"):
            f["note"] = r["chapter"]
    elif r["type"] == "standard":
        kind = "techreport"
        f.update(author=au, title="{" + r["title"] + "}", institution=r["publisher"], address=r["address"],
                 type="{API Specification 5L, 46th ed.}", year=str(r["year"]), note=r["note_cite"], url=r["url"])
    else:
        kind = "misc"
        f.update(title="{" + r["container"] + ": " + r["title"] + "}", howpublished=r["publisher"],
                 year=str(r["year"]), url=r["url"], note=r["note_cite"])
    body = ",\n".join(f"  {k} = {{{esc(v)}}}" if not v.startswith("{") else f"  {k} = {{{esc(v)}}}"
                      for k, v in f.items() if v)
    return f"@{kind}{{{key},\n{body}\n}}"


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
    # ---- Nanoshell surface chemistry: Zeng et al. 2026 (checked against the full text) ----
    "DG_H_PTNI": Param(-0.35, "eV", "zeng2026", "reported", "ΔG_H* on Pt sites of PtNi (Fig. 6h)"),
    "DG_H_PTNISE": Param(-0.04, "eV", "zeng2026", "reported", "ΔG_H* on Pt sites of amorphous PtNiSe (Fig. 6h)"),
    "EA_H2O_PTNI": Param(0.50, "eV", "zeng2026", "reported", "H2O-dissociation barrier on PtNi (Fig. 6i)"),
    "EA_H2O_PTNISE": Param(0.26, "eV", "zeng2026", "reported",
                           "H2O-dissociation barrier on PtNi-Se (Fig. 6i); H2O adsorbs mainly on Ni sites"),
    "EA_H2O_PT": Param(0.62, "eV", "zeng2026", "reported", "H2O-dissociation barrier on Pt (Fig. 6i)"),
    "D_BAND_PTNI": Param(-2.412, "eV", "zeng2026", "reported", "d-band centre, PtNi (Fig. 6g)"),
    "D_BAND_PTNISE": Param(-2.534, "eV", "zeng2026", "reported", "d-band centre, PtNi-Se shell (Fig. 6g)"),
    "TAFEL_SLOPE_PH14": Param(30.0, "mV/dec", "zeng2026", "reported",
                              "PtNi-Se1 Tafel slope at pH 14, Tafel-step limited (Fig. 5b)"),
    "SHELL_NM_SE05": Param(0.4, "nm", "zeng2026", "reported", "amorphous shell thickness, PtNi-Se0.5 (Fig. 4f,g)"),
    "SHELL_NM_SE1": Param(0.7, "nm", "zeng2026", "reported", "amorphous shell thickness, PtNi-Se1 (Fig. 4k-n)"),
    "CO_WEAKER_MIN": Param(0.72, "eV", "zeng2026", "reported",
                           "CO* adsorption energy lower than on Pt(111)/PtNi, lower bound (Fig. 8f)"),
    "CO_WEAKER_MAX": Param(1.14, "eV", "zeng2026", "reported",
                           "CO* adsorption energy lower than on Pt(111)/PtNi, upper bound (Fig. 8f)"),
    "CN_PTPT": Param(8.2, "-", "zeng2026", "reported", "EXAFS Pt-Pt coordination number, PtNi-Se1 (Pt foil = 12)"),
    "U_NI_DFT": Param(6.4, "eV", "zeng2026", "reported", "Hubbard U for Ni in their PBE+U calculations (Methods)"),
    "DURABILITY_LOSS": Param(0.06, "fraction", "zeng2026", "reported",
                             "activity loss after 1000 h at 400 mA/cm2, pH 14 and 0 (Abstract; Fig. 5g)"),
    # derived from Zeng
    "DG_H_SHIFT_SE1": Param(0.31, "eV", "zeng2026", "derived", "DG_H_PTNISE - DG_H_PTNI = -0.04 - (-0.35)"),
    "D_BAND_SHIFT": Param(-0.122, "eV", "zeng2026", "derived", "D_BAND_PTNISE - D_BAND_PTNI = -2.534 - (-2.412)"),
    "H2O_BARRIER_REDUCTION": Param(0.48, "fraction", "zeng2026", "derived",
                                   "(EA_PTNI - EA_PTNISE)/EA_PTNI = (0.50-0.26)/0.50"),

    # ---- Steel trap energetics (binding energies; positive kJ/mol = deeper trap) -------
    # Laureys values are as compiled in their Introduction (checked in the full text); the
    # primary sources are given in each note.
    "EB_DISLOC_STRAIN": Param(_kj_to_ev(29.0), "eV", "laureys2020", "reported",
                              "29 kJ/mol, dislocation elastic-strain field (Laureys refs 30,31: Tien 1976; "
                              "Castaño-Rivera 2012)"),
    "EB_VACANCY_LOW": Param(_kj_to_ev(30.0), "eV", "laureys2020", "reported",
                            "vacancy, 30 kJ/mol lower bound of the ab initio 30-60 kJ/mol range (refs 27,28)"),
    "EB_VACANCY_HIGH": Param(_kj_to_ev(60.0), "eV", "laureys2020", "reported",
                             "vacancy, 60 kJ/mol upper bound of the ab initio 30-60 kJ/mol range (refs 27,28)"),
    "EB_DISLOC_CORE": Param(_kj_to_ev(58.0), "eV", "laureys2020", "reported",
                            "58 kJ/mol, dislocation core (Laureys refs 32,33: Hirth 1980; Gibala & Kumnick 1984)"),
    "EB_VOID": Param(_kj_to_ev(77.0), "eV", "laureys2020", "reported",
                     "77 kJ/mol, voids and surfaces, ab initio (Laureys ref 29: Picraux 1981); TDS activation "
                     "energies for microvoids are lower (35.2 kJ/mol, Choo & Lee; 29.1 kJ/mol, Findley Table 1)"),
    "EB_TIC_INCOHERENT": Param(_kj_to_ev(95.0), "eV", "findley2015", "reported",
                               "~95 kJ/mol incoherent TiC (irreversible); Findley notes the entry barrier may "
                               "prevent room-temperature trapping"),
    "EB_IRREVERSIBLE_CUT": Param(_kj_to_ev(60.0), "eV", "findley2015", "reported",
                                 "traps > 60 kJ/mol treated as irreversible (Findley: 'somewhat arbitrary')"),
    "D_H_X80_LOWV": Param(1.54e-6, "cm2/s", "cheng2023", "reported", "H diffusion coefficient, X80 with 0.03 wt% V (Abstract)"),
    "D_H_X80_HIGHV": Param(9.97e-7, "cm2/s", "cheng2023", "reported",
                           "H diffusion coefficient, X80 with 0.14 wt% V (Abstract)"),

    # ---- Gas-phase thermodynamics ------------------------------------------------------
    "ABEL_NOBLE_B": Param(15.84e-6, "m3/mol", "sanmarchi2007", "reported",
                          "H2 co-volume b = 15.84 cm3/mol; fit range 223-473 K, P < 200 MPa"),
    "F_REF_MPA": Param(106.0, "MPa", "harris2025", "reported",
                       "pressure at which f_ref is evaluated in the (f/f_ref)^1/2 scaling (ASME CC 2938 basis)"),
    "SIEVERTS_EXPONENT": Param(0.5, "-", "callister2018", "reported",
                               "C_H proportional to p_H2^(1/2) (Eq. 5.16a, Design Problem 5.D1)"),
    "T_SERVICE": Param(298.15, "K", "gmehling2019", "model_estimate",
                       "assumed ambient pipeline temperature; equals the Table 7.2 reference temperature"),
    "EPS_WATER": Param(78.54, "-", "gmehling2019", "reported", "water relative permittivity at 298.15 K (Table 7.2)"),

    # ---- Pipe mechanics / standards --------------------------------------------------
    "SMYS_X52": Param(360.0, "MPa", "api5l", "standard", "SMYS L360/X52 = 360 MPa (52,200 psi), Tables 6-7"),
    "SMYS_X65": Param(450.0, "MPa", "api5l", "standard", "SMYS L450/X65 = 450 MPa (65,300 psi), Tables 6-7"),
    "SMYS_X70": Param(485.0, "MPa", "api5l", "standard", "SMYS L485/X70 = 485 MPa (70,300 psi), Tables 6-7"),
    "SMYS_X80": Param(555.0, "MPa", "api5l", "standard", "SMYS L555/X80 = 555 MPa (80,500 psi), PSL 2 only, Table 7"),
    "PIPE_OD_MM": Param(457.0, "mm", "api5l", "model_estimate",
                        "NPS 18 outside diameter (457 mm) used in the Barlow hoop stress; choice of size is ours"),
    "YS_SUBCRIT_ONSET": Param(586.0, "MPa", "harris2025", "reported",
                              "subcritical cracking in H2 for yield strength > 586 MPa (Loginow & Phelps 1975, "
                              "as reviewed by Harris & Somerday)"),

    # ---- Environment / inhibitors ----------------------------------------------------
    "INHIB_MAX_EFF": Param(0.97, "fraction", "ma2024", "reported",
                           "max inhibition efficiency at 500 mg/L ionic-liquid inhibitor, X80, CO2-saturated (Abstract)"),

    # ---- Model estimates: the magnitude is ours. `source` names the work that supports the
    #      direction of the effect only; the CSV marks these as source_role = qualitative. ----
    "MU_WET_COEFF": Param(0.24, "eV", "callister2018", "model_estimate",
                          "extra H chemical potential from water reduction in a condensed film"),
    "TRAP_SOLV_COEFF": Param(0.30, "eV", "laureys2020", "model_estimate", "trap stabilisation by wet (electrochemical) charging"),
    "LINER_TRAP_COUPLING": Param(1.42, "eV", "zeng2026", "model_estimate",
                                 "shell raises the energy of the steel-side site; Zeng reports a proton-permeable "
                                 "shell, not this coupling"),
    "J_TAFEL_BASE": Param(0.08, "eV", "zeng2026", "model_estimate", "recombination coupling without Se shell; not in Zeng"),
    "J_TAFEL_SE": Param(0.48, "eV", "zeng2026", "model_estimate",
                        "added recombination coupling at volcano peak; trend from Zeng's Tafel-step kinetics"),
    "T_INGRESS": Param(0.26, "eV", "wan2025", "model_estimate", "surface->trap hopping amplitude"),
    "T_INGRESS_SHELL_BLOCK": Param(0.72, "fraction", "wan2025", "model_estimate",
                                   "fractional hopping suppression by the shell; Wan shows surface films lower permeation"),
    "CO_POISON_DG": Param(0.42, "eV", "zeng2026", "model_estimate", "H* destabilisation per unit CO coverage; not in Zeng"),
    "CO_SHELL_RELIEF": Param(0.75, "fraction", "zeng2026", "model_estimate",
                             "fraction of CO poisoning removed at volcano peak; trend from Fig. 8f"),
    "H2S_K_PPM": Param(10.0, "ppm", "zhou2020", "model_estimate", "half-coverage H2S level for recombination poisoning"),
    "INHIB_K_MGL": Param(100.0, "mg/L", "ma2024", "model_estimate",
                         "Langmuir half-coverage dose; Ma report non-monotonic behaviour with dose"),
}

# Trap library used by build_amorphskin_hamiltonian(trap_type=...)
TRAP_LIBRARY = {  # ordered by binding energy
    "dislocation_strain": "EB_DISLOC_STRAIN",   # 29 kJ/mol
    "vacancy_low": "EB_VACANCY_LOW",             # 30 kJ/mol
    "dislocation_core": "EB_DISLOC_CORE",        # 58 kJ/mol; default (X80 damage via dislocation trapping, liu2023)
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


_finalise_refs()

SOURCE_ROLE = {"reported": "value", "derived": "value", "standard": "value", "model_estimate": "qualitative"}


def write_provenance(path: str = "data/parameter_provenance.csv") -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["key", "value", "unit", "kind", "source", "source_role", "note", "url"])
        for k, p in P.items():
            w.writerow([k, p.value, p.unit, p.kind, p.source, SOURCE_ROLE[p.kind], p.note, REFERENCES[p.source]["url"]])
    return path


def _ordered_keys() -> list[str]:
    keys = [k for k in REFERENCES if k not in _ALIASES]
    used = [k for k in keys if any(p.source == k for p in P.values())]
    return used + [k for k in keys if k not in used]


def write_references(md_path: str = "REFERENCES.md", bib_path: str = "references.bib") -> tuple[str, str]:
    """Generate REFERENCES.md (ACS style, numbered) and references.bib from REFERENCES."""
    keys = _ordered_keys()
    n_par = {k: sum(p.source == k for p in P.values()) for k in keys}
    lines = ["# References", "",
             "Generated by `python -m src.literature` from `src/literature.py`. Do not edit by hand.", "",
             "ACS style. Keys in brackets match the `source` column of `data/parameter_provenance.csv`.",
             "All DOIs were checked against Crossref; every `reported` value was checked against the source text.", ""]
    sections = [("parameter", "Sources of numerical parameters"),
                ("qualitative", "Sources for the direction of an effect (model estimates only)"),
                ("method", "Sources for model form and mechanisms (no number taken from these)"),
                ("background", "Background (no number taken from these)")]
    i = 0
    for role, head in sections:
        ks = [k for k in keys if REFERENCES[k]["role"] == role]
        if not ks:
            continue
        lines += [f"## {head}", ""]
        for k in ks:
            i += 1
            r = REFERENCES[k]
            lines.append(f"{i}. {format_acs(k)} [`{k}`]")
            extra = f"Used for: {r['used_for']}."
            if n_par[k]:
                extra += f" Parameters: {n_par[k]}."
            lines.append(f"   - {extra}")
            if r.get("access"):
                lines.append("   - Excerpt read: " + ", ".join(r["access"]))
        lines.append("")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    with open(bib_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(format_bibtex(k) for k in keys) + "\n")
    return md_path, bib_path


if __name__ == "__main__":
    out = write_provenance()
    md, bib = write_references()
    counts: dict[str, int] = {}
    for k, p in P.items():
        counts[p.kind] = counts.get(p.kind, 0) + 1
        print(f"{k:24s} {p.value:>12.5g} {p.unit:9s} {p.kind:15s} {p.source}")
    print(f"\n{len(P)} parameters -> {out}  |  by kind: {counts}  |  {md}, {bib}")
