"""Economic group labels for macro series.

FRED-MD groups follow McCracken & Ng (2016, JBES), Appendix "Data description",
which the paper uses for its group-ensemble network:

1 Output & income, 2 Labor market, 3 Housing, 4 Consumption, orders & inventories,
5 Money & credit, 6 Interest & exchange rates, 7 Prices, 8 Stock market.

The EA-MD-QD (Germany) series are mapped to the same eight groups by keyword
(see ``map_ea_md_qd_group``); the mapping is written to
``data/processed/de_macro_groups.csv`` so it can be inspected.
"""
from __future__ import annotations

import re

GROUP_NAMES = {
    1: "Output & income",
    2: "Labor market",
    3: "Housing",
    4: "Consumption, orders & inventories",
    5: "Money & credit",
    6: "Interest & exchange rates",
    7: "Prices",
    8: "Stock market",
}

_FRED_MD = {
    1: "RPI W875RX1 INDPRO IPFPNSS IPFINAL IPCONGD IPDCONGD IPNCONGD IPBUSEQ IPMAT IPDMAT "
    "IPNMAT IPMANSICS IPB51222S IPFUELS NAPMPI CUMFNS",
    2: "HWI HWIURATIO CLF16OV CE16OV UNRATE UEMPMEAN UEMPLT5 UEMP5TO14 UEMP15OV UEMP15T26 "
    "UEMP27OV CLAIMSx PAYEMS USGOOD CES1021000001 USCONS MANEMP DMANEMP NDMANEMP SRVPRD "
    "USTPU USWTRADE USTRADE USFIRE USGOVT CES0600000007 AWOTMAN AWHMAN NAPMEI "
    "CES0600000008 CES2000000008 CES3000000008",
    3: "HOUST HOUSTNE HOUSTMW HOUSTS HOUSTW PERMIT PERMITNE PERMITMW PERMITS PERMITW",
    4: "DPCERA3M086SBEA CMRMTSPLx RETAILx NAPM NAPMNOI NAPMSDI NAPMII ACOGNO AMDMNOx "
    "ANDENOx AMDMUOx BUSINVx ISRATIOx UMCSENTx",
    5: "M1SL M2SL M2REAL AMBSL BOGMBASE TOTRESNS NONBORRES BUSLOANS REALLN NONREVSL CONSPI "
    "MZMSL DTCOLNVHFNM DTCTHFNM INVEST",
    6: "FEDFUNDS CP3Mx TB3MS TB6MS GS1 GS5 GS10 AAA BAA COMPAPFFx TB3SMFFM TB6SMFFM T1YFFM "
    "T5YFFM T10YFFM AAAFFM BAAFFM TWEXMMTH TWEXAFEGSMTHx EXSZUSx EXJPUSx EXUSUKx EXCAUSx",
    7: "PPIFGS PPIFCG PPIITM PPICRM WPSFD49207 WPSFD49502 WPSID61 WPSID62 OILPRICEx PPICMM "
    "NAPMPRI CPIAUCSL CPIAPPSL CPITRNSL CPIMEDSL CUSR0000SAC CUSR0000SAD CUSR0000SAS "
    "CPIULFSL CUSR0000SA0L2 CUSR0000SA0L5 PCEPI DDURRG3M086SBEA DNDGRG3M086SBEA "
    "DSERRG3M086SBEA",
    8: "S&P 500|S&P: indust|S&P div yield|S&P PE ratio|VXOCLSx|VIXCLSx",
}

FRED_MD_GROUPS: dict[str, int] = {}
for _g, _s in _FRED_MD.items():
    for _name in (_s.split("|") if "|" in _s else _s.split()):
        FRED_MD_GROUPS[_name.strip()] = _g


def fred_md_group(series: str) -> int | None:
    """Return the McCracken-Ng group (1-8) of a FRED-MD mnemonic, or ``None`` if unknown."""
    return FRED_MD_GROUPS.get(series)


_EA_RULES: list[tuple[int, str]] = [
    (8, r"share|stock|equity|dax|eurostoxx|stoxx"),
    (6, r"interest|rate|yield|euribor|eonia|estr|exchange|neer|reer|usd|bond|spread|\bir"),
    (7, r"price|hicp|cpi|ppi|deflator|inflation|\bpp|oil|commodit"),
    (5, r"\bm1\b|\bm2\b|\bm3\b|money|loan|credit|deposit|lending"),
    (3, r"house|housing|dwelling|building|construction permit|\bperm"),
    (2, r"unemp|employ|labou?r|job|hours|wage|earn|vacanc"),
    (4, r"retail|order|inventor|confidence|sentiment|consum|car|registration|turnover|sales|survey"),
    (1, r"production|industr|\bip|output|capacity|manufactur|gdp|energy|construction"),
]


# Explicit mapping of the EA-MD-QD monthly mnemonics (country suffix removed),
# checked against the release's _data_description.pdf. Used before the keyword rules.
_EA_PREFIX: list[tuple[str, int]] = [
    ("UNE", 2),                          # unemployment (total, <25, >25)
    ("REER", 6), ("LTIRT", 6),           # real effective exchange rate, long-term rate
    ("IP", 1),                           # industrial production by MIG
    ("TRN", 4),                          # turnover in industry (sales)
    ("PPI", 7), ("HICP", 7),             # producer and consumer prices
    ("KCONFIX", 3),                      # construction confidence (closest to housing)
    ("ICONFIX", 4), ("CCONFIX", 4), ("ESENTIX", 4), ("RTCONFIX", 4), ("SCONFIX", 4),
    ("BCI", 4), ("CCI", 4),              # surveys / confidence
    ("SHIX", 8),                         # share price index
]


def map_ea_md_qd_group(series: str, description: str = "") -> int:
    """Map a German EA-MD-QD series to one of the 8 FRED-MD groups (0 = unmatched).

    Exact mnemonic prefixes first (``_EA_PREFIX``), then keywords.
    """
    base = re.sub(r"_[A-Z]{2}$", "", series)
    for prefix, grp in _EA_PREFIX:
        if base.startswith(prefix):
            return grp
    text = f"{series} {description}".lower()
    for grp, pattern in _EA_RULES:
        if re.search(pattern, text):
            return grp
    return 0
