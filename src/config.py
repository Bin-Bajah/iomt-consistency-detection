"""Shared settings for the whole project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "wustl-ehms-2020_with_attacks_categories.csv"
CLEAN_CSV = ROOT / "data" / "clean.csv"
RESULTS = ROOT / "results"
FOLDS = RESULTS / "folds.json"
SEED = 42

IDENTIFIERS = ["SrcAddr", "DstAddr", "Sport", "Dport", "SrcMac", "DstMac", "Packet_num"]
TARGET, CATEGORY = "Label", "Attack Category"
NETWORK = ["Dir", "Flgs", "SrcBytes", "DstBytes", "SrcLoad", "DstLoad", "SrcGap", "DstGap",
           "SIntPkt", "DIntPkt", "SIntPktAct", "DIntPktAct", "SrcJitter", "DstJitter",
           "sMaxPktSz", "dMaxPktSz", "sMinPktSz", "dMinPktSz", "Dur", "Trans", "TotPkts",
           "TotBytes", "Load", "Loss", "pLoss", "pSrcLoss", "pDstLoss", "Rate"]
BIOMETRIC = ["Temp", "SpO2", "Pulse_Rate", "SYS", "DIA", "Heart_rate", "Resp_Rate", "ST"]
CATEGORICAL = ["Dir", "Flgs"]
