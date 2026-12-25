"""Write the Stage 1 data inspection report from the saved JSON."""
import json
import pandas as pd
from config import *

r = json.loads((RESULTS / "data_inspection.json").read_text())
c = pd.read_csv(CLEAN_CSV)
flg = pd.crosstab(c["Flgs"], c[CATEGORY])
mac = pd.crosstab(c["SrcMac"], c[CATEGORY])

def table(df):
    head = [df.index.name or ""] + [str(x) for x in df.columns]
    rows = [head, ["---"] * len(head)] + [[str(i)] + [str(v) for v in row] for i, row in zip(df.index, df.values)]
    return "\n".join("| " + " | ".join(x) + " |" for x in rows)

d = r["class_distribution_final"]
text = f"""# Stage 1: Data Inspection Report

Dataset file: `{RAW_CSV.name}`
SHA-256: `{r['sha256']}`
Download date: 24 December 2026. Source: official WUSTL EHMS page.

## Counts
| Item | Value |
|---|---|
| Rows in file | {r['rows_raw']} |
| Columns | {r['columns']} |
| Missing values | {r['missing_values']} |
| Infinite values | {r['infinite_values']} |
| Exact duplicate rows in file | {r['exact_duplicate_rows_raw']} |
| Duplicates after removing identifiers | {r['duplicates_removed_after_identifier_removal']} |
| Conflicting duplicates | {r['conflicting_duplicate_rows']} |
| Final rows | {r['rows_final']} |
| Normal | {d['normal']} |
| Spoofing | {d['Spoofing']} |
| Data Alteration | {d['Data Alteration']} |

## Columns
Identifiers removed: {', '.join(IDENTIFIERS)}.
Constant network columns removed: {', '.join(r['constant_network_columns_dropped'])}.
`Dir` is constant, so only `Flgs` is one-hot encoded.

## Entries to note (kept, not removed)
Zero biometric readings: {', '.join(f'{k} {v}' for k, v in r['biometric_zero_readings'].items() if v)}.
Negative ST values: {r['negative_ST']}.
`Sport` holds text service names in {sum(r['non_numeric_Sport'].values())} rows ({', '.join(r['non_numeric_Sport'])}); this matters only for the LEAKY demonstration.

## Observations that affect interpretation
Source MAC address separates the classes completely:

{table(mac)}

The network flag `Flgs` almost identifies Data Alteration:

{table(flg)}
"""
(RESULTS / "stage1_data_inspection_report.md").write_text(text)
