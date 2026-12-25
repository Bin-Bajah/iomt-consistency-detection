# Stage 1: Data Inspection Report

Dataset file: `wustl-ehms-2020_with_attacks_categories.csv`
SHA-256: `8359da96154fa60247df9d75e52d232077acb9886c09c36de2a0aaaee6cf2c25`
Download date: 24 December 2026. Source: official WUSTL EHMS page.

## Counts
| Item | Value |
|---|---|
| Rows in file | 16318 |
| Columns | 45 |
| Missing values | 0 |
| Infinite values | 0 |
| Exact duplicate rows in file | 0 |
| Duplicates after removing identifiers | 0 |
| Conflicting duplicates | 0 |
| Final rows | 16318 |
| Normal | 14272 |
| Spoofing | 1124 |
| Data Alteration | 922 |

## Columns
Identifiers removed: SrcAddr, DstAddr, Sport, Dport, SrcMac, DstMac, Packet_num.
Constant network columns removed: Dir, SrcGap, DstGap, DIntPktAct, dMinPktSz, Trans.
`Dir` is constant, so only `Flgs` is one-hot encoded.

## Entries to note (kept, not removed)
Zero biometric readings: SpO2 2, Pulse_Rate 2, SYS 36, DIA 36, Heart_rate 3, Resp_Rate 869, ST 170.
Negative ST values: 124.
`Sport` holds text service names in 3 rows (dircproxy, fido, tfido); this matters only for the LEAKY demonstration.

## Observations that affect interpretation
Source MAC address separates the classes completely:

| SrcMac | Data Alteration | Spoofing | normal |
| --- | --- | --- | --- |
| 84:3a:4b:0f:5b:94 | 0 | 0 | 14272 |
| d8:9e:f3:95:02:75 | 922 | 1124 | 0 |

The network flag `Flgs` almost identifies Data Alteration:

| Flgs | Data Alteration | Spoofing | normal |
| --- | --- | --- | --- |
| M | 921 | 1 | 2 |
| M * | 0 | 0 | 7 |
| M d | 1 | 0 | 2 |
| MR | 0 | 1 | 0 |
| e | 0 | 984 | 14253 |
| e s | 0 | 0 | 8 |
| eR | 0 | 138 | 0 |
