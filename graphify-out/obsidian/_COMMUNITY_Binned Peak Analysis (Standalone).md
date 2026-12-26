---
type: community
cohesion: 0.29
members: 8
---

# Binned Peak Analysis (Standalone)

**Cohesion:** 0.29 - loosely connected
**Members:** 8 nodes

## Members
- [[Ekstraksi puncak berbasis bin fisis lokal. Menjamin puncak binarus rendah…]] - rationale - integration.py
- [[Membaca CSV langsung dari kolom tegangan sejati U_B dan arus I_A.]] - rationale - integration.py
- [[Mendeteksi kolom Acceleration voltage U_B  V dan Collector current I_A  nA.]] - rationale - integration.py
- [[extract_peaks_per_bin()]] - code - integration.py
- [[integration.py]] - code - integration.py
- [[load_dataset_direct()]] - code - integration.py
- [[resolve_exact_columns()]] - code - integration.py
- [[scipy_stats]] - concept

## Live Query (requires Dataview plugin)

```dataview
TABLE source_file, type FROM #community/Binned_Peak_Analysis_Standalone
SORT file.name ASC
```

## Connections to other communities
- 3 edges to [[_COMMUNITY_Curve Spline & Plotting]]
- 2 edges to [[_COMMUNITY_Data Loading & Validation]]
- 1 edge to [[_COMMUNITY_Main Orchestrator & Pipeline_1]]
- 1 edge to [[_COMMUNITY_Savitzky-Golay Filtering]]

## Top bridge nodes
- [[integration.py]] - degree 9, connects to 4 communities
- [[load_dataset_direct()]] - degree 4, connects to 1 community
- [[extract_peaks_per_bin()]] - degree 3, connects to 1 community