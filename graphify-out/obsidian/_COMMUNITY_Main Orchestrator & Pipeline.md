---
type: community
cohesion: 0.33
members: 7
---

# Main Orchestrator & Pipeline

**Cohesion:** 0.33 - loosely connected
**Members:** 7 nodes

## Members
- [[Path_1]] - code
- [[Path_3]] - code
- [[Save each segmented domain as a separate CSV file.]] - rationale - segmentation.py
- [[_prepare_output_dirs()]] - code - main.py
- [[main()]] - code - main.py
- [[run_pipeline()]] - code - main.py
- [[save_segments()]] - code - segmentation.py

## Live Query (requires Dataview plugin)

```dataview
TABLE source_file, type FROM #community/Main_Orchestrator__Pipeline
SORT file.name ASC
```

## Connections to other communities
- 6 edges to [[_COMMUNITY_Main Orchestrator & Pipeline_1]]
- 3 edges to [[_COMMUNITY_Data Loading & Validation]]
- 3 edges to [[_COMMUNITY_Curve Spline & Plotting]]
- 1 edge to [[_COMMUNITY_Data Loading & Validation_1]]
- 1 edge to [[_COMMUNITY_Savitzky-Golay Filtering]]

## Top bridge nodes
- [[run_pipeline()]] - degree 14, connects to 5 communities
- [[save_segments()]] - degree 5, connects to 1 community
- [[_prepare_output_dirs()]] - degree 3, connects to 1 community
- [[main()]] - degree 2, connects to 1 community