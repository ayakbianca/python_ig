---
type: community
cohesion: 0.60
members: 6
---

# Main Orchestrator & Pipeline

**Cohesion:** 0.60 - moderately connected
**Members:** 6 nodes

## Members
- [[DataFrame_3]] - code
- [[config.py]] - code - config.py
- [[main.py]] - code - main.py
- [[pathlib]] - concept
- [[segment_by_voltage()]] - code - segmentation.py
- [[segmentation.py]] - code - segmentation.py

## Live Query (requires Dataview plugin)

```dataview
TABLE source_file, type FROM #community/Main_Orchestrator__Pipeline
SORT file.name ASC
```

## Connections to other communities
- 6 edges to [[_COMMUNITY_Curve Spline & Plotting]]
- 6 edges to [[_COMMUNITY_Main Orchestrator & Pipeline]]
- 4 edges to [[_COMMUNITY_Data Loading & Validation_1]]
- 4 edges to [[_COMMUNITY_Data Loading & Validation]]
- 3 edges to [[_COMMUNITY_Savitzky-Golay Filtering]]
- 1 edge to [[_COMMUNITY_Binned Peak Analysis (Standalone)]]
- 1 edge to [[_COMMUNITY_Module Cluster 7]]

## Top bridge nodes
- [[main.py]] - degree 19, connects to 5 communities
- [[segmentation.py]] - degree 7, connects to 3 communities
- [[config.py]] - degree 6, connects to 3 communities
- [[pathlib]] - degree 6, connects to 3 communities
- [[segment_by_voltage()]] - degree 4, connects to 1 community