---
type: community
cohesion: 0.50
members: 5
---

# Data Loading & Validation

**Cohesion:** 0.50 - moderately connected
**Members:** 5 nodes

## Members
- [[Group trials by stripping trailing _DATAn or ' vn' suffixes.]] - rationale - data_validating.py
- [[collections]] - concept
- [[data_validating.py]] - code - data_validating.py
- [[group_datasets_by_params()]] - code - data_validating.py
- [[re]] - concept

## Live Query (requires Dataview plugin)

```dataview
TABLE source_file, type FROM #community/Data_Loading__Validation
SORT file.name ASC
```

## Connections to other communities
- 4 edges to [[_COMMUNITY_Main Orchestrator & Pipeline_1]]
- 4 edges to [[_COMMUNITY_Data Loading & Validation]]
- 1 edge to [[_COMMUNITY_Main Orchestrator & Pipeline]]

## Top bridge nodes
- [[data_validating.py]] - degree 10, connects to 2 communities
- [[group_datasets_by_params()]] - degree 5, connects to 2 communities