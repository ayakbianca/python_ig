# Graph Report - rbl_metkom  (2026-12-24)

## Corpus Check
- Corpus is ~2,693 words - fits in a single context window. You may not need a graph.

## Summary
- 49 nodes · 107 edges · 8 communities (4 shown, 4 thin omitted)
- Extraction: 100% EXTRACTED · 0% INFERRED · 0% AMBIGUOUS
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Curve Spline & Plotting
- Binned Peak Analysis (Standalone)
- Main Orchestrator & Pipeline
- Main Orchestrator & Pipeline
- Data Loading & Validation
- Data Loading & Validation
- Savitzky-Golay Filtering
- Module Cluster 7

## God Nodes (most connected - your core abstractions)
1. `run_pipeline()` - 14 edges
2. `graph_individual()` - 8 edges
3. `graph_grouped()` - 8 edges
4. `load_datasets()` - 5 edges
5. `group_datasets_by_params()` - 5 edges
6. `save_cleaned_individual()` - 5 edges
7. `save_cleaned_grouped()` - 5 edges
8. `compute_continuous_curve()` - 5 edges
9. `save_segments()` - 5 edges
10. `apply_savgol_filter()` - 4 edges

## Surprising Connections (you probably didn't know these)
- `run_pipeline()` --calls--> `load_datasets()`  [EXTRACTED]
  main.py → data_validating.py
- `run_pipeline()` --calls--> `group_datasets_by_params()`  [EXTRACTED]
  main.py → data_validating.py
- `run_pipeline()` --calls--> `save_cleaned_individual()`  [EXTRACTED]
  main.py → data_validating.py
- `run_pipeline()` --calls--> `save_cleaned_grouped()`  [EXTRACTED]
  main.py → data_validating.py
- `run_pipeline()` --calls--> `apply_savgol_filter()`  [EXTRACTED]
  main.py → filtering.py

## Import Cycles
- None detected.

## Communities (8 total, 4 thin omitted)

### Community 0 - "Curve Spline & Plotting"
Cohesion: 0.38
Nodes (5): compute_continuous_curve(), graph_grouped(), graph_individual(), plot_raw_data(), show_plots()

### Community 1 - "Binned Peak Analysis (Standalone)"
Cohesion: 0.29
Nodes (3): extract_peaks_per_bin(), load_dataset_direct(), resolve_exact_columns()

### Community 2 - "Main Orchestrator & Pipeline"
Cohesion: 0.33
Nodes (4): main(), _prepare_output_dirs(), run_pipeline(), save_segments()

### Community 4 - "Data Loading & Validation"
Cohesion: 0.40
Nodes (3): load_datasets(), save_cleaned_grouped(), save_cleaned_individual()

## Knowledge Gaps
- **4 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `run_pipeline()` connect `Main Orchestrator & Pipeline` to `Curve Spline & Plotting`, `Main Orchestrator & Pipeline`, `Data Loading & Validation`, `Data Loading & Validation`, `Savitzky-Golay Filtering`?**
  _High betweenness centrality (0.142) - this node is a cross-community bridge._
- **Why does `save_segments()` connect `Main Orchestrator & Pipeline` to `Main Orchestrator & Pipeline`?**
  _High betweenness centrality (0.084) - this node is a cross-community bridge._
- **Why does `graph_individual()` connect `Curve Spline & Plotting` to `Main Orchestrator & Pipeline`, `Main Orchestrator & Pipeline`, `Data Loading & Validation`?**
  _High betweenness centrality (0.071) - this node is a cross-community bridge._