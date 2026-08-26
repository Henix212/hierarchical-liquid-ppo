# Project documentation


| Document                                           | Description                                 |
| -------------------------------------------------- | ------------------------------------------- |
| [../README.md](../README.md)                       | Project overview, architecture, quick start |
| [../data/README.md](../data/README.md)             | Market data format and placement            |
| [../CITATION.cff](../CITATION.cff)                 | Citation metadata                           |
| [../pipeline/README.md](../pipeline/README.md)     | Walk-forward & model variants               |
| [../clustering/README.md](../clustering/README.md) | Clustering stage                            |
| [../shared/README.md](../shared/README.md)         | Shared config & utilities                   |
| [../comparison/README.md](../comparison/README.md) | Benchmarks & metrics                        |




## Reproducibility checklist

1. Pin an environment with `requirements.txt` (record `torch` / CUDA build if relevant).
2. Place cleaned parquet panels under `data/processed/` as described in `data/README.md`.
3. Do not alter `shared/config.yaml` splits without documenting the change.
4. Run `python -m clustering.run_clustering` then `python -m pipeline.run_walk_forward`.
5. Produce tables/plots with `python -m comparison.compare_models`.
6. Open `main.ipynb` for a narrative walkthrough of saved artifacts.
7. Cite the software via `CITATION.cff` / the BibTeX block in the root README.

