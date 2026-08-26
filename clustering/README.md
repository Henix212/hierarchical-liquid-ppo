# clustering/

Financially motivated partition of the crypto universe on the **train window only**.

## Method

1. Pairwise correlation on training log returns  
2. López de Prado distance \(d = \sqrt{0.5\,(1 - \rho)}\)  
3. Hierarchical linkage + HRP-style recursive midpoint bisection  
4. Choose \(K\) by silhouette (minimum cluster size enforced)  
5. Stablecoins excluded from HRP — each risk-cluster LNN keeps a synthetic cash leg; PPO uses a separate LNN-stables safe sleeve (not an HRP cluster)

Config: `clustering/config.yaml`.

## Run

```bash
PYTHONPATH=. python -m clustering.run_clustering
```

## Outputs

| Path | Content |
|------|---------|
| `results/clusters.json` | Cluster membership (source of truth for the pipeline) |
| `results/diagnostics/` | Silhouette, ARI stability, coherence, dendrogram, rationale |
| `data/` | Train-window panels used for clustering diagnostics |
