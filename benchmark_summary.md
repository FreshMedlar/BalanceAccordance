# Reservoir Computing Benchmark Suite — Ablation Summary

- Reservoir Size: N = 300
- Data Length: T = 4000
- Seed: 42

| Architecture / Ablation               | MC Score (N) | NARMA-10 (NRMSE) | NARMA-30 (NRMSE) | MG-17 1-Step (NRMSE) | MG-17 Auto VPT | Lorenz 1-Step (NRMSE) | Lorenz Auto VPT |
|---------------------------------------|--------------|------------------|------------------|----------------------|----------------|-----------------------|-----------------|
| Baseline Fixed ESN                    | 41.70        | 0.4291           | 0.6998           | 0.001540             | 229 steps      | 0.000477              | 77 steps        |
| Reservoir + Local Plasticity          | 47.66        | 0.3721           | 0.5728           | 0.001242             | 290 steps      | 0.000305              | 80 steps        |
| Reservoir + Plasticity + Dopamine     | 47.71        | 0.3763           | 0.5731           | 0.001243             | 290 steps      | 0.000477              | 77 steps        |
| Reservoir + Full Suite (Rewiring)     | 47.47        | 0.3574           | 0.5821           | 0.003146             | 24 steps       | 0.000477              | 77 steps        |
| Heterogeneous Timescales Reservoir    | 36.01        | 0.3704           | 0.5831           | 0.002599             | 72 steps       | 0.000377              | 77 steps        |
| Hierarchical DeepESN (Skip-Connected) | 23.79        | 0.3810           | 0.6666           | 0.001619             | 274 steps      | 0.000551              | 76 steps        |
| Frontier Neuromodulated Reservoir     | 16.62        | 17.7095          | 0.6572           | 0.001616             | 64 steps       | 0.000090              | 80 steps        |
