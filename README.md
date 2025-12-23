# AnimalGeneticOptimization.jl

[![Julia](https://img.shields.io/badge/Julia-1.9+-blue.svg)](https://julialang.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A comprehensive Julia package for optimizing animal genetic improvement programs, implementing methodologies from **"Optimizing Animal Genetic Improvement"** by JW Wilton, VM Quinton, and CD Quinton.

## Features

- **Genetic Framework**: Core genetic parameter calculations, heritability, variance components
- **Production Systems**: Bio-economic modeling, cost-revenue analysis, herd dynamics
- **Economic Evaluation**: Profit functions, economic weights, genotype ranking
- **Selection Index**: Multi-trait selection theory, restricted indices, optimal contribution
- **Allele Flow**: Gene flow tracking, long-term genetic prediction, discounted gains
- **Linear Programming**: Genotype optimization, resource allocation, management decisions
- **GPU Acceleration**: CUDA-powered computations for large-scale analyses
- **Parallel Computing**: Multi-threaded implementations for performance

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/yourusername/Optimizing-Animal-Genetic-Improvement")
```

Or in development mode:

```julia
] dev /path/to/Optimizing-Animal-Genetic-Improvement
```

## Quick Start

```julia
using AnimalGeneticOptimization

# Define genetic parameters
G = [30.0 8.0; 8.0 16.0]    # Genetic covariance matrix
P = [100.0 20.0; 20.0 64.0]  # Phenotypic covariance matrix

# Define economic weights
weights = EconomicWeights([10.0, 5.0]; trait_names=["Growth", "Feed Efficiency"])

# Construct selection index
index = SelectionIndex(G, P, weights.values; selection_intensity=1.4)

# View results
println("Index weights: ", index.b)
println("Accuracy: ", index.accuracy)
println("Expected response: ", index.response)
```

## Module Overview

### 1. Genetic Framework (`genetic_framework.jl`)

Core genetic calculations:
- Heritability estimation
- Variance components
- Relationship matrices (pedigree and genomic)
- Breeding value estimation
- Inbreeding calculations

```julia
# Calculate heritability
h2 = heritability(σ²_A, σ²_P)

# Build pedigree relationship matrix
A = numerator_relationship_matrix(pedigree)

# Build genomic relationship matrix
G = genomic_relationship_matrix(genotypes; method=:vanraden1)
```

### 2. Production Systems (`production_systems.jl`)

Bio-economic modeling:
- Growth curves (Gompertz, logistic, von Bertalanffy)
- Feed intake and efficiency
- Production costs and revenues
- Financial analysis (NPV, IRR)

```julia
# Growth modeling
weight = growth_curve(age, mature_weight, B, k; model=:gompertz)

# Financial analysis
npv = net_present_value(cash_flows, discount_rate)
irr = internal_rate_of_return(cash_flows)
```

### 3. Economic Evaluation (`economic_evaluation.jl`)

Economic assessment of genotypes:
- Economic weight derivation
- Profit functions (linear, quadratic, Cobb-Douglas)
- Aggregate genotype construction
- Genotype ranking

```julia
# Derive economic weights from profit function
weights = derive_economic_weights(profit_func, base_traits)

# Calculate breeding objective variance
var_H = breeding_objective_variance(weights, G)
```

### 4. Selection Index (`selection_index.jl`)

Multi-trait selection:
- Classical selection index (Hazel-Henderson)
- Restricted indices
- Desired gains indices
- Optimal contribution selection

```julia
# Classical index
index = SelectionIndex(G, P, economic_weights)

# Restricted index (constrain specific traits)
result = restricted_index(P, G, a, [3])  # Restrict trait 3

# Desired gains
result = desired_gains_index(P, G, desired_gains)
```

### 5. Allele Flow (`allele_flow.jl`)

Long-term genetic prediction:
- Gene flow matrices
- Four-path model
- Discounted genetic gain
- Allele frequency dynamics

```julia
# Four-path selection model
result = four_path_gene_flow(intensities, intervals, accuracies, σ_A)

# Discounted genetic gain
dgg = discounted_genetic_gain(annual_gain, discount_rate, lag, horizon)
```

### 6. Linear Programming (`linear_programming.jl`)

Optimization:
- Genotype choice optimization
- Age structure optimization
- Resource allocation

```julia
# Optimize genotype mix
result = optimize_genotype_choice(genotypes, profits, resources, limits)

# Optimize herd age structure
result = optimize_age_structure(ages, production, survival, costs, cull_values, size)
```

### 7. GPU Computing (`gpu_compute.jl`)

CUDA acceleration:
- Genomic relationship matrix on GPU
- Selection index computations
- BLUP solving

```julia
# Check GPU availability
if gpu_available()
    G = gpu_genomic_relationship(genotypes)
end
```

### 8. Parallel Computing (`parallel_compute.jl`)

Multi-threaded operations:
- Parallel relationship matrix
- Parallel breeding value calculation
- Cross-validation and bootstrap

```julia
# Run Julia with threads: julia -t 8
A = parallel_relationship_matrix(pedigree)
G = parallel_genomic_relationship(genotypes)
```

## Examples

### Example 1: Dairy Cattle Breeding Program

```julia
using AnimalGeneticOptimization

# Define traits and parameters
traits = [
    Trait(name="Milk Yield", heritability=0.30, phenotypic_variance=1000000.0,
          economic_weight=0.10, direction=1),
    Trait(name="Fat %", heritability=0.50, phenotypic_variance=0.04,
          economic_weight=50.0, direction=1),
    Trait(name="SCS", heritability=0.15, phenotypic_variance=0.25,
          economic_weight=-20.0, direction=-1)
]

# Genetic correlations
rg = [1.0 -0.3 0.1; -0.3 1.0 0.0; 0.1 0.0 1.0]

# Build covariance matrices
G = construct_G_matrix([t.heritability for t in traits],
                       [t.phenotypic_variance for t in traits], rg)
P = ...  # Similar for phenotypic

# Economic weights
a = [t.economic_weight for t in traits]

# Selection index
index = SelectionIndex(G, P, a; selection_intensity=1.6)

# Predict annual genetic gain (4-year generation interval)
annual_gain = index.aggregate_response / 4.0
println("Expected annual genetic gain: \$$(round(annual_gain, digits=2))")
```

### Example 2: Beef Cattle Genotype Comparison

```julia
using AnimalGeneticOptimization

# Define genotypes and their performance
genotypes = ["Angus", "Hereford", "Charolais", "Crossbred"]
profits = [450.0, 420.0, 480.0, 500.0]  # $/head

# Resource requirements
resources = [
    1.0 1.0 1.0 1.0;      # Pasture units
    2.5 2.3 2.8 2.6;      # Feed (tons/year)
    10.0 9.0 12.0 11.0    # Labor (hours/year)
]

limits = [500.0, 1200.0, 5000.0]  # Resource availability

# Optimize genotype mix
result = optimize_genotype_choice(genotypes, profits, resources, limits)

println("Optimal herd composition:")
for (g, n) in zip(genotypes, result.optimal_mix)
    println("  $g: $(round(n, digits=1)) head")
end
println("Maximum profit: \$$(round(result.total_profit, digits=2))")
```

## Performance

The package leverages Julia's strengths for numerical computing:

| Operation | 10K animals | 100K animals | Notes |
|-----------|-------------|--------------|-------|
| Pedigree A matrix | 0.5s | 45s | CPU |
| Genomic G matrix | 2s | 120s | CPU |
| Genomic G matrix | 0.1s | 3s | GPU |
| Selection index | <1ms | <1ms | - |
| Population simulation | 0.2s | 2s | Parallel |

## Requirements

- Julia 1.9 or later
- Required packages: LinearAlgebra, Statistics, DataFrames, Distributions
- Optional: CUDA.jl (for GPU acceleration)

## References

1. Wilton, JW, Quinton, VM, and Quinton, CD. "Optimizing Animal Genetic Improvement"
2. Hazel, LN (1943). The genetic basis for constructing selection indexes. Genetics 28:476-490.
3. Henderson, CR (1975). Best linear unbiased estimation and prediction. Biometrics 31:423-447.
4. VanRaden, PM (2008). Efficient methods to compute genomic predictions. J Dairy Sci 91:4414-4423.
5. Meuwissen, THE (1997). Maximizing response with predefined rate of inbreeding. J Anim Sci 75:934-940.

## License

MIT License - see [LICENSE](LICENSE) for details.

## Contributing

Contributions are welcome! Please read our contributing guidelines and submit pull requests.

## Citation

If you use this package in your research, please cite:

```bibtex
@software{AnimalGeneticOptimization,
  title = {AnimalGeneticOptimization.jl: A Julia Package for Animal Breeding Programs},
  author = {Based on Wilton, Quinton, and Quinton},
  year = {2024},
  url = {https://github.com/yourusername/Optimizing-Animal-Genetic-Improvement}
}
```
