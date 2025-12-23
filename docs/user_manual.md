# AnimalGeneticOptimization.jl - User Manual

## Table of Contents

1. [Introduction](#introduction)
2. [Installation](#installation)
3. [Quick Start Tutorial](#quick-start-tutorial)
4. [Core Concepts](#core-concepts)
5. [Module Reference](#module-reference)
6. [Advanced Topics](#advanced-topics)
7. [Best Practices](#best-practices)
8. [Troubleshooting](#troubleshooting)
9. [Glossary](#glossary)

---

## 1. Introduction

**AnimalGeneticOptimization.jl** is a comprehensive Julia package for designing, analyzing, and optimizing animal genetic improvement programs. Based on the textbook "Optimizing Animal Genetic Improvement" by JW Wilton, VM Quinton, and CD Quinton, this package provides tools for:

- Multi-trait selection index construction
- Economic evaluation of genotypes
- Long-term genetic prediction
- Optimal contribution selection
- Resource allocation optimization
- GPU-accelerated computations

### Target Users

- Animal geneticists and breeding program managers
- Researchers in quantitative genetics
- Students learning selection theory
- Agricultural consultants

### Prerequisites

- Basic understanding of quantitative genetics
- Familiarity with Julia programming
- Knowledge of matrix algebra (helpful but not required)

---

## 2. Installation

### System Requirements

- Julia 1.9 or later
- 4+ GB RAM (8+ GB recommended for large populations)
- Optional: NVIDIA GPU with CUDA support

### Installing the Package

```julia
# From the Julia package manager
using Pkg
Pkg.add(url="https://github.com/yourusername/Optimizing-Animal-Genetic-Improvement")

# Or in REPL package mode (press ])
] add https://github.com/yourusername/Optimizing-Animal-Genetic-Improvement
```

### Verifying Installation

```julia
using AnimalGeneticOptimization

# Check package loaded correctly
println("Package version: ", pkgversion(AnimalGeneticOptimization))

# Verify GPU availability (optional)
println("GPU available: ", gpu_available())

# Check parallel computing
println("CPU threads: ", Threads.nthreads())
```

### Enabling GPU Support

Install CUDA.jl for GPU acceleration:

```julia
using Pkg
Pkg.add("CUDA")
```

### Enabling Parallel Computing

Start Julia with multiple threads:

```bash
julia -t 8  # Use 8 threads
```

Or set the environment variable:

```bash
export JULIA_NUM_THREADS=8
```

---

## 3. Quick Start Tutorial

### Tutorial 1: Simple Selection Index

This tutorial walks through constructing a basic two-trait selection index.

```julia
using AnimalGeneticOptimization

# Step 1: Define genetic parameters
# Genetic covariance matrix (2×2)
G = [100.0  20.0;   # Trait 1 variance, covariance
      20.0  64.0]   # Covariance, Trait 2 variance

# Phenotypic covariance matrix
P = [400.0  60.0;
      60.0 160.0]

# Step 2: Define economic weights
# Economic value per unit change in each trait
a = [10.0, 5.0]  # $10 per unit of Trait 1, $5 per unit of Trait 2

# Step 3: Construct selection index
index = SelectionIndex(G, P, a)

# Step 4: Examine results
println("Index weights: ", index.b)
println("Accuracy: ", index.accuracy)
println("Expected response: ", index.response)
```

### Tutorial 2: Genomic Evaluation

```julia
using AnimalGeneticOptimization

# Generate example genomic data
genotypes = rand(0:2, 1000, 50000)  # 1000 animals, 50K SNPs

# Compute genomic relationship matrix
G_mat = genomic_relationship_matrix(genotypes; method=:vanraden1)

# Or use GPU if available
if gpu_available()
    G_mat = gpu_genomic_relationship(genotypes)
end

println("G matrix size: ", size(G_mat))
println("Average relationship: ", mean(G_mat))
```

### Tutorial 3: Economic Analysis

```julia
using AnimalGeneticOptimization

# Define cash flows (initial investment + annual returns)
cash_flows = [-100000.0]  # Year 0: Investment

# Add annual genetic gains (increasing each year)
annual_gain = 5000.0  # $ per year from genetics
for year in 1:10
    push!(cash_flows, annual_gain * year)
end

# Calculate financial metrics
npv = net_present_value(cash_flows, 0.08)  # 8% discount rate
irr = internal_rate_of_return(cash_flows)

println("NPV: \$", round(npv, digits=2))
println("IRR: ", round(100*irr, digits=1), "%")
```

---

## 4. Core Concepts

### 4.1 Genetic Parameters

**Heritability (h²)**: Proportion of phenotypic variance due to additive genetics.

```julia
h² = σ²_A / σ²_P
```

**Genetic Variance (σ²_A)**: Variance due to additive genetic effects.

**Phenotypic Variance (σ²_P)**: Total observed variance.

**Genetic Correlation (r_g)**: Correlation between genetic values of two traits.

### 4.2 Selection Index Theory

The selection index (I) predicts the aggregate genotype (H) from phenotypic observations:

```
I = b₁y₁ + b₂y₂ + ... + bₙyₙ
```

Optimal weights are found by:

```
b = P⁻¹Ga
```

Where:
- P: Phenotypic covariance matrix
- G: Genetic covariance matrix
- a: Economic weights

### 4.3 Response to Selection

Expected response per generation:

```
ΔG = i × r_IH × σ_A
```

Where:
- i: Selection intensity
- r_IH: Correlation between index and aggregate genotype
- σ_A: Genetic standard deviation

### 4.4 Economic Weights

Economic weights represent the change in profit per unit change in trait:

```
a_i = ∂Profit/∂Trait_i
```

For linear profit functions, these are constants. For non-linear functions, they vary with trait values.

---

## 5. Module Reference

### 5.1 Types Module

#### Trait

```julia
Trait(;
    name::String,
    unit::String = "",
    heritability::Float64,
    phenotypic_variance::Float64,
    phenotypic_mean::Float64 = 0.0,
    economic_weight::Float64 = 0.0,
    direction::Int = 1
)
```

#### EconomicWeights

```julia
EconomicWeights(
    values::Vector{Float64};
    trait_names::Vector{String} = String[],
    currency::String = "USD"
)
```

#### SelectionIndex

```julia
SelectionIndex(
    G::Matrix{Float64},
    P::Matrix{Float64},
    a::Vector{Float64};
    selection_intensity::Float64 = 1.4
)
```

### 5.2 Genetic Framework

#### Key Functions

| Function | Description |
|----------|-------------|
| `heritability(σ²_A, σ²_P)` | Calculate heritability |
| `genetic_correlation(G, i, j)` | Genetic correlation between traits |
| `breeding_value(pheno, h², μ)` | Simple EBV from phenotype |
| `numerator_relationship_matrix(ped)` | Pedigree-based A matrix |
| `genomic_relationship_matrix(geno)` | Genomic G matrix |
| `effective_population_size(Nm, Nf)` | Compute Ne |
| `inbreeding_coefficient(A, i)` | Individual inbreeding |

### 5.3 Selection Index

| Function | Description |
|----------|-------------|
| `selection_index_weights(P, G, a)` | Calculate optimal b weights |
| `index_accuracy(b, P, G, a)` | Calculate r_IH |
| `predict_genetic_response(b, G, P, i)` | Expected response per trait |
| `restricted_index(P, G, a, restrict)` | Index with constrained traits |
| `desired_gains_index(P, G, gains)` | Index targeting specific gains |
| `optimal_contribution(EBV, A, ΔF, n)` | Maximize gain with inbreeding constraint |

### 5.4 Economic Evaluation

| Function | Description |
|----------|-------------|
| `derive_economic_weights(f, base)` | Get weights from profit function |
| `linear_profit_function(traits, weights)` | Linear profit calculation |
| `aggregate_genotype(ebv, weights)` | Calculate breeding objective |
| `breeding_objective_variance(weights, G)` | Variance of H |
| `rank_genotypes(EBV, weights)` | Rank animals by merit |

### 5.5 Production Systems

| Function | Description |
|----------|-------------|
| `growth_curve(t, A, B, k; model)` | Body weight prediction |
| `feed_intake(BW, ADG)` | Predict feed consumption |
| `net_present_value(CF, r)` | NPV calculation |
| `internal_rate_of_return(CF)` | IRR calculation |
| `break_even_quantity(FC, P, VC)` | Break-even analysis |

### 5.6 Allele Flow

| Function | Description |
|----------|-------------|
| `four_path_gene_flow(i, L, r, σ)` | Four-path selection model |
| `long_term_response(P, init, Δg, n)` | Multi-generation prediction |
| `discounted_genetic_gain(ΔG, r, lag, T)` | Present value of genetics |
| `allele_frequency_change(p, s)` | Selection effect on frequency |

### 5.7 Linear Programming

| Function | Description |
|----------|-------------|
| `solve_linear_program(c, A, b)` | General LP solver |
| `optimize_genotype_choice(...)` | Optimal breed mix |
| `optimize_age_structure(...)` | Optimal herd composition |
| `sensitivity_analysis(c, A, b, x)` | Shadow prices and ranges |

---

## 6. Advanced Topics

### 6.1 Custom Profit Functions

```julia
using AnimalGeneticOptimization
using ForwardDiff

# Define custom non-linear profit function
function my_profit(traits)
    growth, feed_eff, quality = traits

    # Revenue with diminishing returns
    revenue = 500 * growth - 0.5 * growth^2

    # Feed costs
    feed_cost = 200 / feed_eff

    # Quality premium
    premium = quality > 0.5 ? 50 * quality : 0

    return revenue - feed_cost + premium
end

# Derive economic weights at base trait values
base = [10.0, 0.8, 0.6]
weights = derive_economic_weights(my_profit, base)
```

### 6.2 Multi-Breed Optimization

```julia
# Optimize breed composition for commercial herd
breeds = ["Angus", "Hereford", "Charolais", "Simmental"]
profits = [450.0, 420.0, 480.0, 460.0]

resources = [
    1.0 1.0 1.0 1.0;      # Space
    2.5 2.3 2.8 2.6;      # Feed
    8.0 7.0 10.0 9.0      # Labor
]

limits = [500.0, 1250.0, 4000.0]

result = optimize_genotype_choice(breeds, profits, resources, limits)
```

### 6.3 Genomic Selection Implementation

```julia
# Full genomic evaluation workflow

# 1. Load genotype data
geno = load_genotypes("genotypes.csv")

# 2. Compute G matrix (use GPU if available)
G_genomic = if gpu_available()
    gpu_genomic_relationship(geno)
else
    parallel_genomic_relationship(geno)
end

# 3. Perform GBLUP
result = genomic_blup(y, X, G_genomic, σ²_g, σ²_e)

# 4. Select top animals
selected = truncation_selection(result.gebv, n_select)
```

### 6.4 Crossbreeding Gene Flow

```julia
# Terminal crossbreeding analysis
# Purebred A × Purebred B → Commercial F1

purebred_freq_A = 0.7  # Favorable allele frequency in breed A
purebred_freq_B = 0.3  # Favorable allele frequency in breed B

# F1 always has average of parental frequencies
f1_freq = terminal_crossbreeding_flow(0.5, 0.5, purebred_freq_A, purebred_freq_B, 10)
```

---

## 7. Best Practices

### 7.1 Data Preparation

1. **Validate pedigrees before analysis**:
   ```julia
   validation = validate_pedigree(ped)
   if !validation.valid
       println("Errors: ", validation.errors)
   end
   ```

2. **Check genetic parameters are biologically reasonable**:
   ```julia
   if !validate_genetic_parameters(G, P)
       G = bending(G)  # Make positive definite
   end
   ```

3. **Standardize phenotypes before index calculations**

### 7.2 Performance Optimization

1. **Use parallel computing for large populations**:
   ```julia
   # Start Julia with: julia -t 8
   G = parallel_genomic_relationship(genotypes)
   ```

2. **Use GPU for genomic matrices**:
   ```julia
   if gpu_available() && size(geno, 1) > 10000
       G = gpu_genomic_relationship(geno)
   end
   ```

3. **Use sparse matrices for large pedigrees**:
   ```julia
   A_inv = inverse_numerator_relationship(pedigree)  # Returns sparse
   ```

### 7.3 Reproducibility

1. **Set random seeds**:
   ```julia
   using Random
   Random.seed!(42)
   ```

2. **Document genetic parameters**:
   ```julia
   params = GeneticParameters(G, P)
   save_results(DataFrame(trait = names, h2 = params.h2), "parameters.csv")
   ```

---

## 8. Troubleshooting

### Common Issues

#### "Matrix is not positive definite"

**Cause**: Estimated covariance matrix has numerical issues or sampling error.

**Solution**:
```julia
G_fixed = bending(G; min_eigenvalue=0.001)
# or
G_fixed = nearest_positive_definite(G)
```

#### "Out of GPU memory"

**Cause**: Genomic matrix too large for GPU.

**Solution**:
```julia
# Use batched computation
G = gpu_genomic_relationship_batched(genotypes; batch_size=5000)
```

#### "Singular matrix in LP"

**Cause**: Redundant or conflicting constraints.

**Solution**: Check constraint matrix for linear dependencies.

---

## 9. Glossary

| Term | Definition |
|------|------------|
| **EBV** | Estimated Breeding Value |
| **GEBV** | Genomic Estimated Breeding Value |
| **BLUP** | Best Linear Unbiased Prediction |
| **h²** | Heritability (narrow-sense) |
| **G matrix** | Genetic covariance matrix (also: genomic relationship matrix) |
| **P matrix** | Phenotypic covariance matrix |
| **A matrix** | Numerator relationship matrix |
| **r_IH** | Accuracy - correlation between index and breeding objective |
| **Ne** | Effective population size |
| **ΔF** | Rate of inbreeding |
| **Selection intensity (i)** | Standardized selection differential |
| **Generation interval (L)** | Average age of parents when offspring born |

---

## Appendix: Mathematical Notation

| Symbol | Meaning |
|--------|---------|
| σ²_A | Additive genetic variance |
| σ²_P | Phenotypic variance |
| σ²_E | Environmental variance |
| r_g | Genetic correlation |
| r_p | Phenotypic correlation |
| b | Index weights vector |
| a | Economic weights vector |
| P | Phenotypic covariance matrix |
| G | Genetic covariance matrix |
| A | Numerator relationship matrix |
| I | Selection index value |
| H | Aggregate genotype (breeding objective) |

---

*Last updated: December 2024*
*AnimalGeneticOptimization.jl v1.0.0*
