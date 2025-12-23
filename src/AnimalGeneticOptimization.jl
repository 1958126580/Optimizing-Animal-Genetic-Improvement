"""
    AnimalGeneticOptimization

A comprehensive Julia package for optimizing animal genetic improvement programs.

This package implements methodologies from "Optimizing Animal Genetic Improvement"
by JW Wilton, VM Quinton, and CD Quinton. It provides tools for:

- **Genetic Framework**: Core concepts for genetic optimization in production systems
- **Production Models**: Building genotypes into economic production models
- **Economic Evaluation**: Ranking and evaluating genotypes using profit functions
- **Selection Index**: Multi-trait selection with optimal index weights
- **Allele Flow**: Tracking genetic progress through populations over time
- **Linear Programming**: Optimizing management decisions for genotype comparisons
- **GPU Acceleration**: High-performance computing for large-scale genetic analyses

# Quick Start

```julia
using AnimalGeneticOptimization

# Define a simple breeding program
pop = Population(n_animals=1000, n_traits=3)
econ = EconomicWeights([10.0, -2.0, 5.0])  # Economic values per trait
index = SelectionIndex(pop, econ)

# Calculate selection response
response = predict_response(index, selection_intensity=1.4)
```

# Modules Overview

- `GeneticFramework`: Core genetic parameter structures and computations
- `ProductionSystems`: Production environment and biological modeling
- `EconomicEvaluation`: Profit functions and genotype ranking
- `SelectionIndex`: Multi-trait selection theory and index construction
- `AlleleFlow`: Gene flow tracking and long-term prediction
- `LinearProgramming`: Optimization of management decisions
- `GPUCompute`: GPU-accelerated computations using CUDA
- `ParallelCompute`: Multi-threaded parallel computations

# References

Wilton, JW, Quinton, VM, and Quinton, CD. "Optimizing Animal Genetic Improvement"
"""
module AnimalGeneticOptimization

# =============================================================================
# DEPENDENCIES
# =============================================================================

using LinearAlgebra
using Statistics
using Random
using SparseArrays
using Printf
using Distributions
using ForwardDiff
using Optim
using JuMP
using DataFrames
using CSV

# Conditional GPU support - gracefully handle systems without CUDA
const HAS_CUDA = try
    using CUDA
    CUDA.functional()
catch
    false
end

using ThreadsX
using KernelAbstractions

# =============================================================================
# MODULE EXPORTS
# =============================================================================

# Core Types
export GeneticParameters, Population, Animal, Trait, TraitSet
export EconomicWeights, ProfitFunction, ProductionSystem
export SelectionIndex, SelectionResponse, SelectionStrategy
export AlleleFrequency, GeneFlow, GenerationRecord
export BreedingProgram, HerdDynamics, MatingSystem

# Genetic Framework Functions
export heritability, genetic_correlation, phenotypic_correlation
export breeding_value, estimated_breeding_value, accuracy
export genetic_variance, additive_variance, dominance_variance
export inbreeding_coefficient, effective_population_size

# Production System Functions
export profit_function, linear_profit, nonlinear_profit
export marginal_economic_value, economic_weights
export production_cost, revenue, net_profit

# Selection Index Functions
export construct_index, selection_index_weights
export predict_response, response_to_selection
export correlated_response, aggregate_response
export optimal_contribution, optimal_mating

# Allele Flow Functions
export gene_frequency, allele_flow_matrix
export predict_genetic_trend, long_term_response
export discounted_genetic_gain, cumulative_response

# Linear Programming Functions
export optimize_genotypes, optimize_management
export constraint_matrix, objective_function
export solve_lp, sensitivity_analysis

# Economic Evaluation Functions
export rank_genotypes, aggregate_genotype
export economic_merit, relative_economic_value
export profit_difference, break_even_analysis

# GPU and Parallel Functions
export gpu_selection_index, gpu_blup
export parallel_breeding_values, parallel_genetic_evaluation

# Utility Functions
export simulate_population, generate_pedigree
export crossvalidate, bootstrap_variance
export summary_statistics, genetic_trend_plot

# =============================================================================
# INCLUDE SUBMODULES
# =============================================================================

include("types.jl")
include("genetic_framework.jl")
include("production_systems.jl")
include("economic_evaluation.jl")
include("selection_index.jl")
include("allele_flow.jl")
include("linear_programming.jl")
include("gpu_compute.jl")
include("parallel_compute.jl")
include("utils.jl")
include("visualization.jl")

# =============================================================================
# PACKAGE INITIALIZATION
# =============================================================================

function __init__()
    # Check for GPU availability and print status
    if HAS_CUDA
        @info "CUDA GPU acceleration available: $(CUDA.name(CUDA.device()))"
    else
        @info "Running in CPU-only mode (CUDA not available)"
    end

    # Set default number of threads
    n_threads = Threads.nthreads()
    @info "Using $n_threads CPU threads for parallel computation"
end

end # module
