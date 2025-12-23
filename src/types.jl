# =============================================================================
# CORE TYPE DEFINITIONS FOR ANIMAL GENETIC OPTIMIZATION
# =============================================================================
#
# This module defines the fundamental data structures used throughout the package.
# Types are designed for:
#   - Type safety and clear semantics
#   - Efficient memory layout for numerical computations
#   - Compatibility with GPU arrays and parallel processing
#   - Extensibility for custom breeding programs
#
# Reference: Chapters 1-2 of "Optimizing Animal Genetic Improvement"
# =============================================================================

# =============================================================================
# ABSTRACT TYPE HIERARCHY
# =============================================================================

"""
    AbstractGeneticEntity

Root abstract type for all genetic entities in the system.
Provides a common interface for animals, populations, and breeding groups.
"""
abstract type AbstractGeneticEntity end

"""
    AbstractSelectionMethod

Abstract type for selection methodologies.
Subtypes implement different selection strategies (index, genomic, etc.).
"""
abstract type AbstractSelectionMethod end

"""
    AbstractProfitFunction

Abstract type for profit function representations.
Allows both linear and non-linear profit models.
"""
abstract type AbstractProfitFunction end

"""
    AbstractMatingSystem

Abstract type for mating system designs.
Covers random mating, assortative mating, and optimal contribution methods.
"""
abstract type AbstractMatingSystem end

# =============================================================================
# TRAIT DEFINITIONS
# =============================================================================

"""
    Trait

Represents a single measurable trait in a breeding program.

# Fields
- `name::String`: Human-readable trait identifier
- `unit::String`: Measurement unit (e.g., "kg", "days", "%")
- `heritability::Float64`: Narrow-sense heritability (h²), range [0, 1]
- `phenotypic_variance::Float64`: Total phenotypic variance (σ²_P)
- `phenotypic_mean::Float64`: Population mean for the trait
- `economic_weight::Float64`: Economic value per unit change
- `direction::Int`: Selection direction (+1 for increase, -1 for decrease)

# Example
```julia
# Define a growth rate trait with moderate heritability
growth = Trait(
    name = "Average Daily Gain",
    unit = "kg/day",
    heritability = 0.35,
    phenotypic_variance = 0.04,
    phenotypic_mean = 1.2,
    economic_weight = 25.0,
    direction = 1
)
```

# Notes
Genetic variance is computed as: σ²_A = h² × σ²_P
"""
struct Trait
    name::String
    unit::String
    heritability::Float64
    phenotypic_variance::Float64
    phenotypic_mean::Float64
    economic_weight::Float64
    direction::Int

    # Inner constructor with validation
    function Trait(name, unit, heritability, phenotypic_variance, phenotypic_mean,
                   economic_weight, direction)
        @assert 0.0 ≤ heritability ≤ 1.0 "Heritability must be in [0, 1]"
        @assert phenotypic_variance ≥ 0.0 "Phenotypic variance must be non-negative"
        @assert direction ∈ [-1, 1] "Direction must be +1 or -1"
        new(name, unit, heritability, phenotypic_variance, phenotypic_mean,
            economic_weight, direction)
    end
end

# Convenience constructor with keyword arguments
function Trait(; name::String, unit::String = "", heritability::Float64,
               phenotypic_variance::Float64, phenotypic_mean::Float64 = 0.0,
               economic_weight::Float64 = 0.0, direction::Int = 1)
    Trait(name, unit, heritability, phenotypic_variance, phenotypic_mean,
          economic_weight, direction)
end

"""
    genetic_variance(trait::Trait) -> Float64

Compute the additive genetic variance for a trait.
Formula: σ²_A = h² × σ²_P
"""
genetic_variance(trait::Trait) = trait.heritability * trait.phenotypic_variance

"""
    genetic_sd(trait::Trait) -> Float64

Compute the additive genetic standard deviation for a trait.
"""
genetic_sd(trait::Trait) = sqrt(genetic_variance(trait))

# =============================================================================
# TRAIT SET (MULTIPLE TRAITS)
# =============================================================================

"""
    TraitSet

A collection of traits with their genetic and phenotypic covariance structures.

# Fields
- `traits::Vector{Trait}`: Vector of individual trait definitions
- `genetic_correlations::Matrix{Float64}`: Genetic correlation matrix (symmetric)
- `phenotypic_correlations::Matrix{Float64}`: Phenotypic correlation matrix (symmetric)

# Properties
The covariance matrices are derived from correlations and trait variances:
- G (genetic covariance matrix): G[i,j] = r_G[i,j] × σ_A[i] × σ_A[j]
- P (phenotypic covariance matrix): P[i,j] = r_P[i,j] × σ_P[i] × σ_P[j]

# Example
```julia
# Define a two-trait breeding objective
trait1 = Trait(name="Growth", heritability=0.3, phenotypic_variance=100.0)
trait2 = Trait(name="Feed Efficiency", heritability=0.25, phenotypic_variance=0.04)

trait_set = TraitSet(
    traits = [trait1, trait2],
    genetic_correlations = [1.0 -0.3; -0.3 1.0],
    phenotypic_correlations = [1.0 -0.2; -0.2 1.0]
)
```
"""
struct TraitSet
    traits::Vector{Trait}
    genetic_correlations::Matrix{Float64}
    phenotypic_correlations::Matrix{Float64}

    function TraitSet(traits, genetic_correlations, phenotypic_correlations)
        n = length(traits)
        @assert size(genetic_correlations) == (n, n) "Genetic correlation matrix dimension mismatch"
        @assert size(phenotypic_correlations) == (n, n) "Phenotypic correlation matrix dimension mismatch"
        @assert issymmetric(genetic_correlations) "Genetic correlations must be symmetric"
        @assert issymmetric(phenotypic_correlations) "Phenotypic correlations must be symmetric"
        @assert all(diag(genetic_correlations) .≈ 1.0) "Diagonal of correlation matrix must be 1"
        @assert all(diag(phenotypic_correlations) .≈ 1.0) "Diagonal of correlation matrix must be 1"
        new(traits, genetic_correlations, phenotypic_correlations)
    end
end

"""
    n_traits(ts::TraitSet) -> Int

Return the number of traits in the trait set.
"""
n_traits(ts::TraitSet) = length(ts.traits)

"""
    genetic_covariance_matrix(ts::TraitSet) -> Matrix{Float64}

Compute the additive genetic covariance matrix (G matrix).
G[i,j] = r_G[i,j] × σ_A[i] × σ_A[j]
"""
function genetic_covariance_matrix(ts::TraitSet)
    n = n_traits(ts)
    G = zeros(n, n)
    σ_A = [genetic_sd(t) for t in ts.traits]
    for i in 1:n, j in 1:n
        G[i, j] = ts.genetic_correlations[i, j] * σ_A[i] * σ_A[j]
    end
    return G
end

"""
    phenotypic_covariance_matrix(ts::TraitSet) -> Matrix{Float64}

Compute the phenotypic covariance matrix (P matrix).
P[i,j] = r_P[i,j] × σ_P[i] × σ_P[j]
"""
function phenotypic_covariance_matrix(ts::TraitSet)
    n = n_traits(ts)
    P = zeros(n, n)
    σ_P = [sqrt(t.phenotypic_variance) for t in ts.traits]
    for i in 1:n, j in 1:n
        P[i, j] = ts.phenotypic_correlations[i, j] * σ_P[i] * σ_P[j]
    end
    return P
end

# =============================================================================
# INDIVIDUAL ANIMAL
# =============================================================================

"""
    Animal <: AbstractGeneticEntity

Represents an individual animal in the breeding program.

# Fields
- `id::Int`: Unique animal identifier
- `sire_id::Union{Int, Nothing}`: Sire identifier (nothing if unknown)
- `dam_id::Union{Int, Nothing}`: Dam identifier (nothing if unknown)
- `sex::Symbol`: Animal sex (:male or :female)
- `birth_year::Int`: Year of birth
- `true_breeding_values::Vector{Float64}`: True breeding values (TBV) for each trait
- `phenotypes::Vector{Float64}`: Observed phenotypic values
- `ebv::Vector{Float64}`: Estimated breeding values (EBV)
- `ebv_accuracy::Vector{Float64}`: Accuracy of EBV estimates
- `inbreeding::Float64`: Individual inbreeding coefficient (F)
- `generation::Int`: Generation number in the breeding program

# Notes
- TBV represents the true additive genetic merit (usually unknown in practice)
- EBV is the statistical estimate of breeding value from data
- Accuracy = correlation between TBV and EBV
"""
mutable struct Animal <: AbstractGeneticEntity
    id::Int
    sire_id::Union{Int, Nothing}
    dam_id::Union{Int, Nothing}
    sex::Symbol
    birth_year::Int
    true_breeding_values::Vector{Float64}
    phenotypes::Vector{Float64}
    ebv::Vector{Float64}
    ebv_accuracy::Vector{Float64}
    inbreeding::Float64
    generation::Int
end

# Default constructor
function Animal(id::Int; sex::Symbol = :unknown, birth_year::Int = 0,
                n_traits::Int = 1, generation::Int = 0)
    Animal(
        id,
        nothing,  # sire_id
        nothing,  # dam_id
        sex,
        birth_year,
        zeros(n_traits),  # true_breeding_values
        zeros(n_traits),  # phenotypes
        zeros(n_traits),  # ebv
        zeros(n_traits),  # ebv_accuracy
        0.0,      # inbreeding
        generation
    )
end

# =============================================================================
# POPULATION
# =============================================================================

"""
    Population <: AbstractGeneticEntity

Represents a population of animals in a breeding program.

# Fields
- `name::String`: Population identifier
- `animals::Vector{Animal}`: Collection of all animals
- `trait_set::TraitSet`: Trait definitions and parameters
- `n_generations::Int`: Number of generations simulated/tracked
- `base_year::Int`: Starting year for the population
- `effective_size::Float64`: Effective population size (Ne)

# Matrix Representations
For efficient computation, populations can be converted to matrix form:
- Phenotype matrix: n_animals × n_traits
- Breeding value matrix: n_animals × n_traits
- Relationship matrix: n_animals × n_animals

# Example
```julia
# Create a population with 500 animals
pop = Population(
    name = "Holstein Dairy",
    animals = generate_base_population(500, trait_set),
    trait_set = dairy_traits,
    n_generations = 0,
    base_year = 2020
)
```
"""
mutable struct Population <: AbstractGeneticEntity
    name::String
    animals::Vector{Animal}
    trait_set::TraitSet
    n_generations::Int
    base_year::Int
    effective_size::Float64

    function Population(name, animals, trait_set, n_generations, base_year, effective_size)
        @assert length(animals) > 0 "Population must have at least one animal"
        @assert effective_size > 0 "Effective population size must be positive"
        new(name, animals, trait_set, n_generations, base_year, effective_size)
    end
end

"""
    n_animals(pop::Population) -> Int

Return the number of animals in the population.
"""
n_animals(pop::Population) = length(pop.animals)

"""
    phenotype_matrix(pop::Population) -> Matrix{Float64}

Convert population phenotypes to an n_animals × n_traits matrix.
Efficient for matrix-based genetic evaluations.
"""
function phenotype_matrix(pop::Population)
    n = n_animals(pop)
    m = n_traits(pop.trait_set)
    P = zeros(n, m)
    for (i, animal) in enumerate(pop.animals)
        P[i, :] = animal.phenotypes
    end
    return P
end

"""
    breeding_value_matrix(pop::Population) -> Matrix{Float64}

Convert population true breeding values to matrix form.
Only available in simulation; real populations use EBV.
"""
function breeding_value_matrix(pop::Population)
    n = n_animals(pop)
    m = n_traits(pop.trait_set)
    BV = zeros(n, m)
    for (i, animal) in enumerate(pop.animals)
        BV[i, :] = animal.true_breeding_values
    end
    return BV
end

"""
    ebv_matrix(pop::Population) -> Matrix{Float64}

Convert population estimated breeding values to matrix form.
"""
function ebv_matrix(pop::Population)
    n = n_animals(pop)
    m = n_traits(pop.trait_set)
    EBV = zeros(n, m)
    for (i, animal) in enumerate(pop.animals)
        EBV[i, :] = animal.ebv
    end
    return EBV
end

# =============================================================================
# GENETIC PARAMETERS
# =============================================================================

"""
    GeneticParameters

Comprehensive genetic parameter structure for multi-trait analysis.

# Fields
- `G::Matrix{Float64}`: Additive genetic (co)variance matrix
- `P::Matrix{Float64}`: Phenotypic (co)variance matrix
- `R::Matrix{Float64}`: Residual (co)variance matrix (P - G for simple model)
- `h2::Vector{Float64}`: Heritability vector for each trait
- `rg::Matrix{Float64}`: Genetic correlation matrix
- `rp::Matrix{Float64}`: Phenotypic correlation matrix
- `re::Matrix{Float64}`: Residual/environmental correlation matrix

# Mathematical Relationships
- P = G + R (phenotypic = genetic + residual)
- h²[i] = G[i,i] / P[i,i]
- r_G[i,j] = G[i,j] / √(G[i,i] × G[j,j])

# Example
```julia
# 3-trait genetic parameters
params = GeneticParameters(
    G = [100.0 25.0 -10.0;
         25.0 64.0 5.0;
         -10.0 5.0 36.0],
    P = [400.0 80.0 -20.0;
         80.0 256.0 15.0;
         -20.0 15.0 144.0]
)
```
"""
struct GeneticParameters
    G::Matrix{Float64}  # Genetic covariance matrix
    P::Matrix{Float64}  # Phenotypic covariance matrix
    R::Matrix{Float64}  # Residual covariance matrix
    h2::Vector{Float64} # Heritabilities
    rg::Matrix{Float64} # Genetic correlations
    rp::Matrix{Float64} # Phenotypic correlations
    re::Matrix{Float64} # Residual correlations

    function GeneticParameters(G::Matrix{Float64}, P::Matrix{Float64})
        n = size(G, 1)
        @assert size(G) == size(P) "G and P must have same dimensions"
        @assert issymmetric(G) && issymmetric(P) "Covariance matrices must be symmetric"
        @assert isposdef(G) "G must be positive definite"
        @assert isposdef(P) "P must be positive definite"

        # Compute residual covariance
        R = P - G
        @assert all(diag(R) .>= 0) "Residual variances must be non-negative"

        # Compute heritabilities
        h2 = diag(G) ./ diag(P)

        # Compute correlation matrices
        rg = cov_to_cor(G)
        rp = cov_to_cor(P)
        re = cov_to_cor(R)

        new(G, P, R, h2, rg, rp, re)
    end
end

"""
    cov_to_cor(Σ::Matrix{Float64}) -> Matrix{Float64}

Convert a covariance matrix to a correlation matrix.
r[i,j] = Σ[i,j] / √(Σ[i,i] × Σ[j,j])
"""
function cov_to_cor(Σ::Matrix{Float64})
    n = size(Σ, 1)
    D = Diagonal(1.0 ./ sqrt.(diag(Σ)))
    return D * Σ * D
end

"""
    cor_to_cov(R::Matrix{Float64}, σ::Vector{Float64}) -> Matrix{Float64}

Convert a correlation matrix and standard deviations to a covariance matrix.
Σ[i,j] = R[i,j] × σ[i] × σ[j]
"""
function cor_to_cov(R::Matrix{Float64}, σ::Vector{Float64})
    D = Diagonal(σ)
    return D * R * D
end

# =============================================================================
# ECONOMIC WEIGHTS
# =============================================================================

"""
    EconomicWeights

Economic weights (relative economic values) for traits in the breeding objective.

# Fields
- `values::Vector{Float64}`: Economic weight for each trait (currency/unit)
- `trait_names::Vector{String}`: Corresponding trait names
- `currency::String`: Currency unit (e.g., "USD", "EUR")
- `basis::String`: Basis for economic values (e.g., "per animal", "per kg product")

# Theory
Economic weights represent the change in profit per unit change in trait value:
    a[i] = ∂Profit/∂trait[i]

The aggregate genotype (breeding objective) is:
    H = Σ a[i] × TBV[i]

# Example
```julia
# Dairy cattle economic weights
econ = EconomicWeights(
    values = [0.10, -0.02, 50.0],      # milk yield, SCS, fertility
    trait_names = ["Milk", "SCS", "Fertility"],
    currency = "USD",
    basis = "per lactation"
)
```
"""
struct EconomicWeights
    values::Vector{Float64}
    trait_names::Vector{String}
    currency::String
    basis::String

    function EconomicWeights(values, trait_names, currency, basis)
        @assert length(values) == length(trait_names) "Values and names must match"
        new(values, trait_names, currency, basis)
    end
end

# Convenience constructor
function EconomicWeights(values::Vector{Float64};
                         trait_names::Vector{String} = ["Trait_$i" for i in 1:length(values)],
                         currency::String = "USD",
                         basis::String = "per unit")
    EconomicWeights(values, trait_names, currency, basis)
end

"""
    aggregate_genotype(ebv::Vector{Float64}, weights::EconomicWeights) -> Float64

Calculate the aggregate genotype (breeding objective value).
H = Σ a[i] × EBV[i]
"""
function aggregate_genotype(ebv::Vector{Float64}, weights::EconomicWeights)
    return dot(weights.values, ebv)
end

# =============================================================================
# SELECTION INDEX
# =============================================================================

"""
    SelectionIndex <: AbstractSelectionMethod

Multi-trait selection index for optimizing genetic improvement.

# Fields
- `b::Vector{Float64}`: Index weights (coefficients)
- `G::Matrix{Float64}`: Genetic covariance matrix for traits in the index
- `P::Matrix{Float64}`: Phenotypic covariance matrix for traits in the index
- `a::Vector{Float64}`: Economic weights for traits in breeding objective
- `accuracy::Float64`: Accuracy of the index (correlation between I and H)
- `response::Vector{Float64}`: Expected response per trait per generation
- `aggregate_response::Float64`: Expected response in aggregate genotype

# Index Theory (Henderson, 1963; Hazel, 1943)
The optimal index weights are: b = P⁻¹Ga
The selection index value for an individual is: I = b'y
Where y is the vector of phenotypic deviations from the mean.

# Accuracy
r_IH = √(b'Pb) / √(a'Ga)
     = √(a'GP⁻¹Ga) / √(a'Ga)

# Example
```julia
index = SelectionIndex(
    genetic_params = params,
    economic_weights = econ_weights,
    trait_names = ["Growth", "Feed Efficiency", "Meat Quality"]
)
```
"""
struct SelectionIndex <: AbstractSelectionMethod
    b::Vector{Float64}           # Index weights
    G::Matrix{Float64}           # Genetic covariance matrix
    P::Matrix{Float64}           # Phenotypic covariance matrix
    a::Vector{Float64}           # Economic weights
    accuracy::Float64            # r_IH
    response::Vector{Float64}    # Expected response per trait
    aggregate_response::Float64  # Response in breeding objective

    function SelectionIndex(G::Matrix{Float64}, P::Matrix{Float64}, a::Vector{Float64};
                           selection_intensity::Float64 = 1.4)
        n = length(a)
        @assert size(G) == (n, n) "G dimension mismatch"
        @assert size(P) == (n, n) "P dimension mismatch"

        # Compute index weights: b = P⁻¹Ga
        b = P \ (G * a)

        # Compute accuracy: r_IH = √(b'Pb) / √(a'Ga)
        var_I = dot(b, P * b)
        var_H = dot(a, G * a)
        accuracy = sqrt(var_I) / sqrt(var_H)

        # Expected response per trait: ΔG = i × (Gb) / √(b'Pb)
        σ_I = sqrt(var_I)
        response = selection_intensity * (G * b) / σ_I

        # Aggregate response: ΔH = i × √(b'Pb) = i × σ_I
        aggregate_response = selection_intensity * σ_I

        new(b, G, P, a, accuracy, response, aggregate_response)
    end
end

# =============================================================================
# SELECTION RESPONSE
# =============================================================================

"""
    SelectionResponse

Predicted genetic response from selection.

# Fields
- `per_generation::Vector{Float64}`: Response per trait per generation
- `aggregate::Float64`: Response in aggregate genotype per generation
- `per_year::Vector{Float64}`: Response per trait per year
- `generation_interval::Float64`: Average generation interval (years)
- `selection_intensity::Float64`: Selection intensity (i)
- `cumulative::Matrix{Float64}`: Cumulative response over multiple generations

# Formula
ΔG = i × r_IH × σ_A (response per generation)
ΔG/year = ΔG / L (response per year, L = generation interval)
"""
struct SelectionResponse
    per_generation::Vector{Float64}
    aggregate::Float64
    per_year::Vector{Float64}
    generation_interval::Float64
    selection_intensity::Float64
    cumulative::Matrix{Float64}

    function SelectionResponse(per_generation::Vector{Float64}, aggregate::Float64,
                               generation_interval::Float64, selection_intensity::Float64,
                               n_generations::Int = 10)
        per_year = per_generation ./ generation_interval

        # Compute cumulative response (simple additive model)
        n_traits = length(per_generation)
        cumulative = zeros(n_generations, n_traits)
        for gen in 1:n_generations
            cumulative[gen, :] = gen .* per_generation
        end

        new(per_generation, aggregate, per_year, generation_interval,
            selection_intensity, cumulative)
    end
end

# =============================================================================
# ALLELE FREQUENCY AND GENE FLOW
# =============================================================================

"""
    AlleleFrequency

Represents allele frequencies for a single locus or QTL.

# Fields
- `locus_name::String`: Identifier for the locus/QTL
- `alleles::Vector{String}`: Names of alleles (e.g., ["A", "a"])
- `frequencies::Vector{Float64}`: Frequency of each allele (sum to 1)
- `effect::Float64`: Additive effect of favorable allele

# Hardy-Weinberg Equilibrium
For a bi-allelic locus with alleles A (freq p) and a (freq q=1-p):
- Genotype frequencies: AA = p², Aa = 2pq, aa = q²
- Mean genotypic value: μ = 2p × a (where a is the additive effect)
"""
struct AlleleFrequency
    locus_name::String
    alleles::Vector{String}
    frequencies::Vector{Float64}
    effect::Float64

    function AlleleFrequency(locus_name, alleles, frequencies, effect)
        @assert length(alleles) == length(frequencies) "Alleles and frequencies must match"
        @assert sum(frequencies) ≈ 1.0 "Frequencies must sum to 1"
        @assert all(frequencies .>= 0) "Frequencies must be non-negative"
        new(locus_name, alleles, frequencies, effect)
    end
end

"""
    GeneFlow

Tracks gene flow through a population over generations.

# Fields
- `P::Matrix{Float64}`: Gene flow (transition) matrix
- `source_groups::Vector{String}`: Names of genetic groups/sources
- `frequencies_over_time::Matrix{Float64}`: Allele frequencies by generation
- `generation::Int`: Current generation number

# Theory
The gene flow matrix P describes the proportion of genes flowing from
source groups to progeny groups. Used for tracking genetic contributions
in complex breeding structures (e.g., terminal crossbreeding).
"""
mutable struct GeneFlow
    P::Matrix{Float64}
    source_groups::Vector{String}
    frequencies_over_time::Matrix{Float64}
    generation::Int

    function GeneFlow(P::Matrix{Float64}, source_groups::Vector{String},
                      initial_frequencies::Vector{Float64})
        n = size(P, 1)
        @assert size(P, 2) == n "P must be square"
        @assert length(source_groups) == n "Source groups must match P dimension"
        @assert length(initial_frequencies) == n "Initial frequencies must match P dimension"

        # Initialize frequency tracking
        frequencies_over_time = reshape(initial_frequencies, 1, n)

        new(P, source_groups, frequencies_over_time, 0)
    end
end

"""
    advance_generation!(gf::GeneFlow)

Advance gene flow by one generation using the transition matrix.
q(t+1) = P' × q(t)
"""
function advance_generation!(gf::GeneFlow)
    current_freq = gf.frequencies_over_time[end, :]
    next_freq = gf.P' * current_freq
    gf.frequencies_over_time = vcat(gf.frequencies_over_time, next_freq')
    gf.generation += 1
    return next_freq
end

# =============================================================================
# BREEDING PROGRAM STRUCTURE
# =============================================================================

"""
    MatingSystem <: AbstractMatingSystem

Defines the mating system used in the breeding program.

# Fields
- `type::Symbol`: Mating type (:random, :assortative, :optimal_contribution, :rotational)
- `male_selection_prop::Float64`: Proportion of males selected
- `female_selection_prop::Float64`: Proportion of females selected
- `n_matings_per_male::Int`: Average matings per selected male
- `use_ai::Bool`: Whether artificial insemination is used
- `inbreeding_constraint::Float64`: Maximum allowed inbreeding rate per generation
"""
struct MatingSystem <: AbstractMatingSystem
    type::Symbol
    male_selection_prop::Float64
    female_selection_prop::Float64
    n_matings_per_male::Int
    use_ai::Bool
    inbreeding_constraint::Float64

    function MatingSystem(type, male_selection_prop, female_selection_prop,
                         n_matings_per_male, use_ai, inbreeding_constraint)
        @assert 0 < male_selection_prop ≤ 1 "Male selection proportion must be in (0, 1]"
        @assert 0 < female_selection_prop ≤ 1 "Female selection proportion must be in (0, 1]"
        @assert n_matings_per_male ≥ 1 "Must have at least 1 mating per male"
        @assert 0 ≤ inbreeding_constraint ≤ 0.1 "Inbreeding constraint typically < 10%"
        new(type, male_selection_prop, female_selection_prop, n_matings_per_male,
            use_ai, inbreeding_constraint)
    end
end

# Default mating system
function MatingSystem(; type::Symbol = :random,
                       male_selection_prop::Float64 = 0.1,
                       female_selection_prop::Float64 = 0.5,
                       n_matings_per_male::Int = 50,
                       use_ai::Bool = true,
                       inbreeding_constraint::Float64 = 0.01)
    MatingSystem(type, male_selection_prop, female_selection_prop,
                n_matings_per_male, use_ai, inbreeding_constraint)
end

"""
    BreedingProgram

Complete specification of a breeding program.

# Fields
- `name::String`: Program name
- `population::Population`: Current population
- `trait_set::TraitSet`: Trait definitions
- `economic_weights::EconomicWeights`: Economic values
- `selection_index::SelectionIndex`: Selection methodology
- `mating_system::MatingSystem`: Mating design
- `generation_interval::Float64`: Years per generation
- `history::Vector{SelectionResponse}`: Historical responses

# Example
```julia
program = BreedingProgram(
    name = "Elite Beef Cattle",
    population = base_pop,
    trait_set = beef_traits,
    economic_weights = beef_economics,
    generation_interval = 5.0
)
```
"""
mutable struct BreedingProgram
    name::String
    population::Population
    trait_set::TraitSet
    economic_weights::EconomicWeights
    selection_index::Union{SelectionIndex, Nothing}
    mating_system::MatingSystem
    generation_interval::Float64
    history::Vector{SelectionResponse}

    function BreedingProgram(name, population, trait_set, economic_weights,
                             mating_system, generation_interval)
        @assert generation_interval > 0 "Generation interval must be positive"
        new(name, population, trait_set, economic_weights, nothing, mating_system,
            generation_interval, SelectionResponse[])
    end
end

# =============================================================================
# HERD DYNAMICS
# =============================================================================

"""
    HerdDynamics

Models population dynamics including age structure and replacement rates.

# Fields
- `age_structure::Vector{Float64}`: Proportion of animals in each age class
- `survival_rates::Vector{Float64}`: Survival rate by age class
- `culling_rates::Vector{Float64}`: Voluntary culling rate by age class
- `replacement_rate::Float64`: Annual replacement rate
- `max_age::Int`: Maximum age in the herd
- `reproductive_rate::Vector{Float64}`: Offspring per female by age

# Stable Age Distribution
Computed iteratively using survival and culling rates to find
the equilibrium age distribution.
"""
struct HerdDynamics
    age_structure::Vector{Float64}
    survival_rates::Vector{Float64}
    culling_rates::Vector{Float64}
    replacement_rate::Float64
    max_age::Int
    reproductive_rate::Vector{Float64}

    function HerdDynamics(survival_rates, culling_rates, reproductive_rate)
        n_ages = length(survival_rates)
        @assert length(culling_rates) == n_ages "Culling rates must match survival rates"
        @assert length(reproductive_rate) == n_ages "Reproductive rates must match"
        @assert all(0 .≤ survival_rates .≤ 1) "Survival rates must be in [0, 1]"
        @assert all(0 .≤ culling_rates .≤ 1) "Culling rates must be in [0, 1]"

        # Compute stable age distribution
        age_structure = compute_stable_age_distribution(survival_rates, culling_rates)
        replacement_rate = age_structure[1]

        new(age_structure, survival_rates, culling_rates, replacement_rate,
            n_ages, reproductive_rate)
    end
end

"""
    compute_stable_age_distribution(survival::Vector{Float64}, culling::Vector{Float64})

Compute the stable age distribution given survival and culling rates.
"""
function compute_stable_age_distribution(survival::Vector{Float64}, culling::Vector{Float64})
    n = length(survival)
    age_dist = zeros(n)
    age_dist[1] = 1.0

    # Compute proportions surviving to each age
    for i in 2:n
        age_dist[i] = age_dist[i-1] * survival[i-1] * (1 - culling[i-1])
    end

    # Normalize to proportions
    return age_dist ./ sum(age_dist)
end

# =============================================================================
# LINEAR PROGRAMMING STRUCTURES
# =============================================================================

"""
    OptimizationProblem

Defines a linear programming problem for genotype optimization.

# Fields
- `objective::Vector{Float64}`: Objective function coefficients
- `A_eq::Matrix{Float64}`: Equality constraint matrix
- `b_eq::Vector{Float64}`: Equality constraint RHS
- `A_ineq::Matrix{Float64}`: Inequality constraint matrix (≤)
- `b_ineq::Vector{Float64}`: Inequality constraint RHS
- `lower_bounds::Vector{Float64}`: Variable lower bounds
- `upper_bounds::Vector{Float64}`: Variable upper bounds
- `variable_names::Vector{String}`: Names for decision variables

# Standard Form
maximize: c'x
subject to: A_eq × x = b_eq
           A_ineq × x ≤ b_ineq
           lower_bounds ≤ x ≤ upper_bounds
"""
struct OptimizationProblem
    objective::Vector{Float64}
    A_eq::Matrix{Float64}
    b_eq::Vector{Float64}
    A_ineq::Matrix{Float64}
    b_ineq::Vector{Float64}
    lower_bounds::Vector{Float64}
    upper_bounds::Vector{Float64}
    variable_names::Vector{String}
end

"""
    OptimizationResult

Results from solving an optimization problem.

# Fields
- `optimal_values::Vector{Float64}`: Optimal decision variable values
- `objective_value::Float64`: Optimal objective function value
- `status::Symbol`: Solver status (:optimal, :infeasible, :unbounded, etc.)
- `shadow_prices::Vector{Float64}`: Dual values for constraints
- `reduced_costs::Vector{Float64}`: Reduced costs for variables
"""
struct OptimizationResult
    optimal_values::Vector{Float64}
    objective_value::Float64
    status::Symbol
    shadow_prices::Vector{Float64}
    reduced_costs::Vector{Float64}
end

# =============================================================================
# PROFIT FUNCTION STRUCTURES
# =============================================================================

"""
    LinearProfitFunction <: AbstractProfitFunction

Linear profit function for genotype evaluation.

# Fields
- `coefficients::Vector{Float64}`: Linear coefficients (∂Profit/∂trait)
- `intercept::Float64`: Base profit level
- `trait_names::Vector{String}`: Names of traits

# Formula
Profit = intercept + Σ coefficients[i] × trait_value[i]
"""
struct LinearProfitFunction <: AbstractProfitFunction
    coefficients::Vector{Float64}
    intercept::Float64
    trait_names::Vector{String}
end

"""
    NonlinearProfitFunction <: AbstractProfitFunction

Non-linear profit function allowing for complex economic relationships.

# Fields
- `func::Function`: The profit function f(traits) -> profit
- `gradient::Union{Function, Nothing}`: Optional gradient function
- `trait_names::Vector{String}`: Names of traits

# Example
```julia
# Quadratic profit with diminishing returns
profit_func = NonlinearProfitFunction(
    func = x -> 100*x[1] - 0.5*x[1]^2 + 50*x[2],
    trait_names = ["Growth", "Quality"]
)
```
"""
struct NonlinearProfitFunction <: AbstractProfitFunction
    func::Function
    gradient::Union{Function, Nothing}
    trait_names::Vector{String}

    function NonlinearProfitFunction(func, trait_names; gradient = nothing)
        new(func, gradient, trait_names)
    end
end

"""
    evaluate_profit(pf::LinearProfitFunction, traits::Vector{Float64}) -> Float64

Evaluate linear profit function at given trait values.
"""
function evaluate_profit(pf::LinearProfitFunction, traits::Vector{Float64})
    return pf.intercept + dot(pf.coefficients, traits)
end

"""
    evaluate_profit(pf::NonlinearProfitFunction, traits::Vector{Float64}) -> Float64

Evaluate non-linear profit function at given trait values.
"""
function evaluate_profit(pf::NonlinearProfitFunction, traits::Vector{Float64})
    return pf.func(traits)
end

"""
    marginal_profit(pf::LinearProfitFunction, traits::Vector{Float64}) -> Vector{Float64}

Compute marginal profit (gradient) for linear function.
For linear functions, this is simply the coefficient vector.
"""
function marginal_profit(pf::LinearProfitFunction, traits::Vector{Float64})
    return pf.coefficients
end

"""
    marginal_profit(pf::NonlinearProfitFunction, traits::Vector{Float64}) -> Vector{Float64}

Compute marginal profit (gradient) for non-linear function using automatic differentiation.
"""
function marginal_profit(pf::NonlinearProfitFunction, traits::Vector{Float64})
    if pf.gradient !== nothing
        return pf.gradient(traits)
    else
        # Use automatic differentiation
        return ForwardDiff.gradient(pf.func, traits)
    end
end
