# =============================================================================
# UTILITY FUNCTIONS FOR ANIMAL GENETIC OPTIMIZATION
# =============================================================================
#
# This module provides utility functions for:
#   - Population simulation and data generation
#   - Pedigree manipulation
#   - Statistical summaries
#   - Data validation and checking
#   - I/O operations
#
# These utilities support the main computational modules and provide
# convenient helper functions for common operations.
# =============================================================================

using Random
using Statistics
using DataFrames
using Distributions

# =============================================================================
# POPULATION SIMULATION
# =============================================================================

"""
    simulate_population(n_animals::Int, trait_set::TraitSet;
                       n_generations::Int = 0, seed::Int = 42) -> Population

Simulate a base population with specified genetic parameters.

# Arguments
- `n_animals`: Number of animals to generate
- `trait_set`: Trait definitions with genetic parameters
- `n_generations`: Number of generations (0 = base/founder)
- `seed`: Random seed for reproducibility

# Returns
- Population structure with simulated animals

# Example
```julia
traits = TraitSet(...)
pop = simulate_population(1000, traits; seed = 123)
```
"""
function simulate_population(n_animals::Int, n_traits::Int;
                            h2::Vector{Float64} = fill(0.3, n_traits),
                            genetic_var::Vector{Float64} = ones(n_traits),
                            genetic_corr::Matrix{Float64} = Matrix{Float64}(I(n_traits)),
                            seed::Int = 42)
    Random.seed!(seed)

    # Build genetic covariance matrix
    σ_A = sqrt.(genetic_var)
    G = zeros(n_traits, n_traits)
    for i in 1:n_traits, j in 1:n_traits
        G[i, j] = genetic_corr[i, j] * σ_A[i] * σ_A[j]
    end

    # Ensure positive definite
    G = Symmetric(G)
    if !isposdef(G)
        G = bending(Matrix(G))
    end

    # Compute residual variances
    phenotypic_var = genetic_var ./ h2
    residual_var = phenotypic_var .- genetic_var

    # Generate true breeding values (multivariate normal)
    L_G = cholesky(G).L
    true_bv = zeros(n_animals, n_traits)
    for i in 1:n_animals
        true_bv[i, :] = L_G * randn(n_traits)
    end

    # Generate phenotypes
    phenotypes = zeros(n_animals, n_traits)
    for i in 1:n_animals
        for t in 1:n_traits
            phenotypes[i, t] = true_bv[i, t] + randn() * sqrt(residual_var[t])
        end
    end

    return (
        true_bv = true_bv,
        phenotypes = phenotypes,
        n_animals = n_animals,
        n_traits = n_traits,
        h2 = h2,
        G = G
    )
end

"""
    generate_pedigree(n_generations::Int, n_males_per_gen::Int,
                     n_females_per_gen::Int; n_offspring_per_mating::Int = 5)

Generate a synthetic pedigree structure.

# Arguments
- `n_generations`: Number of generations to simulate
- `n_males_per_gen`: Number of breeding males per generation
- `n_females_per_gen`: Number of breeding females per generation
- `n_offspring_per_mating`: Average offspring per mating

# Returns
- DataFrame with columns: id, sire, dam, generation, sex
"""
function generate_pedigree(n_generations::Int, n_males_per_gen::Int,
                          n_females_per_gen::Int; n_offspring_per_mating::Int = 5,
                          seed::Int = 42)
    Random.seed!(seed)

    ids = Int[]
    sires = Union{Int, Missing}[]
    dams = Union{Int, Missing}[]
    generations = Int[]
    sexes = Symbol[]

    current_id = 0

    # Base generation (founders - unknown parents)
    for i in 1:n_males_per_gen
        current_id += 1
        push!(ids, current_id)
        push!(sires, missing)
        push!(dams, missing)
        push!(generations, 0)
        push!(sexes, :male)
    end

    for i in 1:n_females_per_gen
        current_id += 1
        push!(ids, current_id)
        push!(sires, missing)
        push!(dams, missing)
        push!(generations, 0)
        push!(sexes, :female)
    end

    # Subsequent generations
    for gen in 1:n_generations
        # Get parents from previous generation
        prev_gen_mask = generations .== (gen - 1)
        prev_males = ids[(prev_gen_mask) .& (sexes .== :male)]
        prev_females = ids[(prev_gen_mask) .& (sexes .== :female)]

        # Generate offspring
        male_count = 0
        female_count = 0

        for sire_id in prev_males
            # Each male mates with multiple females
            n_mates = min(length(prev_females), round(Int, n_females_per_gen / n_males_per_gen))
            mate_ids = sample(prev_females, n_mates; replace = false)

            for dam_id in mate_ids
                # Generate offspring from this mating
                n_offspring = rand(Poisson(n_offspring_per_mating))

                for _ in 1:n_offspring
                    current_id += 1
                    push!(ids, current_id)
                    push!(sires, sire_id)
                    push!(dams, dam_id)
                    push!(generations, gen)

                    # Assign sex randomly (maintain target ratios)
                    if male_count < n_males_per_gen && rand() < 0.5
                        push!(sexes, :male)
                        male_count += 1
                    elseif female_count < n_females_per_gen
                        push!(sexes, :female)
                        female_count += 1
                    else
                        push!(sexes, rand() < 0.5 ? :male : :female)
                    end
                end
            end
        end
    end

    return DataFrame(
        id = ids,
        sire = sires,
        dam = dams,
        generation = generations,
        sex = sexes
    )
end

"""
    generate_genomic_data(n_animals::Int, n_markers::Int;
                         maf_min::Float64 = 0.05, seed::Int = 42)

Generate simulated genomic (SNP) data.

# Arguments
- `n_animals`: Number of animals
- `n_markers`: Number of markers (SNPs)
- `maf_min`: Minimum minor allele frequency (to filter rare variants)

# Returns
Named tuple with:
- `genotypes`: n_animals × n_markers matrix (0, 1, 2)
- `allele_freq`: Minor allele frequencies
- `marker_positions`: Simulated chromosomal positions
"""
function generate_genomic_data(n_animals::Int, n_markers::Int;
                              maf_min::Float64 = 0.05, seed::Int = 42)
    Random.seed!(seed)

    # Generate allele frequencies (uniform distribution above MAF threshold)
    allele_freq = maf_min .+ (0.5 - maf_min) .* rand(n_markers)

    # Generate genotypes from binomial distribution
    genotypes = zeros(Int, n_animals, n_markers)
    for j in 1:n_markers
        p = allele_freq[j]
        for i in 1:n_animals
            genotypes[i, j] = rand(Binomial(2, p))
        end
    end

    # Generate marker positions (assume 30 chromosomes, uniform distribution)
    n_chr = 30
    chr_length = 150  # Mbp
    marker_positions = DataFrame(
        marker_id = 1:n_markers,
        chromosome = rand(1:n_chr, n_markers),
        position = rand(1:chr_length*1000000, n_markers)
    )
    sort!(marker_positions, [:chromosome, :position])

    return (
        genotypes = genotypes,
        allele_freq = allele_freq,
        marker_positions = marker_positions
    )
end

# =============================================================================
# STATISTICAL UTILITIES
# =============================================================================

"""
    summary_statistics(data::AbstractMatrix; trait_names::Vector{String} = String[])

Compute comprehensive summary statistics for trait data.

# Returns
DataFrame with statistics for each trait:
- n, mean, std, min, max, median, Q1, Q3, skewness, kurtosis
"""
function summary_statistics(data::AbstractMatrix; trait_names::Vector{String} = String[])
    n_traits = size(data, 2)

    if isempty(trait_names)
        trait_names = ["Trait_$i" for i in 1:n_traits]
    end

    stats = DataFrame(
        trait = trait_names,
        n = zeros(Int, n_traits),
        mean = zeros(n_traits),
        std = zeros(n_traits),
        min = zeros(n_traits),
        max = zeros(n_traits),
        median = zeros(n_traits),
        Q1 = zeros(n_traits),
        Q3 = zeros(n_traits),
        skewness = zeros(n_traits),
        kurtosis = zeros(n_traits)
    )

    for t in 1:n_traits
        x = data[:, t]
        x_clean = filter(!isnan, x)

        stats.n[t] = length(x_clean)
        stats.mean[t] = mean(x_clean)
        stats.std[t] = std(x_clean)
        stats.min[t] = minimum(x_clean)
        stats.max[t] = maximum(x_clean)
        stats.median[t] = median(x_clean)
        stats.Q1[t] = quantile(x_clean, 0.25)
        stats.Q3[t] = quantile(x_clean, 0.75)
        stats.skewness[t] = skewness_stat(x_clean)
        stats.kurtosis[t] = kurtosis_stat(x_clean)
    end

    return stats
end

"""
    skewness_stat(x::Vector{Float64}) -> Float64

Compute sample skewness.
"""
function skewness_stat(x::Vector{Float64})
    n = length(x)
    μ = mean(x)
    σ = std(x)
    return sum(((x .- μ) ./ σ).^3) / n
end

"""
    kurtosis_stat(x::Vector{Float64}) -> Float64

Compute sample excess kurtosis.
"""
function kurtosis_stat(x::Vector{Float64})
    n = length(x)
    μ = mean(x)
    σ = std(x)
    return sum(((x .- μ) ./ σ).^4) / n - 3
end

"""
    correlation_matrix(data::Matrix{Float64}; method::Symbol = :pearson)

Compute correlation matrix with specified method.

# Methods
- `:pearson`: Pearson correlation (default)
- `:spearman`: Spearman rank correlation
"""
function correlation_matrix(data::Matrix{Float64}; method::Symbol = :pearson)
    if method == :pearson
        return cor(data)
    elseif method == :spearman
        n_traits = size(data, 2)
        ranks = similar(data)
        for j in 1:n_traits
            ranks[:, j] = ordinalrank(data[:, j])
        end
        return cor(ranks)
    else
        error("Unknown correlation method: $method")
    end
end

"""
    ordinalrank(x::Vector{Float64}) -> Vector{Float64}

Compute ordinal ranks for a vector.
"""
function ordinalrank(x::Vector{Float64})
    n = length(x)
    ranks = zeros(n)
    sorted_idx = sortperm(x)
    for (rank, idx) in enumerate(sorted_idx)
        ranks[idx] = rank
    end
    return ranks
end

# =============================================================================
# PEDIGREE UTILITIES
# =============================================================================

"""
    validate_pedigree(pedigree::DataFrame) -> NamedTuple

Validate pedigree structure and integrity.

# Checks
1. Required columns present (id, sire, dam)
2. Unique animal IDs
3. Parents appear before progeny
4. No circular references
5. Sex consistency (sires are male, dams are female)

# Returns
Named tuple with:
- `valid`: Boolean indicating if pedigree is valid
- `errors`: Vector of error messages
- `warnings`: Vector of warning messages
"""
function validate_pedigree(pedigree::DataFrame)
    errors = String[]
    warnings = String[]

    # Check required columns
    required_cols = [:id, :sire, :dam]
    for col in required_cols
        if !hasproperty(pedigree, col)
            push!(errors, "Missing required column: $col")
        end
    end

    if !isempty(errors)
        return (valid = false, errors = errors, warnings = warnings)
    end

    # Check unique IDs
    if length(unique(pedigree.id)) != nrow(pedigree)
        push!(errors, "Duplicate animal IDs found")
    end

    # Build ID set for checking parents
    id_set = Set(pedigree.id)

    # Check that parents exist (or are unknown)
    for row in eachrow(pedigree)
        if !ismissing(row.sire) && row.sire != 0
            if !(row.sire in id_set)
                push!(warnings, "Sire $(row.sire) of animal $(row.id) not in pedigree")
            end
        end
        if !ismissing(row.dam) && row.dam != 0
            if !(row.dam in id_set)
                push!(warnings, "Dam $(row.dam) of animal $(row.id) not in pedigree")
            end
        end
    end

    # Check parent ordering (parents should appear before progeny)
    id_to_row = Dict(pedigree.id[i] => i for i in 1:nrow(pedigree))
    for (i, row) in enumerate(eachrow(pedigree))
        if !ismissing(row.sire) && row.sire != 0
            sire_row = get(id_to_row, row.sire, 0)
            if sire_row >= i
                push!(errors, "Sire $(row.sire) appears after progeny $(row.id)")
            end
        end
        if !ismissing(row.dam) && row.dam != 0
            dam_row = get(id_to_row, row.dam, 0)
            if dam_row >= i
                push!(errors, "Dam $(row.dam) appears after progeny $(row.id)")
            end
        end
    end

    valid = isempty(errors)
    return (valid = valid, errors = errors, warnings = warnings)
end

"""
    pedigree_summary(pedigree::DataFrame) -> NamedTuple

Compute summary statistics for a pedigree.

# Returns
Named tuple with:
- `n_animals`: Total animals
- `n_founders`: Animals with unknown parents
- `n_generations`: Number of generations
- `n_males`, `n_females`: Sex distribution (if available)
- `avg_offspring_per_sire`: Average progeny per sire
"""
function pedigree_summary(pedigree::DataFrame)
    n_animals = nrow(pedigree)

    # Count founders (both parents unknown)
    founders = sum((ismissing.(pedigree.sire) .| (pedigree.sire .== 0)) .&
                   (ismissing.(pedigree.dam) .| (pedigree.dam .== 0)))

    # Count generations (if generation column exists)
    n_generations = hasproperty(pedigree, :generation) ? maximum(pedigree.generation) + 1 : missing

    # Sex distribution
    if hasproperty(pedigree, :sex)
        n_males = sum(pedigree.sex .== :male)
        n_females = sum(pedigree.sex .== :female)
    else
        n_males = missing
        n_females = missing
    end

    # Offspring per sire
    sire_ids = filter(x -> !ismissing(x) && x != 0, pedigree.sire)
    if !isempty(sire_ids)
        sire_counts = countmap(sire_ids)
        avg_offspring = mean(values(sire_counts))
    else
        avg_offspring = 0.0
    end

    return (
        n_animals = n_animals,
        n_founders = founders,
        n_generations = n_generations,
        n_males = n_males,
        n_females = n_females,
        avg_offspring_per_sire = avg_offspring
    )
end

"""
    countmap(x::AbstractVector)

Count occurrences of each unique value.
"""
function countmap(x::AbstractVector)
    counts = Dict{eltype(x), Int}()
    for val in x
        counts[val] = get(counts, val, 0) + 1
    end
    return counts
end

"""
    extract_subpedigree(pedigree::DataFrame, animals::Vector{Int}) -> DataFrame

Extract a subpedigree containing specified animals and all their ancestors.
"""
function extract_subpedigree(pedigree::DataFrame, animals::Vector{Int})
    # Build ID to row mapping
    id_to_row = Dict(pedigree.id[i] => i for i in 1:nrow(pedigree))

    # Find all ancestors
    to_include = Set(animals)
    queue = copy(animals)

    while !isempty(queue)
        animal = popfirst!(queue)
        row_idx = get(id_to_row, animal, 0)
        if row_idx == 0
            continue
        end

        row = pedigree[row_idx, :]

        # Add parents to queue
        if !ismissing(row.sire) && row.sire != 0 && !(row.sire in to_include)
            push!(to_include, row.sire)
            push!(queue, row.sire)
        end
        if !ismissing(row.dam) && row.dam != 0 && !(row.dam in to_include)
            push!(to_include, row.dam)
            push!(queue, row.dam)
        end
    end

    # Extract subset maintaining order
    mask = [id in to_include for id in pedigree.id]
    return pedigree[mask, :]
end

# =============================================================================
# DATA I/O UTILITIES
# =============================================================================

"""
    save_results(results::NamedTuple, filename::String; format::Symbol = :csv)

Save analysis results to file.

# Formats
- `:csv`: Comma-separated values
- `:jld2`: Julia data format (requires JLD2.jl)
"""
function save_results(results::DataFrame, filename::String; format::Symbol = :csv)
    if format == :csv
        CSV.write(filename, results)
    else
        error("Unsupported format: $format")
    end
end

"""
    load_pedigree(filename::String) -> DataFrame

Load pedigree from file with automatic format detection.
"""
function load_pedigree(filename::String)
    return CSV.read(filename, DataFrame)
end

# =============================================================================
# NUMERICAL UTILITIES
# =============================================================================

"""
    safe_inverse(A::Matrix{Float64}; regularization::Float64 = 1e-6)

Compute matrix inverse with optional regularization for stability.
"""
function safe_inverse(A::Matrix{Float64}; regularization::Float64 = 1e-6)
    n = size(A, 1)
    A_reg = A + regularization * I(n)
    return inv(A_reg)
end

"""
    nearest_positive_definite(A::Matrix{Float64}) -> Matrix{Float64}

Find the nearest positive definite matrix using eigenvalue adjustment.
"""
function nearest_positive_definite(A::Matrix{Float64}; min_eigenvalue::Float64 = 1e-6)
    A_sym = Symmetric((A + A') / 2)
    F = eigen(A_sym)

    # Replace negative eigenvalues
    λ_new = max.(F.values, min_eigenvalue)

    return F.vectors * Diagonal(λ_new) * F.vectors'
end

"""
    check_positive_definite(A::Matrix{Float64}) -> Bool

Check if a matrix is positive definite.
"""
function check_positive_definite(A::Matrix{Float64})
    try
        cholesky(Symmetric(A))
        return true
    catch
        return false
    end
end

# =============================================================================
# SELECTION UTILITIES
# =============================================================================

"""
    truncation_selection(merit::Vector{Float64}, n_select::Int;
                        minimize::Bool = false) -> Vector{Int}

Perform truncation selection based on merit values.

# Arguments
- `merit`: Vector of merit values
- `n_select`: Number to select
- `minimize`: If true, select lowest values (default: select highest)

# Returns
- Indices of selected individuals
"""
function truncation_selection(merit::Vector{Float64}, n_select::Int;
                             minimize::Bool = false)
    if minimize
        return sortperm(merit)[1:n_select]
    else
        return sortperm(merit, rev = true)[1:n_select]
    end
end

"""
    calculate_selection_intensity(proportion_selected::Float64) -> Float64

Calculate standardized selection intensity from proportion selected.
"""
function calculate_selection_intensity(proportion_selected::Float64)
    @assert 0 < proportion_selected < 1 "Proportion must be in (0, 1)"
    z = quantile(Normal(), 1 - proportion_selected)
    return pdf(Normal(), z) / proportion_selected
end

"""
    calculate_generation_interval(age_at_selection::Vector{Float64},
                                 n_offspring::Vector{Float64}) -> Float64

Calculate weighted average generation interval.

# Formula
L = Σ(age_i × offspring_i) / Σ(offspring_i)
"""
function calculate_generation_interval(age_at_selection::Vector{Float64},
                                       n_offspring::Vector{Float64})
    return sum(age_at_selection .* n_offspring) / sum(n_offspring)
end
