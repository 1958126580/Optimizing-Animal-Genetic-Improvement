# =============================================================================
# GENETIC FRAMEWORK: Core Genetic Computations
# =============================================================================
#
# This module implements fundamental genetic calculations for breeding programs.
# Based on quantitative genetics theory from Chapter 1-2 of the textbook.
#
# Key concepts:
#   - Heritability and genetic variance components
#   - Genetic and phenotypic correlations
#   - Breeding value estimation
#   - Relationship matrices (pedigree and genomic)
#   - Inbreeding and effective population size
#
# References:
#   - Falconer & Mackay (1996) Introduction to Quantitative Genetics
#   - Lynch & Walsh (1998) Genetics and Analysis of Quantitative Traits
#   - Mrode (2014) Linear Models for the Prediction of Animal Breeding Values
# =============================================================================

# =============================================================================
# HERITABILITY AND VARIANCE COMPONENTS
# =============================================================================

"""
    heritability(σ²_A::Float64, σ²_P::Float64) -> Float64

Calculate narrow-sense heritability from additive genetic and phenotypic variances.

# Arguments
- `σ²_A`: Additive genetic variance
- `σ²_P`: Phenotypic variance

# Returns
- h² = σ²_A / σ²_P

# Example
```julia
h2 = heritability(25.0, 100.0)  # Returns 0.25
```

# Notes
Heritability represents the proportion of phenotypic variance due to additive genetic effects.
- h² = 0: Trait is not heritable (all environmental)
- h² = 1: Trait is completely heritable (all genetic)
- Typical livestock traits: 0.1 to 0.6
"""
function heritability(σ²_A::Float64, σ²_P::Float64)
    @assert σ²_A ≥ 0 "Additive variance must be non-negative"
    @assert σ²_P > 0 "Phenotypic variance must be positive"
    @assert σ²_A ≤ σ²_P "Additive variance cannot exceed phenotypic variance"
    return σ²_A / σ²_P
end

"""
    heritability(parent_offspring_cov::Float64, σ²_P::Float64) -> Float64

Estimate heritability from parent-offspring covariance.

# Formula
h² = 2 × Cov(Parent, Offspring) / σ²_P

This estimator assumes:
- Random mating
- No environmental covariance between parent and offspring
- No non-additive genetic effects
"""
function heritability_from_regression(parent_offspring_cov::Float64, σ²_P::Float64)
    @assert σ²_P > 0 "Phenotypic variance must be positive"
    return 2 * parent_offspring_cov / σ²_P
end

"""
    heritability_from_sibs(half_sib_cov::Float64, σ²_P::Float64) -> Float64

Estimate heritability from half-sib covariance.

# Formula
h² = 4 × Cov(Half-sibs) / σ²_P

# Notes
Half-sibs share 1/4 of their genes on average, so the covariance between
half-sibs equals (1/4)σ²_A.
"""
function heritability_from_sibs(half_sib_cov::Float64, σ²_P::Float64)
    @assert σ²_P > 0 "Phenotypic variance must be positive"
    return 4 * half_sib_cov / σ²_P
end

"""
    variance_components(h²::Float64, σ²_P::Float64) -> NamedTuple

Decompose phenotypic variance into genetic and environmental components.

# Returns
A named tuple containing:
- `additive`: Additive genetic variance (σ²_A)
- `environmental`: Environmental variance (σ²_E)
- `phenotypic`: Total phenotypic variance (σ²_P)

# Example
```julia
vc = variance_components(0.3, 100.0)
# Returns (additive=30.0, environmental=70.0, phenotypic=100.0)
```
"""
function variance_components(h²::Float64, σ²_P::Float64)
    @assert 0 ≤ h² ≤ 1 "Heritability must be in [0, 1]"
    @assert σ²_P > 0 "Phenotypic variance must be positive"

    σ²_A = h² * σ²_P
    σ²_E = σ²_P - σ²_A

    return (additive = σ²_A, environmental = σ²_E, phenotypic = σ²_P)
end

"""
    additive_variance(G::Matrix{Float64}, trait_index::Int) -> Float64

Extract additive genetic variance for a specific trait from the G matrix.
"""
additive_variance(G::Matrix{Float64}, trait_index::Int) = G[trait_index, trait_index]

"""
    dominance_variance(σ²_D::Float64, σ²_A::Float64) -> NamedTuple

Compute broad-sense heritability including dominance effects.

# Formula
H² = (σ²_A + σ²_D) / σ²_P

# Returns
Named tuple with:
- `H2`: Broad-sense heritability
- `h2`: Narrow-sense heritability
- `dominance_ratio`: σ²_D / σ²_A
"""
function dominance_variance(σ²_D::Float64, σ²_A::Float64, σ²_P::Float64)
    @assert σ²_D ≥ 0 "Dominance variance must be non-negative"
    @assert σ²_A ≥ 0 "Additive variance must be non-negative"
    @assert σ²_P > 0 "Phenotypic variance must be positive"

    h2 = σ²_A / σ²_P
    H2 = (σ²_A + σ²_D) / σ²_P
    d_ratio = σ²_D / σ²_A

    return (H2 = H2, h2 = h2, dominance_ratio = d_ratio)
end

# =============================================================================
# GENETIC AND PHENOTYPIC CORRELATIONS
# =============================================================================

"""
    genetic_correlation(G::Matrix{Float64}, i::Int, j::Int) -> Float64

Calculate the genetic correlation between traits i and j from the G matrix.

# Formula
r_G(i,j) = G[i,j] / √(G[i,i] × G[j,j])

# Interpretation
- r_G > 0: Favorable genes for trait i also favor trait j
- r_G < 0: Genetic antagonism between traits
- |r_G| near 1: Strong genetic relationship (pleiotropy or linkage)
"""
function genetic_correlation(G::Matrix{Float64}, i::Int, j::Int)
    σ_i = sqrt(G[i, i])
    σ_j = sqrt(G[j, j])
    @assert σ_i > 0 && σ_j > 0 "Genetic variances must be positive"
    return G[i, j] / (σ_i * σ_j)
end

"""
    phenotypic_correlation(P::Matrix{Float64}, i::Int, j::Int) -> Float64

Calculate the phenotypic correlation between traits i and j from the P matrix.

# Formula
r_P(i,j) = P[i,j] / √(P[i,i] × P[j,j])
"""
function phenotypic_correlation(P::Matrix{Float64}, i::Int, j::Int)
    σ_i = sqrt(P[i, i])
    σ_j = sqrt(P[j, j])
    @assert σ_i > 0 && σ_j > 0 "Phenotypic variances must be positive"
    return P[i, j] / (σ_i * σ_j)
end

"""
    genetic_correlation_matrix(G::Matrix{Float64}) -> Matrix{Float64}

Convert a genetic covariance matrix to a correlation matrix.

# Example
```julia
G = [100.0 25.0; 25.0 64.0]
R = genetic_correlation_matrix(G)
# Returns [1.0 0.3125; 0.3125 1.0]
```
"""
function genetic_correlation_matrix(G::Matrix{Float64})
    n = size(G, 1)
    R = zeros(n, n)
    σ = sqrt.(diag(G))

    for i in 1:n, j in 1:n
        R[i, j] = G[i, j] / (σ[i] * σ[j])
    end

    return R
end

"""
    coheritability(G::Matrix{Float64}, P::Matrix{Float64}, i::Int, j::Int) -> Float64

Calculate the coheritability (genetic covariance as proportion of phenotypic).

# Formula
t²_ij = Cov_G(i,j) / √(Var_P(i) × Var_P(j))

# Notes
Coheritability represents the genetic covariance between traits
relative to their phenotypic standard deviations. Used in
multi-trait selection index calculations.
"""
function coheritability(G::Matrix{Float64}, P::Matrix{Float64}, i::Int, j::Int)
    σ_Pi = sqrt(P[i, i])
    σ_Pj = sqrt(P[j, j])
    return G[i, j] / (σ_Pi * σ_Pj)
end

# =============================================================================
# BREEDING VALUE ESTIMATION
# =============================================================================

"""
    breeding_value(phenotype::Float64, h²::Float64, μ::Float64) -> Float64

Estimate breeding value from own phenotype (simple regression).

# Formula
EBV = h² × (P - μ)

where:
- P: Individual's phenotype
- μ: Population mean
- h²: Heritability

# Accuracy
r = h (square root of heritability)

# Notes
This is the simplest EBV estimator. More accurate methods use:
- BLUP (Best Linear Unbiased Prediction)
- Pedigree information
- Genomic data
"""
function breeding_value(phenotype::Float64, h²::Float64, μ::Float64)
    @assert 0 ≤ h² ≤ 1 "Heritability must be in [0, 1]"
    return h² * (phenotype - μ)
end

"""
    estimated_breeding_value(phenotypes::Vector{Float64}, h²::Float64,
                            μ::Float64, n_records::Int = 1) -> Float64

Estimate breeding value from multiple records on the individual.

# Formula
EBV = [n × h² / (1 + (n-1) × r)] × (P̄ - μ)

where:
- n: Number of records
- r: Repeatability
- P̄: Mean of individual's records
- For single-record traits, r = h²

# Accuracy
r² = n × h² / (1 + (n-1) × r)

# Example
```julia
# EBV from 5 lactation records (repeatability = 0.5)
ebv = estimated_breeding_value([8500, 8700, 8600, 8800, 8550], 0.25, 8000, 5)
```
"""
function estimated_breeding_value(phenotypes::Vector{Float64}, h²::Float64,
                                  μ::Float64, repeatability::Float64 = h²)
    n = length(phenotypes)
    P̄ = mean(phenotypes)

    # Regression coefficient (accuracy squared)
    b = n * h² / (1 + (n - 1) * repeatability)

    return b * (P̄ - μ)
end

"""
    ebv_from_progeny(progeny_mean::Float64, μ::Float64, n_progeny::Int,
                     h²::Float64) -> NamedTuple

Estimate breeding value from progeny performance.

# Formula
EBV = 2 × [n / (n + (4-h²)/h²)] × (P̄_progeny - μ)

# Returns
Named tuple with:
- `ebv`: Estimated breeding value
- `accuracy`: Accuracy of estimation

# Notes
Progeny testing is especially valuable for:
- Sex-limited traits (e.g., milk yield in bulls)
- Carcass traits
- Low heritability traits
"""
function ebv_from_progeny(progeny_mean::Float64, μ::Float64, n_progeny::Int, h²::Float64)
    @assert n_progeny > 0 "Must have at least one progeny"
    @assert 0 < h² ≤ 1 "Heritability must be in (0, 1]"

    # Regression coefficient
    k = (4 - h²) / h²
    b = 2 * n_progeny / (n_progeny + k)

    ebv = b * (progeny_mean - μ)
    accuracy = sqrt(n_progeny / (n_progeny + k))

    return (ebv = ebv, accuracy = accuracy)
end

"""
    accuracy(r²::Float64) -> Float64

Calculate EBV accuracy from reliability.

# Formula
r = √r²

# Interpretation
- r < 0.5: Low accuracy (limited information)
- 0.5 ≤ r < 0.7: Moderate accuracy
- 0.7 ≤ r < 0.9: High accuracy
- r ≥ 0.9: Very high accuracy (extensive progeny testing)
"""
accuracy(r²::Float64) = sqrt(r²)

"""
    reliability(accuracy::Float64) -> Float64

Calculate reliability from EBV accuracy.
r² = accuracy²
"""
reliability(acc::Float64) = acc^2

"""
    prediction_error_variance(σ²_A::Float64, accuracy::Float64) -> Float64

Calculate the prediction error variance (PEV) for an EBV.

# Formula
PEV = (1 - r²) × σ²_A

# Notes
PEV represents the uncertainty in the EBV estimate.
Standard error of EBV = √PEV
"""
function prediction_error_variance(σ²_A::Float64, accuracy::Float64)
    r² = accuracy^2
    return (1 - r²) * σ²_A
end

# =============================================================================
# RELATIONSHIP MATRICES
# =============================================================================

"""
    numerator_relationship_matrix(pedigree::DataFrame) -> Matrix{Float64}

Compute the numerator relationship matrix (A matrix) from pedigree.

# Arguments
- `pedigree`: DataFrame with columns [:id, :sire, :dam]
              Use 0 or missing for unknown parents

# Returns
- A: n×n symmetric matrix where A[i,j] = 2 × kinship coefficient

# Algorithm
Uses the tabular method (Henderson, 1976):
1. Animals must be sorted such that parents appear before progeny
2. For each animal i with parents s and d:
   - A[i,i] = 1 + F[i] = 1 + 0.5 × A[s,d]
   - A[i,j] = 0.5 × (A[j,s] + A[j,d]) for j < i

# Computational Complexity
- Time: O(n²) where n is the number of animals
- Space: O(n²) for the full matrix

# Example
```julia
ped = DataFrame(
    id = [1, 2, 3, 4],
    sire = [0, 0, 1, 1],
    dam = [0, 0, 2, 2]
)
A = numerator_relationship_matrix(ped)
```
"""
function numerator_relationship_matrix(pedigree::DataFrame)
    n = nrow(pedigree)
    A = zeros(n, n)

    # Convert to integer indices (0 for unknown parents)
    id_map = Dict(pedigree.id[i] => i for i in 1:n)

    for i in 1:n
        # Get parent indices
        sire_id = pedigree.sire[i]
        dam_id = pedigree.dam[i]

        s = (sire_id == 0 || ismissing(sire_id)) ? 0 : get(id_map, sire_id, 0)
        d = (dam_id == 0 || ismissing(dam_id)) ? 0 : get(id_map, dam_id, 0)

        # Diagonal element: 1 + inbreeding coefficient
        if s > 0 && d > 0
            A[i, i] = 1.0 + 0.5 * A[s, d]
        else
            A[i, i] = 1.0
        end

        # Off-diagonal elements
        for j in 1:(i-1)
            if s > 0 && d > 0
                A[i, j] = 0.5 * (A[j, s] + A[j, d])
            elseif s > 0
                A[i, j] = 0.5 * A[j, s]
            elseif d > 0
                A[i, j] = 0.5 * A[j, d]
            else
                A[i, j] = 0.0
            end
            A[j, i] = A[i, j]  # Symmetric
        end
    end

    return A
end

"""
    inverse_numerator_relationship(pedigree::DataFrame) -> SparseMatrixCSC{Float64}

Compute the inverse of the numerator relationship matrix directly.

# Algorithm
Henderson's rules (1976) for direct computation of A⁻¹:
- Much more efficient than computing A then inverting
- Results in a sparse matrix

# Returns
Sparse A⁻¹ matrix

# Notes
The inverse A⁻¹ is sparse with at most 9n non-zero elements,
making this method O(n) rather than O(n³) for explicit inversion.
"""
function inverse_numerator_relationship(pedigree::DataFrame)
    n = nrow(pedigree)

    # Build sparse matrix using triplets
    I = Int[]
    J = Int[]
    V = Float64[]

    id_map = Dict(pedigree.id[i] => i for i in 1:n)

    for i in 1:n
        sire_id = pedigree.sire[i]
        dam_id = pedigree.dam[i]

        s = (sire_id == 0 || ismissing(sire_id)) ? 0 : get(id_map, sire_id, 0)
        d = (dam_id == 0 || ismissing(dam_id)) ? 0 : get(id_map, dam_id, 0)

        # Compute Mendelian sampling variance
        if s > 0 && d > 0
            # Both parents known: compute inbreeding of parents
            F_s = 0.0  # Would need full A matrix for this
            F_d = 0.0
            α = 1.0 / (0.5 - 0.25 * (F_s + F_d))
        elseif s > 0 || d > 0
            # One parent known
            α = 4.0 / 3.0
        else
            # Both parents unknown
            α = 1.0
        end

        # Add contributions to A⁻¹
        # Diagonal for animal i
        push!(I, i); push!(J, i); push!(V, α)

        # Sire contributions
        if s > 0
            push!(I, i); push!(J, s); push!(V, -α/2)
            push!(I, s); push!(J, i); push!(V, -α/2)
            push!(I, s); push!(J, s); push!(V, α/4)
        end

        # Dam contributions
        if d > 0
            push!(I, i); push!(J, d); push!(V, -α/2)
            push!(I, d); push!(J, i); push!(V, -α/2)
            push!(I, d); push!(J, d); push!(V, α/4)
        end

        # Sire-dam covariance
        if s > 0 && d > 0
            push!(I, s); push!(J, d); push!(V, α/4)
            push!(I, d); push!(J, s); push!(V, α/4)
        end
    end

    return sparse(I, J, V, n, n)
end

"""
    genomic_relationship_matrix(genotypes::Matrix{Int}; method::Symbol = :vanraden1)

Compute the genomic relationship matrix (G matrix) from SNP genotypes.

# Arguments
- `genotypes`: n_animals × n_markers matrix with values {0, 1, 2}
- `method`: :vanraden1 (default), :vanraden2, or :yang

# VanRaden Method 1 (2008)
G = ZZ' / (2 × Σ p_j(1-p_j))

where Z is centered and scaled genotype matrix.

# Returns
- G: n×n genomic relationship matrix

# Example
```julia
# 100 animals, 10000 SNPs
geno = rand(0:2, 100, 10000)
G = genomic_relationship_matrix(geno)
```
"""
function genomic_relationship_matrix(genotypes::Matrix{Int}; method::Symbol = :vanraden1)
    n, m = size(genotypes)
    M = Float64.(genotypes)

    # Compute allele frequencies
    p = vec(mean(M, dims=1)) ./ 2

    if method == :vanraden1
        # Center genotypes: Z = M - 2p
        Z = M .- 2 .* p'

        # Scale factor
        scale = 2 * sum(p .* (1 .- p))

        # Compute G
        G = (Z * Z') ./ scale

    elseif method == :vanraden2
        # Individual SNP scaling
        Z = zeros(n, m)
        for j in 1:m
            pj = p[j]
            if pj > 0 && pj < 1
                Z[:, j] = (M[:, j] .- 2*pj) / sqrt(2*pj*(1-pj))
            end
        end
        G = (Z * Z') ./ m

    elseif method == :yang
        # Yang et al. (2010) method
        G = zeros(n, n)
        for j in 1:m
            pj = p[j]
            if pj > 0 && pj < 1
                for i in 1:n
                    G[i, i] += (M[i, j]^2 - (1 + 2*pj)*M[i, j] + 2*pj^2) / (2*pj*(1-pj))
                    for k in (i+1):n
                        Gij = (M[i, j] - 2*pj) * (M[k, j] - 2*pj) / (2*pj*(1-pj))
                        G[i, k] += Gij
                        G[k, i] += Gij
                    end
                end
            end
        end
        G ./= m
        # Adjust diagonal
        for i in 1:n
            G[i, i] = 1 + G[i, i]
        end
    else
        error("Unknown method: $method. Use :vanraden1, :vanraden2, or :yang")
    end

    return G
end

"""
    blend_relationship_matrices(A::Matrix{Float64}, G::Matrix{Float64};
                                α::Float64 = 0.95, β::Float64 = 0.05)

Blend pedigree and genomic relationship matrices for single-step GBLUP.

# Formula
H = α × G + β × A

# Notes
Blending helps with:
- Numerical stability (G may not be positive definite)
- Connecting genomic and pedigree information
- Accounting for incomplete marker coverage
"""
function blend_relationship_matrices(A::Matrix{Float64}, G::Matrix{Float64};
                                     α::Float64 = 0.95, β::Float64 = 0.05)
    @assert size(A) == size(G) "Matrices must have same dimensions"
    @assert α + β ≈ 1.0 "Weights should sum to 1"
    return α .* G .+ β .* A
end

# =============================================================================
# INBREEDING AND EFFECTIVE POPULATION SIZE
# =============================================================================

"""
    inbreeding_coefficient(A::Matrix{Float64}, i::Int) -> Float64

Extract inbreeding coefficient for individual i from the A matrix.

# Formula
F[i] = A[i,i] - 1

# Interpretation
- F = 0: Non-inbred
- F = 0.25: Offspring of full-sibs
- F = 0.5: Offspring of parent-offspring mating
"""
inbreeding_coefficient(A::Matrix{Float64}, i::Int) = A[i, i] - 1.0

"""
    inbreeding_coefficients(A::Matrix{Float64}) -> Vector{Float64}

Extract all inbreeding coefficients from the A matrix.
"""
inbreeding_coefficients(A::Matrix{Float64}) = diag(A) .- 1.0

"""
    inbreeding_rate(F_t::Float64, F_t1::Float64) -> Float64

Calculate the rate of inbreeding between generations.

# Formula
ΔF = (F_t - F_{t-1}) / (1 - F_{t-1})

# Notes
ΔF should typically be kept below 0.5-1% per generation
to avoid inbreeding depression and maintain genetic diversity.
"""
function inbreeding_rate(F_t::Float64, F_t1::Float64)
    @assert F_t1 < 1.0 "Previous inbreeding coefficient must be < 1"
    return (F_t - F_t1) / (1 - F_t1)
end

"""
    effective_population_size(ΔF::Float64) -> Float64

Calculate effective population size from rate of inbreeding.

# Formula
Ne = 1 / (2 × ΔF)

# Guidelines
- Ne > 100: Sustainable long-term (FAO recommendation)
- Ne > 50: Minimum for avoiding inbreeding depression
- Ne < 50: Risk of genetic erosion
"""
function effective_population_size(ΔF::Float64)
    @assert ΔF > 0 "Rate of inbreeding must be positive"
    return 1.0 / (2 * ΔF)
end

"""
    effective_population_size(n_males::Int, n_females::Int) -> Float64

Calculate effective population size from number of breeding animals.

# Formula
Ne = (4 × Nm × Nf) / (Nm + Nf)

# Example
```julia
# 10 bulls and 200 cows
Ne = effective_population_size(10, 200)  # Returns ~38
```
"""
function effective_population_size(n_males::Int, n_females::Int)
    @assert n_males > 0 && n_females > 0 "Must have at least one of each sex"
    return 4 * n_males * n_females / (n_males + n_females)
end

"""
    effective_population_size_variance(n::Int, var_family::Float64) -> Float64

Calculate Ne accounting for variance in family size.

# Formula
Ne = (4N - 4) / (2 + σ²_k)

where σ²_k is the variance in family size.

# Notes
Unequal family sizes reduce Ne below the ideal value.
"""
function effective_population_size_variance(n::Int, var_family::Float64)
    @assert n > 1 "Population must have more than one individual"
    @assert var_family ≥ 0 "Variance must be non-negative"
    return (4 * n - 4) / (2 + var_family)
end

# =============================================================================
# GENETIC MERIT CALCULATIONS
# =============================================================================

"""
    mendelian_sampling(parent1_bv::Float64, parent2_bv::Float64,
                      σ²_A::Float64, F_parents::Float64 = 0.0) -> Float64

Generate Mendelian sampling deviation for an offspring.

# Formula
MS ~ N(0, 0.5 × σ²_A × (1 - 0.5 × (F_s + F_d)))

# Arguments
- `parent1_bv`: Breeding value of first parent
- `parent2_bv`: Breeding value of second parent
- `σ²_A`: Additive genetic variance
- `F_parents`: Average inbreeding coefficient of parents

# Returns
- True breeding value of offspring: 0.5×(BV₁ + BV₂) + MS
"""
function mendelian_sampling(parent1_bv::Float64, parent2_bv::Float64,
                           σ²_A::Float64, F_parents::Float64 = 0.0)
    # Mendelian sampling variance
    ms_var = 0.5 * σ²_A * (1 - F_parents)
    ms_var = max(ms_var, 0.0)  # Ensure non-negative

    # Offspring breeding value
    parent_mean = 0.5 * (parent1_bv + parent2_bv)
    ms_deviation = randn() * sqrt(ms_var)

    return parent_mean + ms_deviation
end

"""
    parent_average(sire_ebv::Float64, dam_ebv::Float64) -> Float64

Calculate parent average EBV.

# Formula
PA = 0.5 × (EBV_sire + EBV_dam)

# Notes
Parent average is used as the initial EBV for young animals
before their own performance or progeny data is available.
"""
parent_average(sire_ebv::Float64, dam_ebv::Float64) = 0.5 * (sire_ebv + dam_ebv)

"""
    genetic_trend(ebv_by_year::Dict{Int, Vector{Float64}}) -> NamedTuple

Calculate genetic trend from annual EBV averages.

# Returns
Named tuple with:
- `years`: Vector of years
- `means`: Mean EBV by year
- `trend`: Linear regression slope (genetic gain per year)
- `r_squared`: Coefficient of determination
"""
function genetic_trend(ebv_by_year::Dict{Int, Vector{Float64}})
    years = sort(collect(keys(ebv_by_year)))
    means = [mean(ebv_by_year[y]) for y in years]

    # Linear regression
    x = Float64.(years)
    y = means
    x_mean = mean(x)
    y_mean = mean(y)

    slope = sum((x .- x_mean) .* (y .- y_mean)) / sum((x .- x_mean).^2)
    intercept = y_mean - slope * x_mean

    # R-squared
    y_pred = slope .* x .+ intercept
    ss_res = sum((y .- y_pred).^2)
    ss_tot = sum((y .- y_mean).^2)
    r_squared = 1 - ss_res / ss_tot

    return (years = years, means = means, trend = slope, r_squared = r_squared)
end

# =============================================================================
# MULTI-TRAIT GENETIC PARAMETERS
# =============================================================================

"""
    construct_G_matrix(h2::Vector{Float64}, σ²_P::Vector{Float64},
                      rg::Matrix{Float64}) -> Matrix{Float64}

Construct the genetic covariance matrix from heritabilities,
phenotypic variances, and genetic correlations.

# Arguments
- `h2`: Vector of heritabilities
- `σ²_P`: Vector of phenotypic variances
- `rg`: Genetic correlation matrix

# Returns
- G: Genetic covariance matrix
"""
function construct_G_matrix(h2::Vector{Float64}, σ²_P::Vector{Float64},
                           rg::Matrix{Float64})
    n = length(h2)
    @assert length(σ²_P) == n "Dimension mismatch"
    @assert size(rg) == (n, n) "Correlation matrix dimension mismatch"

    # Genetic variances
    σ²_A = h2 .* σ²_P
    σ_A = sqrt.(σ²_A)

    # Convert correlations to covariances
    G = zeros(n, n)
    for i in 1:n, j in 1:n
        G[i, j] = rg[i, j] * σ_A[i] * σ_A[j]
    end

    return G
end

"""
    validate_genetic_parameters(G::Matrix{Float64}, P::Matrix{Float64}) -> Bool

Validate that genetic parameters are biologically plausible.

# Checks
1. Matrices are symmetric
2. Matrices are positive definite
3. Heritabilities are in [0, 1]
4. Correlations are in [-1, 1]
"""
function validate_genetic_parameters(G::Matrix{Float64}, P::Matrix{Float64})
    # Check symmetry
    if !issymmetric(G) || !issymmetric(P)
        @warn "Covariance matrices are not symmetric"
        return false
    end

    # Check positive definiteness
    if !isposdef(G)
        @warn "G matrix is not positive definite"
        return false
    end
    if !isposdef(P)
        @warn "P matrix is not positive definite"
        return false
    end

    # Check heritabilities
    h2 = diag(G) ./ diag(P)
    if any(h2 .< 0) || any(h2 .> 1)
        @warn "Heritabilities outside [0, 1] range"
        return false
    end

    # Check correlations
    rg = genetic_correlation_matrix(G)
    if any(abs.(rg) .> 1.001)  # Small tolerance for numerical error
        @warn "Genetic correlations outside [-1, 1] range"
        return false
    end

    return true
end

"""
    bending(G::Matrix{Float64}; min_eigenvalue::Float64 = 0.0001) -> Matrix{Float64}

Apply bending procedure to make a matrix positive definite.

# Algorithm
1. Compute eigendecomposition: G = VΛV'
2. Replace negative eigenvalues with min_eigenvalue
3. Reconstruct: G_bent = VΛ_bentV'
4. Rescale to preserve variances

# Notes
Used when estimated covariance matrices are non-positive definite
due to sampling error or estimation issues.
"""
function bending(G::Matrix{Float64}; min_eigenvalue::Float64 = 0.0001)
    # Eigendecomposition
    F = eigen(Symmetric(G))
    λ = F.values
    V = F.vectors

    # Store original variances
    orig_var = diag(G)

    # Replace negative eigenvalues
    λ_bent = max.(λ, min_eigenvalue)

    # Reconstruct
    G_bent = V * Diagonal(λ_bent) * V'

    # Rescale to preserve variances
    scale = sqrt.(orig_var ./ diag(G_bent))
    D = Diagonal(scale)
    G_bent = D * G_bent * D

    return G_bent
end
