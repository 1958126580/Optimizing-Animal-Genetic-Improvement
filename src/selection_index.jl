# =============================================================================
# SELECTION INDEX THEORY AND METHODS
# =============================================================================
#
# This module implements multi-trait selection index methods from Chapter 7 of
# "Optimizing Animal Genetic Improvement" by Wilton, Quinton, and Quinton.
#
# Key concepts:
#   - Classical selection index (Hazel, 1943; Henderson, 1963)
#   - Restricted selection indices
#   - Desired gains indices
#   - Optimal contribution selection
#   - Multi-trait BLUP
#
# The selection index is the cornerstone of modern breeding programs,
# allowing simultaneous improvement of multiple traits while accounting
# for genetic correlations and economic weights.
#
# Matrix notation:
#   P: Phenotypic covariance matrix (m×m, traits in index)
#   G: Genetic covariance matrix between index traits and objective traits
#   a: Economic weights vector
#   b: Index weights (selection coefficients)
#   I: Selection index value = b'y
#   H: Aggregate genotype (breeding objective) = a'u
# =============================================================================

# =============================================================================
# CLASSICAL SELECTION INDEX
# =============================================================================

"""
    selection_index_weights(P::Matrix{Float64}, G::Matrix{Float64},
                           a::Vector{Float64}) -> Vector{Float64}

Calculate optimal selection index weights using the classical equation.

# Mathematical Derivation
The selection index I = b'y maximizes the correlation between I and H = a'u.
Maximizing r_IH is equivalent to minimizing E[(H - I)²].

Taking derivatives and setting to zero:
∂/∂b E[(H - I)²] = 0
=> Pb = Ga
=> b = P⁻¹Ga

# Arguments
- `P`: Phenotypic covariance matrix (m×m) for traits in the index
- `G`: Genetic covariance matrix (m×n) between index traits and objective traits
       If selection and objective traits are the same, G is the genetic
       covariance matrix (m×m)
- `a`: Economic weights vector (n×1)

# Returns
- b: Optimal index weights (m×1)

# Example
```julia
# 3 traits, same in index and objective
P = [100.0 20.0 -10.0;
     20.0 64.0 5.0;
     -10.0 5.0 36.0]
G = [30.0 8.0 -3.0;
     8.0 16.0 2.0;
     -3.0 2.0 12.0]
a = [10.0, -2.0, 5.0]

b = selection_index_weights(P, G, a)
```

# Theory Reference
- Hazel, L.N. (1943). The genetic basis for constructing selection indexes.
  Genetics 28:476-490.
- Henderson, C.R. (1963). Selection index and expected genetic advance.
  Statistical Genetics and Plant Breeding, NAS-NRC 982:141-163.
"""
function selection_index_weights(P::Matrix{Float64}, G::Matrix{Float64},
                                 a::Vector{Float64})
    m = size(P, 1)  # Number of index traits
    n = length(a)   # Number of objective traits

    @assert size(P, 2) == m "P must be square"
    @assert size(G, 1) == m "G rows must match P dimension"
    @assert size(G, 2) == n "G columns must match length of a"
    @assert isposdef(P) "P must be positive definite"

    # Solve the index equation: Pb = Ga => b = P⁻¹Ga
    # Using backslash for numerical stability
    b = P \ (G * a)

    return b
end

"""
    construct_selection_index(params::GeneticParameters, weights::EconomicWeights;
                             selection_intensity::Float64 = 1.4)

Construct a complete selection index with response predictions.

# Arguments
- `params`: Genetic parameter structure (G and P matrices)
- `weights`: Economic weights structure
- `selection_intensity`: Expected selection intensity (default 1.4 ≈ top 20%)

# Returns
- SelectionIndex structure with weights, accuracy, and predicted response

# Notes
Assumes selection traits and objective traits are identical.
"""
function construct_selection_index(params::GeneticParameters, weights::EconomicWeights;
                                   selection_intensity::Float64 = 1.4)
    @assert length(weights.values) == size(params.G, 1) "Weights must match number of traits"

    return SelectionIndex(params.G, params.P, weights.values;
                          selection_intensity = selection_intensity)
end

"""
    index_accuracy(b::Vector{Float64}, P::Matrix{Float64},
                  G::Matrix{Float64}, a::Vector{Float64}) -> Float64

Calculate the accuracy of the selection index.

# Formula
r_IH = √(b'Pb) / √(a'Ga)
     = √(a'GP⁻¹Ga) / √(a'Ga)

# Interpretation
- r_IH = 1.0: Perfect prediction of breeding objective
- r_IH < 0.5: Low accuracy, limited information
- r_IH > 0.7: High accuracy

# The square of accuracy (r²_IH) is the coefficient of determination,
# representing the proportion of variance in H explained by I.
"""
function index_accuracy(b::Vector{Float64}, P::Matrix{Float64},
                       G::Matrix{Float64}, a::Vector{Float64})
    # Variance of index: Var(I) = b'Pb
    var_I = dot(b, P * b)

    # Variance of breeding objective: Var(H) = a'Ga
    # Note: G here should be the genetic covariance matrix for objective traits
    var_H = dot(a, G * a)

    @assert var_I ≥ 0 "Variance of index must be non-negative"
    @assert var_H > 0 "Variance of breeding objective must be positive"

    return sqrt(var_I) / sqrt(var_H)
end

"""
    index_value(phenotypes::Vector{Float64}, b::Vector{Float64},
               means::Vector{Float64} = zeros(length(b))) -> Float64

Calculate selection index value for an individual.

# Formula
I = b'(y - μ) = Σ bᵢ(yᵢ - μᵢ)

# Arguments
- `phenotypes`: Vector of phenotypic values
- `b`: Index weights
- `means`: Population means (defaults to zero if already centered)

# Returns
- Index value (I)
"""
function index_value(phenotypes::Vector{Float64}, b::Vector{Float64},
                    means::Vector{Float64} = zeros(length(b)))
    @assert length(phenotypes) == length(b) == length(means) "Dimension mismatch"
    return dot(b, phenotypes .- means)
end

"""
    predict_genetic_response(b::Vector{Float64}, G::Matrix{Float64},
                            P::Matrix{Float64}, selection_intensity::Float64)

Predict genetic response for each trait from selection on the index.

# Formula
ΔGⱼ = i × Cov(Gⱼ, I) / σᵢ = i × (Gb)ⱼ / √(b'Pb)

Where:
- i: Selection intensity
- Cov(Gⱼ, I): Genetic covariance between trait j and index
- σᵢ: Standard deviation of index

# Returns
- Vector of predicted responses per trait per generation
"""
function predict_genetic_response(b::Vector{Float64}, G::Matrix{Float64},
                                  P::Matrix{Float64}, selection_intensity::Float64)
    # Standard deviation of index
    σ_I = sqrt(dot(b, P * b))

    # Genetic covariance between each trait and index
    cov_G_I = G * b

    # Response per trait
    response = selection_intensity .* cov_G_I ./ σ_I

    return response
end

"""
    correlated_response(b::Vector{Float64}, G::Matrix{Float64}, P::Matrix{Float64},
                       selection_intensity::Float64, trait_index::Int) -> Float64

Calculate correlated response in a specific trait.

# Use Case
When selecting on an index, what is the expected change in a trait
that may or may not be directly in the index?
"""
function correlated_response(b::Vector{Float64}, G::Matrix{Float64}, P::Matrix{Float64},
                            selection_intensity::Float64, trait_index::Int)
    σ_I = sqrt(dot(b, P * b))
    cov_G_I = dot(G[trait_index, :], b)
    return selection_intensity * cov_G_I / σ_I
end

"""
    response_to_selection(index::SelectionIndex, selection_intensity::Float64,
                         generation_interval::Float64, n_generations::Int = 10)

Compute complete selection response predictions.

# Returns
SelectionResponse structure with:
- Per generation response
- Per year response
- Cumulative response over generations
"""
function response_to_selection(index::SelectionIndex, selection_intensity::Float64,
                              generation_interval::Float64, n_generations::Int = 10)
    # Response per generation
    per_gen = predict_genetic_response(index.b, index.G, index.P, selection_intensity)

    # Aggregate response
    aggregate = selection_intensity * sqrt(dot(index.b, index.P * index.b))

    return SelectionResponse(per_gen, aggregate, generation_interval,
                            selection_intensity, n_generations)
end

# =============================================================================
# RESTRICTED SELECTION INDEX
# =============================================================================

"""
    restricted_index(P::Matrix{Float64}, G::Matrix{Float64}, a::Vector{Float64},
                    restrictions::Vector{Int}; zero_response::Bool = true)

Construct a restricted selection index where certain traits are constrained.

# Types of Restrictions
1. Zero response: Trait mean should not change (ΔG = 0)
2. Proportional response: Response should be proportion of another trait

# Mathematical Formulation
For zero response restrictions on traits in set R:
    maximize r_IH subject to E[ΔGⱼ] = 0 for j ∈ R

Solution uses Lagrange multipliers:
    [P  C'] [b]   [Ga]
    [C  0 ] [λ] = [0 ]

Where C is the restriction matrix (rows of G for restricted traits).

# Arguments
- `P`, `G`, `a`: Standard index matrices
- `restrictions`: Indices of traits to restrict
- `zero_response`: If true, restrict to zero change (default)

# Returns
Named tuple with:
- `b`: Restricted index weights
- `accuracy`: Index accuracy under restrictions
- `response`: Predicted response vector

# Example
```julia
# Restrict third trait (e.g., maintain fertility while selecting for production)
result = restricted_index(P, G, a, [3])
```

# Reference
Kempthorne, O. and Nordskog, A.W. (1959). Restricted selection indices.
Biometrics 15:10-19.
"""
function restricted_index(P::Matrix{Float64}, G::Matrix{Float64}, a::Vector{Float64},
                         restrictions::Vector{Int}; zero_response::Bool = true)
    m = size(P, 1)
    n = length(a)
    r = length(restrictions)

    @assert all(1 .≤ restrictions .≤ m) "Restriction indices must be valid trait indices"

    if !zero_response
        # For now, only implement zero response restrictions
        @warn "Only zero response restrictions implemented; using zero response"
    end

    # Build constraint matrix C (r × m)
    # Each row of C corresponds to a restricted trait
    C = G[restrictions, :]'  # Transpose to get proper dimensions

    # Build augmented system
    # [P   C] [b]   [Ga]
    # [C'  0] [λ] = [0 ]
    augmented = zeros(m + r, m + r)
    augmented[1:m, 1:m] = P
    augmented[1:m, (m+1):end] = C
    augmented[(m+1):end, 1:m] = C'

    rhs = zeros(m + r)
    rhs[1:m] = G * a

    # Solve
    solution = augmented \ rhs
    b = solution[1:m]
    λ = solution[(m+1):end]  # Lagrange multipliers

    # Calculate accuracy and response
    σ_I = sqrt(max(0.0, dot(b, P * b)))
    var_H = dot(a, G * a)
    accuracy = σ_I / sqrt(var_H)

    # Note: accuracy will be lower than unrestricted index
    response = predict_genetic_response(b, G, P, 1.4)

    return (b = b, accuracy = accuracy, response = response, lambda = λ)
end

"""
    desired_gains_index(P::Matrix{Float64}, G::Matrix{Float64},
                       desired_gains::Vector{Float64})

Construct a desired gains selection index.

# Concept
Instead of economic weights, specify the desired genetic gains for each trait.
The index is constructed to achieve these gains in the specified proportions.

# Mathematical Formulation
Find b such that ΔG ∝ desired_gains
=> G'b ∝ desired_gains

Solution: b = P⁻¹G(G'P⁻¹G)⁻¹d
where d is the desired gains vector.

# Arguments
- `P`, `G`: Covariance matrices
- `desired_gains`: Relative desired gains per trait (will be scaled)

# Returns
Named tuple with:
- `b`: Index weights
- `predicted_gains`: Actual predicted gains (scaled)
- `accuracy`: Index accuracy

# Example
```julia
# Desire twice as much improvement in trait 1 as trait 2
desired = [2.0, 1.0, 0.5]
result = desired_gains_index(P, G, desired)
```

# Reference
Pesek, J. and Baker, R.J. (1969). Desired improvement in relation to
selection indices. Canadian Journal of Plant Science 49:803-804.
"""
function desired_gains_index(P::Matrix{Float64}, G::Matrix{Float64},
                            desired_gains::Vector{Float64})
    m = size(P, 1)
    @assert size(G) == (m, m) "G must be square and match P dimension"
    @assert length(desired_gains) == m "Desired gains must match number of traits"

    # Solve for index weights
    # b = P⁻¹G(G'P⁻¹G)⁻¹d
    P_inv = inv(P)
    P_inv_G = P_inv * G
    G_P_inv_G = G' * P_inv_G

    b = P_inv_G * (G_P_inv_G \ desired_gains)

    # Scale to achieve desired gains (approximately)
    predicted_raw = predict_genetic_response(b, G, P, 1.0)
    scale_factor = mean(desired_gains ./ (predicted_raw .+ 1e-10))

    b_scaled = b .* scale_factor
    predicted_gains = predict_genetic_response(b_scaled, G, P, 1.0)

    # Accuracy (relative to an implicit breeding objective)
    σ_I = sqrt(dot(b_scaled, P * b_scaled))
    var_implicit = dot(predicted_gains, G \ predicted_gains)
    accuracy = σ_I / sqrt(max(var_implicit, 1e-10))

    return (b = b_scaled, predicted_gains = predicted_gains, accuracy = min(accuracy, 1.0))
end

# =============================================================================
# MULTI-TRAIT BLUP
# =============================================================================

"""
    multi_trait_blup(y::Vector{Float64}, X::Matrix{Float64}, Z::Matrix{Float64},
                    R::Matrix{Float64}, G::Matrix{Float64})

Solve multi-trait mixed model equations for BLUP.

# Model
y = Xβ + Zu + e

Where:
- y: Vector of observations (concatenated across traits)
- X: Fixed effect design matrix
- Z: Random effect design matrix
- β: Fixed effects
- u: Random breeding values
- e: Residuals

# Covariance Structure
Var(u) = G ⊗ A (genetic)
Var(e) = R ⊗ I (residual)

Where ⊗ is the Kronecker product and A is the relationship matrix.

# Mixed Model Equations
[X'R⁻¹X    X'R⁻¹Z  ] [β̂]   [X'R⁻¹y]
[Z'R⁻¹X    Z'R⁻¹Z+G⁻¹] [û] = [Z'R⁻¹y]

# Arguments
- `y`: Observation vector
- `X`: Fixed effect design matrix
- `Z`: Random effect design matrix
- `R`: Residual covariance matrix (between traits)
- `G`: Genetic covariance matrix (between traits)

# Returns
Named tuple with:
- `fixed_effects`: Estimated fixed effects
- `breeding_values`: Predicted breeding values
- `accuracy`: Accuracy of predictions

# Note
This is a simplified implementation. Production use should employ
specialized BLUP software (BLUPF90, DMU, etc.) for efficiency.
"""
function multi_trait_blup(y::Vector{Float64}, X::Matrix{Float64}, Z::Matrix{Float64},
                         R::Matrix{Float64}, G::Matrix{Float64}, A::Matrix{Float64})
    n_obs = length(y)
    n_fixed = size(X, 2)
    n_random = size(Z, 2)
    n_traits = size(R, 1)

    # For simplicity, assume single-trait model per animal
    # Full multi-trait would use Kronecker products

    # Compute inverse matrices
    R_inv = inv(R)
    G_inv = inv(G)
    A_inv = inv(A)

    # Build MME coefficient matrix
    n_animals = n_random ÷ n_traits

    # Simplified: assume identity covariance structure for this demonstration
    XtRinvX = X' * X ./ R[1,1]
    XtRinvZ = X' * Z ./ R[1,1]
    ZtRinvZ = Z' * Z ./ R[1,1]
    XtRinvy = X' * y ./ R[1,1]
    ZtRinvy = Z' * y ./ R[1,1]

    # Add genetic variance to random effect equations
    # Using scalar approximation for simplicity
    lambda = R[1,1] / G[1,1]

    # Build system
    lhs_dim = n_fixed + n_random
    LHS = zeros(lhs_dim, lhs_dim)
    RHS = zeros(lhs_dim)

    LHS[1:n_fixed, 1:n_fixed] = XtRinvX
    LHS[1:n_fixed, (n_fixed+1):end] = XtRinvZ
    LHS[(n_fixed+1):end, 1:n_fixed] = XtRinvZ'
    LHS[(n_fixed+1):end, (n_fixed+1):end] = ZtRinvZ + lambda * I(n_random)

    RHS[1:n_fixed] = XtRinvy
    RHS[(n_fixed+1):end] = ZtRinvy

    # Solve
    solution = LHS \ RHS

    fixed_effects = solution[1:n_fixed]
    breeding_values = solution[(n_fixed+1):end]

    # Approximate accuracy
    # True accuracy requires PEV calculation from inverse of LHS
    accuracy_approx = sqrt(1 - lambda / (diag(LHS[(n_fixed+1):end, (n_fixed+1):end])[1] + lambda))

    return (
        fixed_effects = fixed_effects,
        breeding_values = breeding_values,
        accuracy = accuracy_approx
    )
end

"""
    genomic_blup(y::Vector{Float64}, X::Matrix{Float64}, G_matrix::Matrix{Float64},
                σ²_g::Float64, σ²_e::Float64)

Genomic BLUP (GBLUP) using genomic relationship matrix.

# Model
y = Xβ + g + e
Var(g) = G × σ²_g
Var(e) = I × σ²_e

# Arguments
- `y`: Phenotype vector
- `X`: Fixed effect design matrix
- `G_matrix`: Genomic relationship matrix
- `σ²_g`: Genetic variance
- `σ²_e`: Residual variance

# Returns
Named tuple with predicted genomic breeding values (GEBV)
"""
function genomic_blup(y::Vector{Float64}, X::Matrix{Float64}, G_matrix::Matrix{Float64},
                     σ²_g::Float64, σ²_e::Float64)
    n = length(y)
    p = size(X, 2)

    λ = σ²_e / σ²_g

    # Build MME
    XtX = X' * X
    XtG = X' * G_matrix
    GtG = G_matrix' * G_matrix
    Xty = X' * y
    Gty = G_matrix' * y

    # Modified for GBLUP
    # [X'X    X'G  ] [β̂]   [X'y]
    # [G'X    G'G+λG⁻¹] [ĝ] = [G'y]

    # For efficiency, use alternative formulation
    # V = G×σ²_g + I×σ²_e
    V = G_matrix .* σ²_g .+ I(n) .* σ²_e
    V_inv = inv(V)

    # GLS for fixed effects
    β_hat = (X' * V_inv * X) \ (X' * V_inv * y)

    # GEBV
    residual = y .- X * β_hat
    gebv = σ²_g .* G_matrix * V_inv * residual

    # Reliability
    C_inv = inv([X'*V_inv*X X'*V_inv*G_matrix*σ²_g;
                 σ²_g*G_matrix'*V_inv*X σ²_g*G_matrix'*V_inv*G_matrix*σ²_g + σ²_g*I(n)])

    # Diagonal of PEV block
    PEV = diag(C_inv[(p+1):end, (p+1):end])
    reliability = 1.0 .- PEV ./ σ²_g

    return (
        fixed_effects = β_hat,
        gebv = gebv,
        reliability = reliability,
        accuracy = sqrt.(max.(reliability, 0.0))
    )
end

# =============================================================================
# OPTIMAL CONTRIBUTION SELECTION
# =============================================================================

"""
    optimal_contribution(EBV::Vector{Float64}, A::Matrix{Float64},
                        max_ΔF::Float64, n_offspring::Int)

Calculate optimal genetic contributions using Meuwissen's method.

# Objective
Maximize genetic gain while constraining inbreeding rate.

# Optimization Problem
maximize: c'EBV
subject to: c'Ac ≤ constraint (derived from ΔF)
           Σc = 1 (contributions sum to 1)
           c ≥ 0 (non-negative contributions)

# Arguments
- `EBV`: Vector of estimated breeding values
- `A`: Numerator relationship matrix
- `max_ΔF`: Maximum allowed rate of inbreeding per generation
- `n_offspring`: Total number of offspring to produce

# Returns
Named tuple with:
- `contributions`: Optimal contribution from each candidate
- `n_matings`: Number of matings per candidate
- `expected_merit`: Expected genetic merit of offspring
- `expected_ΔF`: Expected inbreeding rate

# Reference
Meuwissen, T.H.E. (1997). Maximizing the response of selection with a
predefined rate of inbreeding. J. Anim. Sci. 75:934-940.
"""
function optimal_contribution(EBV::Vector{Float64}, A::Matrix{Float64},
                              max_ΔF::Float64, n_offspring::Int)
    n = length(EBV)

    # Target average relationship from ΔF constraint
    # ΔF ≈ (c'Ac) / 2 when starting from non-inbred base
    max_avg_relationship = 2 * max_ΔF

    # Use JuMP for optimization
    model = Model()

    # Set a simple solver (will need to add solver in production)
    # For now, use simple iterative approach

    # Lagrangian approach (simplified)
    # L = -c'EBV + λ₁(c'Ac - constraint) + λ₂(Σc - 1)

    # Iterative solution
    c = ones(n) / n  # Start with equal contributions
    λ = 1.0  # Initial Lagrange multiplier

    for iter in 1:100
        # Gradient of Lagrangian with respect to c
        grad = -EBV .+ 2 * λ * A * c

        # Project gradient (maintain simplex constraint)
        grad_proj = grad .- mean(grad)

        # Update step
        step_size = 0.1 / sqrt(iter)
        c_new = c .- step_size .* grad_proj

        # Project to non-negative simplex
        c_new = max.(c_new, 0.0)
        c_new = c_new ./ sum(c_new)

        # Update λ based on constraint violation
        current_relationship = dot(c_new, A * c_new)
        λ = λ + 0.01 * (current_relationship - max_avg_relationship)
        λ = max(λ, 0.0)

        c = c_new

        # Check convergence
        if norm(grad_proj) < 1e-6
            break
        end
    end

    # Calculate results
    expected_merit = dot(c, EBV)
    expected_relationship = dot(c, A * c)
    expected_ΔF = expected_relationship / 2

    # Convert to number of matings
    n_matings = round.(Int, c .* n_offspring)

    # Adjust to ensure total is correct
    diff = n_offspring - sum(n_matings)
    if diff != 0
        # Add/subtract from highest contributor
        max_idx = argmax(c)
        n_matings[max_idx] += diff
    end

    return (
        contributions = c,
        n_matings = n_matings,
        expected_merit = expected_merit,
        expected_ΔF = expected_ΔF
    )
end

"""
    mate_allocation(sires::Vector{Int}, dams::Vector{Int},
                   sire_EBV::Vector{Float64}, dam_EBV::Vector{Float64},
                   A::Matrix{Float64}; max_matings_per_sire::Int = 50)

Allocate matings to minimize inbreeding while maximizing genetic merit.

# Objective
Assign each dam to a sire to:
1. Maximize expected offspring merit
2. Minimize expected offspring inbreeding

# Algorithm
Uses linear assignment problem formulation.

# Arguments
- `sires`, `dams`: Indices of selected sires and dams
- `sire_EBV`, `dam_EBV`: EBVs of sires and dams
- `A`: Relationship matrix (full pedigree)
- `max_matings_per_sire`: Maximum matings per sire

# Returns
DataFrame with mating allocations
"""
function mate_allocation(sires::Vector{Int}, dams::Vector{Int},
                        sire_EBV::Vector{Float64}, dam_EBV::Vector{Float64},
                        A::Matrix{Float64}; max_matings_per_sire::Int = 50,
                        inbreeding_weight::Float64 = 10.0)
    n_sires = length(sires)
    n_dams = length(dams)

    # Build benefit matrix (offspring merit - penalty for inbreeding)
    benefit = zeros(n_sires, n_dams)

    for i in 1:n_sires
        for j in 1:n_dams
            # Expected offspring EBV
            offspring_ebv = 0.5 * (sire_EBV[i] + dam_EBV[j])

            # Expected offspring inbreeding (from relationship of parents)
            offspring_F = 0.5 * A[sires[i], dams[j]]

            # Benefit with inbreeding penalty
            benefit[i, j] = offspring_ebv - inbreeding_weight * offspring_F
        end
    end

    # Simple greedy assignment (production would use Hungarian algorithm)
    assignments = zeros(Int, n_dams)
    sire_matings = zeros(Int, n_sires)

    for _ in 1:n_dams
        # Find best unassigned (dam, sire) pair
        best_benefit = -Inf
        best_dam = 0
        best_sire = 0

        for j in 1:n_dams
            if assignments[j] == 0
                for i in 1:n_sires
                    if sire_matings[i] < max_matings_per_sire
                        if benefit[i, j] > best_benefit
                            best_benefit = benefit[i, j]
                            best_dam = j
                            best_sire = i
                        end
                    end
                end
            end
        end

        if best_dam > 0
            assignments[best_dam] = best_sire
            sire_matings[best_sire] += 1
        end
    end

    # Build results
    results = DataFrame(
        dam_id = dams,
        sire_id = sires[assignments],
        dam_EBV = dam_EBV,
        sire_EBV = sire_EBV[assignments],
        expected_offspring_EBV = 0.5 .* (dam_EBV .+ sire_EBV[assignments]),
        expected_offspring_F = [0.5 * A[sires[assignments[j]], dams[j]] for j in 1:n_dams]
    )

    return results
end

# =============================================================================
# INDEX COMPARISONS AND UTILITIES
# =============================================================================

"""
    compare_indices(indices::Vector{SelectionIndex}, names::Vector{String})

Compare multiple selection indices.

# Returns
DataFrame with comparison metrics:
- Accuracy
- Response per trait
- Relative efficiency
"""
function compare_indices(indices::Vector{SelectionIndex}, names::Vector{String})
    n_indices = length(indices)
    @assert length(names) == n_indices "Names must match number of indices"

    # Use first index as baseline
    baseline_response = indices[1].aggregate_response

    results = DataFrame(
        name = names,
        accuracy = [idx.accuracy for idx in indices],
        aggregate_response = [idx.aggregate_response for idx in indices],
        relative_efficiency = [idx.aggregate_response / baseline_response for idx in indices]
    )

    return results
end

"""
    index_correlation(idx1::SelectionIndex, idx2::SelectionIndex,
                     P::Matrix{Float64}) -> Float64

Calculate correlation between two selection indices.

# Formula
r = (b₁'Pb₂) / √(b₁'Pb₁ × b₂'Pb₂)
"""
function index_correlation(idx1::SelectionIndex, idx2::SelectionIndex,
                          P::Matrix{Float64})
    cov_12 = dot(idx1.b, P * idx2.b)
    var_1 = dot(idx1.b, P * idx1.b)
    var_2 = dot(idx2.b, P * idx2.b)

    return cov_12 / sqrt(var_1 * var_2)
end

"""
    relative_efficiency(idx1::SelectionIndex, idx2::SelectionIndex) -> Float64

Calculate relative efficiency of index 1 compared to index 2.

# Formula
RE = r_IH(1) / r_IH(2)

# Interpretation
- RE > 1: Index 1 is more efficient
- RE < 1: Index 2 is more efficient
- RE = 1: Indices are equally efficient
"""
function relative_efficiency(idx1::SelectionIndex, idx2::SelectionIndex)
    return idx1.accuracy / idx2.accuracy
end
