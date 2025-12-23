# =============================================================================
# ALLELE FLOW AND LONG-TERM PREDICTION
# =============================================================================
#
# This module implements gene flow modeling and long-term genetic prediction
# from Chapter 8 of "Optimizing Animal Genetic Improvement".
#
# Key concepts:
#   - Gene flow matrices
#   - Genetic contribution tracking
#   - Long-term selection response
#   - Discounted genetic gain
#   - Population genetic dynamics
#
# Gene flow methodology tracks how genetic material propagates through
# breeding structures over time, enabling prediction of:
#   - Cumulative genetic improvement
#   - Gene frequencies over generations
#   - Economic returns from genetic investment
#
# Reference:
# Hill, W.G. (1974). Prediction and evaluation of response to selection
# with overlapping generations. Anim. Prod. 18:117-139.
# =============================================================================

# =============================================================================
# GENE FLOW MATRICES
# =============================================================================

"""
    gene_flow_matrix(age_structure::HerdDynamics, selection_paths::Dict)

Construct the gene flow (transition) matrix for a breeding population.

# Theory
The gene flow matrix P describes how genetic material flows between
age-sex classes over time. Entry P[i,j] represents the proportion
of genes in class i at time t that came from class j at time t-1.

# Structure
For a population with multiple age-sex classes:
- Rows: Recipient classes (offspring)
- Columns: Donor classes (parents)

# Arguments
- `age_structure`: HerdDynamics structure with age distribution
- `selection_paths`: Dictionary mapping selection paths to proportions
  Keys: (donor_class, recipient_class) tuples
  Values: Proportion of genes flowing through that path

# Returns
- Square gene flow matrix P

# Example
```julia
# Simple 2-path model (sires and dams)
paths = Dict(
    ("sires", "male_offspring") => 0.5,
    ("dams", "male_offspring") => 0.5,
    ("sires", "female_offspring") => 0.5,
    ("dams", "female_offspring") => 0.5
)
P = gene_flow_matrix(herd_dynamics, paths)
```

# Reference
Elsen, J.M. and Mocquot, J.C. (1974). Méthode de prévision de l'évolution
du niveau génétique d'une population soumise à une sélection de type BLUP.
"""
function gene_flow_matrix(n_age_classes::Int, mating_props::Matrix{Float64},
                         survival::Vector{Float64})
    # n_age_classes × n_age_classes matrix
    # Entry P[i,j] = proportion of genes in class i from class j

    P = zeros(n_age_classes, n_age_classes)

    # First row: contributions to newborns from each age class
    # Assumes equal contribution from sire and dam of each age
    P[1, :] = mating_props[1, :]

    # Subsequent rows: aging with survival
    for i in 2:n_age_classes
        P[i, i-1] = survival[i-1]
    end

    return P
end

"""
    four_path_gene_flow(selection_intensities::NamedTuple,
                       generation_intervals::NamedTuple,
                       prop_selected::NamedTuple)

Construct gene flow matrix for classical four-path selection model.

# Four Paths
1. SS: Sires of Sires (elite bulls producing bull calves)
2. SD: Sires of Dams (bulls used on commercial cows)
3. DS: Dams of Sires (elite cows producing bull calves)
4. DD: Dams of Dams (commercial cows producing replacement heifers)

# Arguments
- `selection_intensities`: Named tuple with (SS, SD, DS, DD) selection intensities
- `generation_intervals`: Named tuple with (SS, SD, DS, DD) generation intervals
- `prop_selected`: Named tuple with (SS, SD, DS, DD) proportions selected

# Returns
Gene flow matrix and predicted annual genetic gain
"""
function four_path_gene_flow(selection_intensities::NamedTuple,
                            generation_intervals::NamedTuple,
                            accuracies::NamedTuple,
                            σ_A::Float64)
    # Unpack parameters
    i_SS, i_SD, i_DS, i_DD = selection_intensities
    L_SS, L_SD, L_DS, L_DD = generation_intervals
    r_SS, r_SD, r_DS, r_DD = accuracies

    # Response per path per generation
    ΔG_SS = i_SS * r_SS * σ_A
    ΔG_SD = i_SD * r_SD * σ_A
    ΔG_DS = i_DS * r_DS * σ_A
    ΔG_DD = i_DD * r_DD * σ_A

    # Total response (Rendel & Robertson formula)
    total_response = (ΔG_SS + ΔG_SD + ΔG_DS + ΔG_DD)
    total_interval = (L_SS + L_SD + L_DS + L_DD)

    annual_gain = total_response / total_interval

    # Contribution from each path
    contributions = (
        SS = ΔG_SS / total_response,
        SD = ΔG_SD / total_response,
        DS = ΔG_DS / total_response,
        DD = ΔG_DD / total_response
    )

    return (
        annual_gain = annual_gain,
        response_per_path = (SS = ΔG_SS, SD = ΔG_SD, DS = ΔG_DS, DD = ΔG_DD),
        path_contributions = contributions,
        mean_generation_interval = total_interval / 4
    )
end

"""
    construct_P_matrix(age_dist_males::Vector{Float64},
                      age_dist_females::Vector{Float64},
                      male_contributions::Vector{Float64},
                      female_contributions::Vector{Float64})

Construct detailed gene flow matrix with age structure.

# Arguments
- `age_dist_males`: Proportion of males by age
- `age_dist_females`: Proportion of females by age
- `male_contributions`: Relative genetic contribution by male age class
- `female_contributions`: Relative genetic contribution by female age class

# Returns
- P: Gene flow matrix
"""
function construct_P_matrix(age_dist_males::Vector{Float64},
                           age_dist_females::Vector{Float64},
                           male_contributions::Vector{Float64},
                           female_contributions::Vector{Float64})
    n_male_ages = length(age_dist_males)
    n_female_ages = length(age_dist_females)
    total_classes = n_male_ages + n_female_ages

    P = zeros(total_classes, total_classes)

    # Normalize contributions
    mc = male_contributions ./ sum(male_contributions)
    fc = female_contributions ./ sum(female_contributions)

    # Gene flow to male offspring (from all parent age classes)
    for j in 1:n_male_ages
        P[1, j] = 0.5 * mc[j]  # From males
    end
    for j in 1:n_female_ages
        P[1, n_male_ages + j] = 0.5 * fc[j]  # From females
    end

    # Gene flow to female offspring
    for j in 1:n_male_ages
        P[n_male_ages + 1, j] = 0.5 * mc[j]
    end
    for j in 1:n_female_ages
        P[n_male_ages + 1, n_male_ages + j] = 0.5 * fc[j]
    end

    return P
end

# =============================================================================
# GENETIC LAG AND EXPRESSION
# =============================================================================

"""
    genetic_lag(L::Float64, age_at_expression::Float64) -> Float64

Calculate genetic lag between selection and expression.

# Concept
Genetic lag is the delay between when an animal is selected and when
the genetic improvement is expressed in progeny or products.

# Arguments
- `L`: Generation interval (years)
- `age_at_expression`: Age at which genetic merit is expressed

# Example
For dairy cattle:
- Selection of bull at age 5 (after progeny test)
- Daughters express milk yield at age 2.5 (first lactation)
- Additional year for milk to be marketed
- Lag ≈ 6-7 years from genetic improvement to economic return
"""
function genetic_lag(generation_interval::Float64, age_at_expression::Float64)
    return generation_interval + age_at_expression
end

"""
    expression_profile(lag::Float64, duration::Float64, discount_rate::Float64)

Calculate the discounted expression profile for genetic improvement.

# Returns
Named tuple with:
- `delay`: Years until first expression
- `discount_factor`: Present value factor at first expression
- `cumulative_discount`: Cumulative discounted value over expression period
"""
function expression_profile(lag::Float64, duration::Float64, discount_rate::Float64)
    delay = lag
    discount_at_expression = 1 / (1 + discount_rate)^lag

    # Cumulative discount over expression period
    cumulative = 0.0
    for t in 0:(duration-1)
        cumulative += 1 / (1 + discount_rate)^(lag + t)
    end

    return (
        delay = delay,
        discount_factor = discount_at_expression,
        cumulative_discount = cumulative
    )
end

# =============================================================================
# LONG-TERM GENETIC RESPONSE
# =============================================================================

"""
    long_term_response(P::Matrix{Float64}, initial_merit::Vector{Float64},
                      selection_response::Vector{Float64}, n_generations::Int)

Predict genetic trend over multiple generations using gene flow.

# Model
g(t) = P × g(t-1) + Δg

Where:
- g(t): Vector of genetic merit by class at generation t
- P: Gene flow matrix
- Δg: Selection response added to young classes

# Arguments
- `P`: Gene flow matrix
- `initial_merit`: Initial genetic merit by class
- `selection_response`: Response added per generation
- `n_generations`: Number of generations to simulate

# Returns
Matrix of genetic merit (generations × classes)

# Note
For overlapping generations, the equilibrium rate of genetic change
depends on the eigenvalue structure of the gene flow matrix.
"""
function long_term_response(P::Matrix{Float64}, initial_merit::Vector{Float64},
                           selection_response::Vector{Float64}, n_generations::Int)
    n_classes = size(P, 1)
    @assert length(initial_merit) == n_classes "Initial merit must match matrix dimension"
    @assert length(selection_response) == n_classes "Selection response must match matrix dimension"

    # Store trajectory
    merit = zeros(n_generations + 1, n_classes)
    merit[1, :] = initial_merit

    # Iterate gene flow
    for t in 1:n_generations
        merit[t + 1, :] = P * merit[t, :] + selection_response
    end

    return merit
end

"""
    equilibrium_genetic_gain(P::Matrix{Float64}, selection_response::Vector{Float64})

Calculate equilibrium (asymptotic) genetic gain rate.

# Theory
At equilibrium, the rate of genetic gain is constant:
    Δg = (I - P)⁻¹ × selection_response

# Returns
Equilibrium merit levels by class
"""
function equilibrium_genetic_gain(P::Matrix{Float64}, selection_response::Vector{Float64})
    n = size(P, 1)
    I_matrix = Matrix{Float64}(I(n))

    # Check if (I - P) is invertible
    if abs(det(I_matrix - P)) < 1e-10
        @warn "Gene flow matrix may be singular"
    end

    equilibrium = (I_matrix - P) \ selection_response
    return equilibrium
end

"""
    genetic_trend_with_lag(base_merit::Float64, annual_gain::Float64,
                          expression_lag::Float64, years::Int)

Calculate genetic trend accounting for expression lag.

# Arguments
- `base_merit`: Genetic merit in base year
- `annual_gain`: Annual genetic improvement rate
- `expression_lag`: Years between selection and expression
- `years`: Number of years to project

# Returns
Vector of expressed genetic merit by year
"""
function genetic_trend_with_lag(base_merit::Float64, annual_gain::Float64,
                               expression_lag::Float64, years::Int)
    expressed = zeros(years)

    for y in 1:years
        # Merit expressed = merit selected lag years ago
        selection_year = y - expression_lag
        if selection_year > 0
            expressed[y] = base_merit + annual_gain * selection_year
        else
            expressed[y] = base_merit
        end
    end

    return expressed
end

# =============================================================================
# DISCOUNTED GENETIC GAIN
# =============================================================================

"""
    discounted_gene_flow(P::Matrix{Float64}, r::Float64)

Compute discounted gene flow matrix.

# Formula
P*(r) = P / (1 + r)

Where r is the discount rate.

# Use
For calculating present value of genetic contributions.
"""
function discounted_gene_flow(P::Matrix{Float64}, r::Float64)
    @assert r >= 0 "Discount rate must be non-negative"
    return P ./ (1 + r)
end

"""
    discounted_genetic_gain(annual_gain::Float64, discount_rate::Float64,
                           expression_lag::Float64, planning_horizon::Int)

Calculate discounted cumulative genetic gain.

# Formula
DGG = Σ_{t=lag}^{horizon} ΔG × t / (1+r)^t

# Arguments
- `annual_gain`: Annual genetic improvement rate
- `discount_rate`: Annual discount rate
- `expression_lag`: Years until genetic gain is expressed
- `planning_horizon`: Years to consider

# Returns
Named tuple with:
- `total_discounted_gain`: Present value of all genetic improvement
- `undiscounted_gain`: Total undiscounted gain
- `discount_factor`: Effective discount factor

# Example
```julia
# Dairy improvement program
dgg = discounted_genetic_gain(100.0, 0.05, 5.0, 20)
# Returns present value of genetic improvement over 20 years
```
"""
function discounted_genetic_gain(annual_gain::Float64, discount_rate::Float64,
                                expression_lag::Float64, planning_horizon::Int)
    total_discounted = 0.0
    total_undiscounted = 0.0

    lag_years = ceil(Int, expression_lag)

    for t in 1:planning_horizon
        if t > lag_years
            # Genetic gain expressed in year t
            years_of_selection = t - lag_years
            gain_t = annual_gain * years_of_selection

            # Discount to present
            pv_factor = 1 / (1 + discount_rate)^t
            total_discounted += gain_t * pv_factor
            total_undiscounted += gain_t
        end
    end

    discount_factor = total_discounted / max(total_undiscounted, 1e-10)

    return (
        total_discounted_gain = total_discounted,
        undiscounted_gain = total_undiscounted,
        discount_factor = discount_factor
    )
end

"""
    cumulative_discounted_expressions(annual_gain::Float64, discount_rate::Float64,
                                     first_expression::Int, last_expression::Int,
                                     years::Int)

Calculate cumulative discounted expressions over time.

# Model
For genetic improvement expressed from generation g onwards:
CDE = Σ_{t=first}^{last} Σ_{g=1}^{t} ΔG / (1+r)^t

# Arguments
- `annual_gain`: Genetic gain per year
- `discount_rate`: Annual discount rate
- `first_expression`: Year of first expression
- `last_expression`: Year of last expression
- `years`: Total years in planning horizon

# Returns
Vector of cumulative discounted expressions by year
"""
function cumulative_discounted_expressions(annual_gain::Float64, discount_rate::Float64,
                                          first_expression::Int, last_expression::Int,
                                          years::Int)
    cde = zeros(years)

    for y in 1:years
        for expr_year in first_expression:min(y, last_expression)
            # How many years of genetic improvement are expressed?
            years_selected = expr_year - first_expression + 1
            gain = annual_gain * years_selected

            # Discount to present
            cde[y] += gain / (1 + discount_rate)^expr_year
        end
    end

    return cde
end

# =============================================================================
# ALLELE FREQUENCY DYNAMICS
# =============================================================================

"""
    allele_frequency_change(p0::Float64, selection_coefficient::Float64,
                           dominance::Float64 = 0.5) -> Float64

Calculate change in allele frequency under selection.

# Formula (for additive effects, h = 0.5)
Δp = p × q × [p×h + q×(1-h)] × s × a / σ_P

Simplified for additive:
Δp ≈ p × (1-p) × i × a / (2 × σ_P)

# Arguments
- `p0`: Initial frequency of favorable allele
- `selection_coefficient`: Selection intensity × effect / phenotypic SD
- `dominance`: Degree of dominance (0.5 = additive)

# Returns
- Change in allele frequency (Δp)
"""
function allele_frequency_change(p0::Float64, selection_coefficient::Float64,
                                dominance::Float64 = 0.5)
    @assert 0 ≤ p0 ≤ 1 "Allele frequency must be in [0, 1]"
    @assert 0 ≤ dominance ≤ 1 "Dominance must be in [0, 1]"

    q0 = 1 - p0

    # Selection gradient depends on gene action
    if dominance ≈ 0.5  # Additive
        Δp = p0 * q0 * selection_coefficient / 2
    else
        # General case with dominance
        mean_effect = p0 * dominance + q0 * (1 - dominance)
        Δp = p0 * q0 * mean_effect * selection_coefficient
    end

    return Δp
end

"""
    project_allele_frequency(p0::Float64, selection_coefficient::Float64,
                            n_generations::Int; dominance::Float64 = 0.5)

Project allele frequency over multiple generations.

# Returns
Vector of allele frequencies by generation
"""
function project_allele_frequency(p0::Float64, selection_coefficient::Float64,
                                  n_generations::Int; dominance::Float64 = 0.5)
    frequencies = zeros(n_generations + 1)
    frequencies[1] = p0

    p = p0
    for t in 1:n_generations
        Δp = allele_frequency_change(p, selection_coefficient, dominance)
        p = clamp(p + Δp, 0.0, 1.0)
        frequencies[t + 1] = p
    end

    return frequencies
end

"""
    genetic_variance_over_time(initial_variance::Float64,
                              allele_frequencies::Vector{Vector{Float64}},
                              allele_effects::Vector{Float64})

Track genetic variance as allele frequencies change.

# Theory
As selection fixes favorable alleles, genetic variance decreases:
σ²_A(t) = 2 × Σ p_i(t) × (1 - p_i(t)) × a_i²

# Arguments
- `initial_variance`: Starting genetic variance
- `allele_frequencies`: Nested vector of allele frequencies over time
- `allele_effects`: Effect size of each locus

# Returns
Vector of genetic variance by generation
"""
function genetic_variance_over_time(allele_frequencies::Vector{Vector{Float64}},
                                   allele_effects::Vector{Float64})
    n_gen = length(allele_frequencies[1])
    n_loci = length(allele_effects)

    variance = zeros(n_gen)

    for t in 1:n_gen
        for i in 1:n_loci
            p = allele_frequencies[i][t]
            variance[t] += 2 * p * (1 - p) * allele_effects[i]^2
        end
    end

    return variance
end

"""
    selection_limit(initial_variance::Float64, heritability::Float64,
                   Ne::Float64, selection_intensity::Float64)

Estimate the selection limit (total genetic gain possible).

# Robertson's Selection Limit
R_total ≈ 2 × Ne × R_0

Where R_0 is the initial response to selection.

# Arguments
- `initial_variance`: Initial additive genetic variance
- `heritability`: Initial heritability
- `Ne`: Effective population size
- `selection_intensity`: Selection intensity

# Returns
Named tuple with:
- `total_gain`: Theoretical maximum genetic gain
- `half_life`: Generations to reach 50% of limit
"""
function selection_limit(initial_variance::Float64, heritability::Float64,
                        Ne::Float64, selection_intensity::Float64)
    # Initial response
    σ_A = sqrt(initial_variance)
    R_0 = selection_intensity * heritability * σ_A / sqrt(heritability)

    # Total possible gain (Robertson's formula)
    total_gain = 2 * Ne * R_0

    # Half-life (approximately)
    half_life = 1.4 * Ne

    return (
        total_gain = total_gain,
        half_life = half_life,
        initial_response = R_0
    )
end

# =============================================================================
# CROSSBREEDING GENE FLOW
# =============================================================================

"""
    terminal_crossbreeding_flow(breed_A_freq::Float64, breed_B_freq::Float64,
                               n_generations::Int)

Model gene flow in a terminal crossbreeding system.

# Structure
- Purebred A and B maintained as nucleus
- A × B crosses produce all commercial offspring
- No gene flow back to purebreds

# Returns
Gene frequencies in commercial population over time
"""
function terminal_crossbreeding_flow(breed_A_contribution::Float64,
                                    breed_B_contribution::Float64,
                                    allele_freq_A::Float64,
                                    allele_freq_B::Float64,
                                    n_generations::Int)
    # In terminal cross, F1 is always 50:50
    # But we can model different contributions if crossbred females are used

    commercial_freq = zeros(n_generations)

    for t in 1:n_generations
        # Commercial population is always fresh cross
        commercial_freq[t] = 0.5 * (allele_freq_A + allele_freq_B)
    end

    return commercial_freq
end

"""
    rotational_crossbreeding_flow(breed_freqs::Vector{Float64}, n_breeds::Int,
                                 n_generations::Int)

Model gene flow in a rotational crossbreeding system.

# Structure
Breeds are used in rotation: A → B → C → A → ...
Offspring are kept as replacement females

# Equilibrium Breed Composition
For n breeds in rotation:
- Each breed contributes 2^n / (2^n - 1) to equilibrium

# Returns
Matrix of breed contributions over generations
"""
function rotational_crossbreeding_flow(initial_composition::Vector{Float64},
                                      n_generations::Int)
    n_breeds = length(initial_composition)

    # Build rotation matrix
    # Each generation, dam's composition is halved and sire's breed added
    P = zeros(n_breeds, n_breeds)

    for i in 1:n_breeds
        next_breed = mod(i, n_breeds) + 1  # Next breed in rotation
        for j in 1:n_breeds
            if j == next_breed
                P[j, i] = 0.5  # Half from sire's breed
            else
                P[j, i] = 0.5 * initial_composition[j]  # Half dam's composition
            end
        end
    end

    # Actually, simpler model:
    # Each generation, composition = 0.5 × current + 0.5 × sire breed
    composition = zeros(n_generations + 1, n_breeds)
    composition[1, :] = initial_composition

    for t in 1:n_generations
        sire_breed = mod(t - 1, n_breeds) + 1
        composition[t + 1, :] = 0.5 .* composition[t, :]
        composition[t + 1, sire_breed] += 0.5
    end

    # Equilibrium composition
    k = 2^n_breeds
    equilibrium = fill(1.0 / n_breeds, n_breeds)  # Simplified

    return (trajectory = composition, equilibrium = equilibrium)
end

# =============================================================================
# VISUALIZATION HELPERS
# =============================================================================

"""
    gene_flow_summary(P::Matrix{Float64}, class_names::Vector{String})

Summarize gene flow matrix in readable format.

# Returns
DataFrame with from/to gene flow proportions
"""
function gene_flow_summary(P::Matrix{Float64}, class_names::Vector{String})
    n = size(P, 1)
    @assert length(class_names) == n "Class names must match matrix dimension"

    # Build summary
    from_class = String[]
    to_class = String[]
    proportion = Float64[]

    for j in 1:n
        for i in 1:n
            if P[i, j] > 0.001  # Only non-trivial flows
                push!(from_class, class_names[j])
                push!(to_class, class_names[i])
                push!(proportion, P[i, j])
            end
        end
    end

    return DataFrame(
        from = from_class,
        to = to_class,
        proportion = proportion
    )
end
