# =============================================================================
# ECONOMIC EVALUATION AND RANKING OF GENOTYPES
# =============================================================================
#
# This module implements economic evaluation methodologies from Chapters 5-6 of
# "Optimizing Animal Genetic Improvement" by Wilton, Quinton, and Quinton.
#
# Key concepts:
#   - Profit functions (linear and non-linear)
#   - Economic weights derivation
#   - Aggregate genotype construction
#   - Genotype ranking and comparison
#   - Bio-economic modeling
#
# Economic weights are crucial for multi-trait selection as they determine
# the relative emphasis placed on each trait in the breeding objective.
# =============================================================================

# =============================================================================
# ECONOMIC WEIGHT DERIVATION
# =============================================================================

"""
    derive_economic_weights(profit_func::Function, base_traits::Vector{Float64};
                           Δ::Float64 = 0.01) -> Vector{Float64}

Derive economic weights as partial derivatives of profit with respect to traits.

# Mathematical Definition
Economic weight for trait i:
    a_i = ∂Profit/∂Trait_i |_{traits = base_traits}

# Arguments
- `profit_func`: Profit function f(traits) -> profit
- `base_traits`: Vector of trait values at which to evaluate derivatives
- `Δ`: Step size for numerical differentiation

# Returns
- Vector of economic weights (one per trait)

# Example
```julia
# Profit = 100×Growth - 0.5×Growth² + 50×Quality
profit(x) = 100*x[1] - 0.5*x[1]^2 + 50*x[2]
base = [10.0, 0.5]
weights = derive_economic_weights(profit, base)
# Returns approximately [90.0, 50.0]
```

# Notes
Uses automatic differentiation (ForwardDiff) for accurate gradients.
For linear profit functions, weights are constant regardless of base traits.
"""
function derive_economic_weights(profit_func::Function, base_traits::Vector{Float64};
                                 method::Symbol = :autodiff, Δ::Float64 = 0.01)
    if method == :autodiff
        # Use automatic differentiation for accuracy
        return ForwardDiff.gradient(profit_func, base_traits)
    else
        # Numerical differentiation (central differences)
        n = length(base_traits)
        weights = zeros(n)

        for i in 1:n
            # Create perturbation vectors
            h = zeros(n)
            h[i] = Δ

            # Central difference
            f_plus = profit_func(base_traits .+ h)
            f_minus = profit_func(base_traits .- h)
            weights[i] = (f_plus - f_minus) / (2 * Δ)
        end

        return weights
    end
end

"""
    economic_weights_from_costs_revenues(trait_effects::Dict{String, NamedTuple},
                                         base_values::Dict{String, Float64})

Derive economic weights from detailed cost and revenue analysis.

# Arguments
- `trait_effects`: Dictionary mapping trait names to their effects on costs/revenues
  Each entry is a NamedTuple with fields:
  - `revenue_effect`: Change in revenue per unit of trait
  - `cost_effect`: Change in cost per unit of trait
  - `time_effect`: Change in production time per unit (optional)
- `base_values`: Base production values

# Returns
- EconomicWeights structure

# Example
```julia
effects = Dict(
    "growth_rate" => (revenue_effect = 0.0, cost_effect = -2.0, time_effect = -0.5),
    "feed_efficiency" => (revenue_effect = 0.0, cost_effect = -5.0, time_effect = 0.0),
    "meat_quality" => (revenue_effect = 3.0, cost_effect = 0.0, time_effect = 0.0)
)
weights = economic_weights_from_costs_revenues(effects, base_values)
```
"""
function economic_weights_from_costs_revenues(trait_effects::Dict{String, NamedTuple},
                                              base_values::Dict{String, Float64})
    trait_names = collect(keys(trait_effects))
    weights = zeros(length(trait_names))

    for (i, trait) in enumerate(trait_names)
        effect = trait_effects[trait]
        # Economic weight = marginal revenue - marginal cost
        weights[i] = effect.revenue_effect - effect.cost_effect
    end

    return EconomicWeights(weights, trait_names = trait_names)
end

"""
    relative_economic_weights(absolute_weights::Vector{Float64},
                             genetic_sds::Vector{Float64}) -> Vector{Float64}

Convert absolute economic weights to relative weights.

# Formula
Relative weight = Absolute weight × Genetic standard deviation

# Arguments
- `absolute_weights`: Economic weights in monetary units per trait unit
- `genetic_sds`: Genetic standard deviations for each trait

# Returns
- Relative economic weights (proportional contribution to breeding objective variance)

# Notes
Relative weights are useful for comparing the importance of traits that are
measured on different scales or have different genetic variabilities.
"""
function relative_economic_weights(absolute_weights::Vector{Float64},
                                   genetic_sds::Vector{Float64})
    @assert length(absolute_weights) == length(genetic_sds) "Dimension mismatch"
    return absolute_weights .* genetic_sds
end

"""
    standardized_economic_weights(weights::Vector{Float64},
                                 G::Matrix{Float64}) -> Vector{Float64}

Standardize economic weights to unit genetic variance in aggregate genotype.

# Formula
a_standardized = a / √(a'Ga)

# Returns
- Standardized weights where Var(H) = 1 genetic variance units
"""
function standardized_economic_weights(weights::Vector{Float64}, G::Matrix{Float64})
    var_H = dot(weights, G * weights)
    @assert var_H > 0 "Breeding objective variance must be positive"
    return weights ./ sqrt(var_H)
end

# =============================================================================
# PROFIT FUNCTIONS
# =============================================================================

"""
    profit_function(traits::Vector{Float64}, system::ProductionSystem;
                   planning_horizon::Int = 1) -> Float64

Calculate profit for given trait values in a production system context.

# Arguments
- `traits`: Vector of trait values
- `system`: Production system specification
- `planning_horizon`: Number of years to consider

# Returns
- Total profit over the planning horizon

# Notes
This is a generic wrapper that dispatches to specific profit calculations
based on the production system type.
"""
function profit_function(traits::Vector{Float64}, system::ProductionSystem;
                        planning_horizon::Int = 1)
    # Calculate annual revenue and costs
    revenue = estimate_revenue(traits, system)
    costs = estimate_costs(traits, system)

    # Project over planning horizon with discounting
    annual_profit = revenue - costs
    npv = 0.0

    for year in 1:planning_horizon
        npv += annual_profit / (1 + system.discount_rate)^year
    end

    return npv
end

"""
    estimate_revenue(traits::Vector{Float64}, system::ProductionSystem) -> Float64

Estimate revenue from trait values.
"""
function estimate_revenue(traits::Vector{Float64}, system::ProductionSystem)
    # This is a simplified model - actual implementation would depend on
    # species-specific production functions
    return system.pricing.base_price * traits[1] * system.herd_size
end

"""
    estimate_costs(traits::Vector{Float64}, system::ProductionSystem) -> Float64

Estimate production costs from trait values.
"""
function estimate_costs(traits::Vector{Float64}, system::ProductionSystem)
    fixed = total_fixed_costs(system.costs)
    variable = system.herd_size * system.costs.cost_per_animal
    return fixed + variable
end

"""
    linear_profit_function(traits::Vector{Float64}, weights::Vector{Float64},
                          intercept::Float64 = 0.0) -> Float64

Compute profit using a linear model.

# Formula
Profit = intercept + Σ weights[i] × traits[i]

# Arguments
- `traits`: Vector of trait values
- `weights`: Economic weights (∂Profit/∂Trait)
- `intercept`: Base profit level

# Example
```julia
profit = linear_profit_function([1.2, -0.5, 0.8], [10.0, -5.0, 8.0], 100.0)
```
"""
function linear_profit_function(traits::Vector{Float64}, weights::Vector{Float64},
                               intercept::Float64 = 0.0)
    return intercept + dot(weights, traits)
end

"""
    quadratic_profit_function(traits::Vector{Float64}, linear::Vector{Float64},
                             quadratic::Matrix{Float64}, intercept::Float64 = 0.0)

Compute profit using a quadratic model with interaction effects.

# Formula
Profit = intercept + b'x + x'Qx

Where:
- b: Linear coefficients
- Q: Quadratic/interaction coefficient matrix
- x: Trait values

# Use Cases
- Modeling diminishing returns
- Intermediate optima
- Trait interactions
"""
function quadratic_profit_function(traits::Vector{Float64}, linear::Vector{Float64},
                                  quadratic::Matrix{Float64}, intercept::Float64 = 0.0)
    return intercept + dot(linear, traits) + dot(traits, quadratic * traits)
end

"""
    cobb_douglas_profit(traits::Vector{Float64}, coefficients::Vector{Float64},
                       elasticities::Vector{Float64}, scale::Float64 = 1.0)

Cobb-Douglas style profit function with multiplicative effects.

# Formula
Profit = scale × Π traits[i]^elasticities[i]

# Use Cases
- Production functions with returns to scale
- Complementary trait effects
"""
function cobb_douglas_profit(traits::Vector{Float64}, elasticities::Vector{Float64},
                            scale::Float64 = 1.0)
    @assert length(traits) == length(elasticities) "Dimension mismatch"
    @assert all(traits .> 0) "All traits must be positive for Cobb-Douglas"

    return scale * prod(traits .^ elasticities)
end

"""
    threshold_profit(traits::Vector{Float64}, thresholds::Vector{Float64},
                    premiums::Vector{Float64}, base_profit::Float64)

Profit function with threshold-based premiums/discounts.

# Description
Applies premiums when traits exceed thresholds, discounts when below.

# Arguments
- `traits`: Trait values
- `thresholds`: Threshold values for each trait
- `premiums`: Premium/discount per unit above/below threshold
- `base_profit`: Base profit level
"""
function threshold_profit(traits::Vector{Float64}, thresholds::Vector{Float64},
                         premiums::Vector{Float64}, base_profit::Float64)
    @assert length(traits) == length(thresholds) == length(premiums) "Dimension mismatch"

    profit = base_profit
    for i in eachindex(traits)
        deviation = traits[i] - thresholds[i]
        profit += premiums[i] * deviation
    end

    return profit
end

# =============================================================================
# AGGREGATE GENOTYPE
# =============================================================================

"""
    construct_aggregate_genotype(ebv::Vector{Float64}, weights::EconomicWeights) -> Float64

Construct the aggregate genotype (breeding objective value) for an individual.

# Formula
H = Σ a[i] × EBV[i]

# Arguments
- `ebv`: Vector of estimated breeding values
- `weights`: Economic weights structure

# Returns
- Aggregate genotype value (merit index)

# Notes
The aggregate genotype represents the total economic merit of an animal's genetics.
Animals with higher H values are genetically superior for the breeding objective.
"""
function construct_aggregate_genotype(ebv::Vector{Float64}, weights::EconomicWeights)
    @assert length(ebv) == length(weights.values) "EBV and weights must have same length"
    return dot(weights.values, ebv)
end

"""
    aggregate_genotype_matrix(EBV::Matrix{Float64}, weights::EconomicWeights) -> Vector{Float64}

Compute aggregate genotypes for multiple animals efficiently.

# Arguments
- `EBV`: n_animals × n_traits matrix of EBVs
- `weights`: Economic weights

# Returns
- Vector of aggregate genotype values (length n_animals)

# Performance
Uses BLAS matrix-vector multiplication for efficiency.
"""
function aggregate_genotype_matrix(EBV::Matrix{Float64}, weights::EconomicWeights)
    @assert size(EBV, 2) == length(weights.values) "EBV columns must match number of traits"
    return EBV * weights.values
end

"""
    breeding_objective_variance(weights::EconomicWeights, G::Matrix{Float64}) -> Float64

Calculate the genetic variance of the breeding objective.

# Formula
Var(H) = a'Ga

Where:
- a: Vector of economic weights
- G: Genetic covariance matrix

# Interpretation
This represents the variance in economic merit that is due to additive genetic effects.
Higher variance means more opportunity for genetic improvement through selection.
"""
function breeding_objective_variance(weights::EconomicWeights, G::Matrix{Float64})
    a = weights.values
    return dot(a, G * a)
end

"""
    trait_contributions_to_objective(weights::EconomicWeights, G::Matrix{Float64})

Decompose breeding objective variance by trait contributions.

# Returns
Named tuple with:
- `direct`: Direct variance contribution of each trait
- `covariance`: Contribution from genetic covariances
- `total`: Total variance contribution by trait
- `percentage`: Percentage contribution by trait

# Formula
For trait i:
Direct = a[i]² × G[i,i]
Covariance contribution = 2 × a[i] × Σ_{j≠i} a[j] × G[i,j]
"""
function trait_contributions_to_objective(weights::EconomicWeights, G::Matrix{Float64})
    a = weights.values
    n = length(a)

    direct = zeros(n)
    covariance = zeros(n)

    for i in 1:n
        direct[i] = a[i]^2 * G[i, i]
        for j in 1:n
            if j != i
                covariance[i] += a[i] * a[j] * G[i, j]
            end
        end
    end

    total = direct .+ covariance
    total_variance = sum(total)
    percentage = 100 .* total ./ total_variance

    return (direct = direct, covariance = covariance, total = total, percentage = percentage)
end

# =============================================================================
# GENOTYPE RANKING AND COMPARISON
# =============================================================================

"""
    rank_genotypes(EBV::Matrix{Float64}, weights::EconomicWeights;
                  top_n::Int = 0) -> DataFrame

Rank genotypes by aggregate merit.

# Arguments
- `EBV`: n_animals × n_traits matrix of EBVs
- `weights`: Economic weights
- `top_n`: Number of top animals to return (0 = all)

# Returns
- DataFrame with columns: rank, id, aggregate_merit, and individual trait EBVs
"""
function rank_genotypes(EBV::Matrix{Float64}, weights::EconomicWeights;
                       top_n::Int = 0, animal_ids::Vector{Int} = Int[])
    n_animals = size(EBV, 1)
    n_traits = size(EBV, 2)

    # Generate IDs if not provided
    if isempty(animal_ids)
        animal_ids = collect(1:n_animals)
    end

    # Compute aggregate genotypes
    H = aggregate_genotype_matrix(EBV, weights)

    # Get ranking order (descending)
    rank_order = sortperm(H, rev = true)

    # Determine how many to return
    n_return = top_n > 0 ? min(top_n, n_animals) : n_animals

    # Build results DataFrame
    df = DataFrame(
        rank = 1:n_return,
        id = animal_ids[rank_order[1:n_return]],
        aggregate_merit = H[rank_order[1:n_return]]
    )

    # Add individual trait EBVs
    for (i, name) in enumerate(weights.trait_names)
        df[!, Symbol("EBV_", name)] = EBV[rank_order[1:n_return], i]
    end

    return df
end

"""
    compare_genotypes(genotype1::Vector{Float64}, genotype2::Vector{Float64},
                     weights::EconomicWeights, G::Matrix{Float64}) -> NamedTuple

Compare two genotypes in terms of breeding objective.

# Returns
Named tuple with:
- `H1, H2`: Aggregate genotype values
- `difference`: H1 - H2
- `relative_difference`: Percent difference
- `trait_differences`: Difference by trait
- `economic_difference`: Economic value of the difference
"""
function compare_genotypes(genotype1::Vector{Float64}, genotype2::Vector{Float64},
                          weights::EconomicWeights, G::Matrix{Float64})
    H1 = construct_aggregate_genotype(genotype1, weights)
    H2 = construct_aggregate_genotype(genotype2, weights)

    diff = H1 - H2
    rel_diff = 100 * diff / abs(H2)

    trait_diffs = genotype1 .- genotype2

    # Economic value of difference (per generation)
    econ_diff = dot(weights.values, trait_diffs)

    return (
        H1 = H1,
        H2 = H2,
        difference = diff,
        relative_difference = rel_diff,
        trait_differences = trait_diffs,
        economic_difference = econ_diff
    )
end

"""
    genotype_percentile(H::Float64, population_H::Vector{Float64}) -> Float64

Calculate the percentile rank of a genotype within a population.

# Arguments
- `H`: Individual's aggregate genotype
- `population_H`: Vector of population aggregate genotypes

# Returns
- Percentile (0-100)
"""
function genotype_percentile(H::Float64, population_H::Vector{Float64})
    return 100 * mean(population_H .< H)
end

"""
    selection_differential(selected_H::Vector{Float64}, population_H::Vector{Float64}) -> Float64

Calculate selection differential (superiority of selected animals).

# Formula
S = μ_selected - μ_population

# Arguments
- `selected_H`: Aggregate genotypes of selected animals
- `population_H`: Aggregate genotypes of entire population

# Returns
- Selection differential in breeding objective units
"""
function selection_differential(selected_H::Vector{Float64}, population_H::Vector{Float64})
    return mean(selected_H) - mean(population_H)
end

"""
    selection_intensity_from_proportion(p::Float64) -> Float64

Calculate selection intensity from proportion selected.

# Formula
i ≈ 0.8 + 0.41 × ln((1-p)/p)  for 0.01 ≤ p ≤ 0.50

# More accurate formula (from normal distribution)
Uses quantile of standard normal distribution.

# Arguments
- `p`: Proportion selected (0 < p < 1)

# Returns
- Selection intensity (i)
"""
function selection_intensity_from_proportion(p::Float64)
    @assert 0 < p < 1 "Proportion must be in (0, 1)"

    # Truncation point
    z = quantile(Normal(), 1 - p)

    # Selection intensity = pdf(z) / (1 - cdf(z)) = pdf(z) / p
    return pdf(Normal(), z) / p
end

"""
    proportion_from_selection_intensity(i::Float64) -> Float64

Calculate proportion selected from selection intensity (inverse function).

# Uses iterative search to find p such that selection_intensity(p) = i
"""
function proportion_from_selection_intensity(i::Float64)
    @assert i > 0 "Selection intensity must be positive"

    # Use binary search
    p_low, p_high = 0.001, 0.999

    for _ in 1:50
        p_mid = (p_low + p_high) / 2
        i_mid = selection_intensity_from_proportion(p_mid)

        if abs(i_mid - i) < 1e-6
            return p_mid
        elseif i_mid > i
            p_low = p_mid
        else
            p_high = p_mid
        end
    end

    return (p_low + p_high) / 2
end

# =============================================================================
# ECONOMIC RESPONSE TO SELECTION
# =============================================================================

"""
    economic_response(selection_index::SelectionIndex, selection_intensity::Float64,
                     generation_interval::Float64) -> NamedTuple

Calculate economic response to selection.

# Returns
Named tuple with:
- `per_generation`: Economic response per generation
- `per_year`: Economic response per year
- `per_trait`: Economic response by trait per generation
- `cumulative_10yr`: Cumulative response over 10 years
"""
function economic_response(selection_index::SelectionIndex, selection_intensity::Float64,
                          generation_interval::Float64)
    # Response per generation in aggregate genotype
    response_H = selection_intensity * sqrt(dot(selection_index.b, selection_index.P * selection_index.b))

    # Response per trait
    σ_I = sqrt(dot(selection_index.b, selection_index.P * selection_index.b))
    response_traits = selection_intensity .* (selection_index.G * selection_index.b) ./ σ_I

    # Economic response per trait
    econ_per_trait = response_traits .* selection_index.a

    # Per year
    response_per_year = response_H / generation_interval

    # Cumulative (10 years)
    n_gen = floor(Int, 10 / generation_interval)
    cumulative = sum([response_H * g for g in 1:n_gen])

    return (
        per_generation = response_H,
        per_year = response_per_year,
        per_trait = response_traits,
        economic_per_trait = econ_per_trait,
        cumulative_10yr = cumulative
    )
end

"""
    discounted_economic_gain(annual_gains::Vector{Float64}, discount_rate::Float64,
                            lag_years::Int = 0) -> Float64

Calculate discounted cumulative economic gain from genetic improvement.

# Arguments
- `annual_gains`: Vector of annual economic gains
- `discount_rate`: Annual discount rate
- `lag_years`: Years until genetic improvement is expressed

# Formula
DEG = Σ gain_t / (1+r)^(t+lag)
"""
function discounted_economic_gain(annual_gains::Vector{Float64}, discount_rate::Float64,
                                  lag_years::Int = 0)
    deg = 0.0
    for (t, gain) in enumerate(annual_gains)
        deg += gain / (1 + discount_rate)^(t + lag_years)
    end
    return deg
end

"""
    return_on_genetic_investment(breeding_costs::Float64, economic_gain::Float64,
                                years::Int, discount_rate::Float64) -> NamedTuple

Calculate financial returns on breeding program investment.

# Returns
Named tuple with:
- `npv`: Net present value
- `roi`: Return on investment (%)
- `payback_period`: Years to recover investment
"""
function return_on_genetic_investment(breeding_costs::Float64, economic_gain_per_year::Float64,
                                      years::Int, discount_rate::Float64)
    # Build cash flow (initial cost negative, then annual gains)
    cash_flows = [-breeding_costs]
    cumulative_gain = 0.0
    payback = years

    for year in 1:years
        cumulative_gain += economic_gain_per_year
        push!(cash_flows, economic_gain_per_year)

        if cumulative_gain >= breeding_costs && payback == years
            payback = year
        end
    end

    npv = net_present_value(cash_flows, discount_rate)
    roi = 100 * (cumulative_gain - breeding_costs) / breeding_costs

    return (npv = npv, roi = roi, payback_period = payback)
end

# =============================================================================
# SENSITIVITY ANALYSIS
# =============================================================================

"""
    economic_weight_sensitivity(weights::EconomicWeights, G::Matrix{Float64},
                               P::Matrix{Float64}, perturbation::Float64 = 0.1)

Analyze sensitivity of selection index to changes in economic weights.

# Arguments
- `weights`: Current economic weights
- `G`, `P`: Genetic and phenotypic covariance matrices
- `perturbation`: Fraction to perturb each weight (default 10%)

# Returns
DataFrame with sensitivity metrics for each trait
"""
function economic_weight_sensitivity(weights::EconomicWeights, G::Matrix{Float64},
                                    P::Matrix{Float64}, perturbation::Float64 = 0.1)
    n = length(weights.values)
    base_index = SelectionIndex(G, P, weights.values)
    base_response = base_index.aggregate_response

    results = DataFrame(
        trait = weights.trait_names,
        base_weight = weights.values,
        response_elasticity = zeros(n),
        response_to_10pct_increase = zeros(n),
        critical_weight = zeros(n)
    )

    for i in 1:n
        # Perturb weight i
        perturbed_weights = copy(weights.values)
        perturbed_weights[i] *= (1 + perturbation)

        perturbed_index = SelectionIndex(G, P, perturbed_weights)
        perturbed_response = perturbed_index.aggregate_response

        # Calculate elasticity
        pct_change_response = (perturbed_response - base_response) / base_response
        pct_change_weight = perturbation
        elasticity = pct_change_response / pct_change_weight

        results.response_elasticity[i] = elasticity
        results.response_to_10pct_increase[i] = pct_change_response * 100

        # Find critical weight where trait response changes sign
        # (simplified - full analysis would use optimization)
        results.critical_weight[i] = NaN  # Would require iterative search
    end

    return results
end

"""
    price_sensitivity_analysis(system::ProductionSystem, traits::Vector{Float64},
                              price_range::Tuple{Float64, Float64},
                              n_points::Int = 20)

Analyze how changes in product price affect profit and economic weights.

# Returns
DataFrame with profit at different price levels
"""
function price_sensitivity_analysis(system::ProductionSystem, traits::Vector{Float64},
                                   price_range::Tuple{Float64, Float64}, n_points::Int = 20)
    prices = range(price_range[1], price_range[2], length = n_points)
    profits = zeros(n_points)

    for (i, price) in enumerate(prices)
        # Create modified system with new price
        modified_pricing = PricingStructure(
            price,
            system.pricing.price_grid,
            system.pricing.quality_premiums,
            system.pricing.seasonal_factors,
            system.pricing.volume_discounts
        )

        modified_system = ProductionSystem(
            system.name, system.species, system.environment,
            modified_pricing, system.costs, system.planning_horizon,
            system.discount_rate, system.herd_size
        )

        profits[i] = profit_function(traits, modified_system)
    end

    return DataFrame(price = collect(prices), profit = profits)
end

"""
    break_even_analysis(weights::EconomicWeights, G::Matrix{Float64},
                       selection_intensity::Float64, fixed_costs::Float64)

Determine break-even points for breeding program profitability.

# Returns
Named tuple with:
- `min_herd_size`: Minimum herd size for profitability
- `break_even_years`: Years to break even at given herd size
- `required_response`: Minimum genetic response needed
"""
function break_even_analysis(weights::EconomicWeights, G::Matrix{Float64},
                            selection_intensity::Float64, fixed_costs::Float64,
                            herd_size::Int)
    # Calculate expected response
    var_H = breeding_objective_variance(weights, G)
    response_per_gen = selection_intensity * sqrt(var_H)

    # Economic gain per generation
    gain_per_animal = response_per_gen
    total_gain = gain_per_animal * herd_size

    # Break-even calculations
    if total_gain > 0
        break_even_years = fixed_costs / total_gain
        min_herd = ceil(Int, fixed_costs / gain_per_animal)
    else
        break_even_years = Inf
        min_herd = typemax(Int)
    end

    required_response = fixed_costs / (herd_size * selection_intensity)

    return (
        min_herd_size = min_herd,
        break_even_years = break_even_years,
        required_response = required_response
    )
end
