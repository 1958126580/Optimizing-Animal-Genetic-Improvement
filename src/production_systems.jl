# =============================================================================
# PRODUCTION SYSTEMS: Describing Genetics in Production Context
# =============================================================================
#
# This module implements the biological and economic components of production
# systems as described in Chapter 2 of "Optimizing Animal Genetic Improvement".
#
# Key concepts:
#   - Production environment modeling
#   - Biological constraints and limitations
#   - Market and pricing structures
#   - Cost functions and revenue models
#   - Integration of genetics with production economics
#
# The production system provides the context in which genetic improvement
# is evaluated and optimized.
# =============================================================================

# =============================================================================
# PRODUCTION ENVIRONMENT
# =============================================================================

"""
    ProductionEnvironment

Defines the production environment and its constraints.

# Fields
- `name::String`: Environment identifier
- `climate::Symbol`: Climate type (:temperate, :tropical, :arid, :continental)
- `management_level::Symbol`: Management intensity (:extensive, :semi_intensive, :intensive)
- `feed_availability::Float64`: Feed availability index (0-1)
- `disease_pressure::Float64`: Disease pressure index (0-1)
- `land_cost::Float64`: Cost per hectare per year
- `labor_cost::Float64`: Labor cost per hour
- `capital_cost::Float64`: Annual capital cost
- `constraints::Dict{String, Float64}`: Additional production constraints

# Example
```julia
env = ProductionEnvironment(
    name = "Midwest Feedlot",
    climate = :temperate,
    management_level = :intensive,
    feed_availability = 0.9,
    disease_pressure = 0.2,
    land_cost = 500.0,
    labor_cost = 25.0,
    capital_cost = 100000.0
)
```
"""
struct ProductionEnvironment
    name::String
    climate::Symbol
    management_level::Symbol
    feed_availability::Float64
    disease_pressure::Float64
    land_cost::Float64
    labor_cost::Float64
    capital_cost::Float64
    constraints::Dict{String, Float64}

    function ProductionEnvironment(name, climate, management_level, feed_availability,
                                   disease_pressure, land_cost, labor_cost, capital_cost,
                                   constraints = Dict{String, Float64}())
        @assert climate ∈ [:temperate, :tropical, :arid, :continental] "Invalid climate"
        @assert management_level ∈ [:extensive, :semi_intensive, :intensive] "Invalid management level"
        @assert 0 ≤ feed_availability ≤ 1 "Feed availability must be in [0, 1]"
        @assert 0 ≤ disease_pressure ≤ 1 "Disease pressure must be in [0, 1]"

        new(name, climate, management_level, feed_availability, disease_pressure,
            land_cost, labor_cost, capital_cost, constraints)
    end
end

# Convenience constructor
function ProductionEnvironment(; name::String = "Default",
                                climate::Symbol = :temperate,
                                management_level::Symbol = :semi_intensive,
                                feed_availability::Float64 = 0.8,
                                disease_pressure::Float64 = 0.3,
                                land_cost::Float64 = 300.0,
                                labor_cost::Float64 = 20.0,
                                capital_cost::Float64 = 50000.0,
                                constraints::Dict{String, Float64} = Dict{String, Float64}())
    ProductionEnvironment(name, climate, management_level, feed_availability,
                          disease_pressure, land_cost, labor_cost, capital_cost, constraints)
end

# =============================================================================
# MARKET AND PRICING STRUCTURES
# =============================================================================

"""
    PricingStructure

Defines market prices and pricing grids for products.

# Fields
- `base_price::Float64`: Base price per unit (e.g., \$/kg)
- `price_grid::Dict{String, Matrix{Float64}}`: Multi-dimensional pricing grids
- `quality_premiums::Dict{String, Float64}`: Premium/discount by quality grade
- `seasonal_factors::Vector{Float64}`: Monthly price multipliers (length 12)
- `volume_discounts::Vector{Tuple{Float64, Float64}}`: (threshold, discount) pairs

# Pricing Grid Structure
For traits affecting price (e.g., carcass weight and quality):
```
        Quality Grade
Weight   A      B      C
Light   1.10   1.00   0.90
Medium  1.15   1.05   0.95
Heavy   1.08   0.98   0.88
```

# Example
```julia
pricing = PricingStructure(
    base_price = 3.50,  # \$/kg
    quality_premiums = Dict("Prime" => 0.50, "Choice" => 0.20, "Select" => 0.0),
    seasonal_factors = [0.95, 0.93, 0.97, 1.00, 1.02, 1.05, 1.08, 1.10, 1.05, 1.00, 0.95, 0.93]
)
```
"""
struct PricingStructure
    base_price::Float64
    price_grid::Dict{String, Matrix{Float64}}
    quality_premiums::Dict{String, Float64}
    seasonal_factors::Vector{Float64}
    volume_discounts::Vector{Tuple{Float64, Float64}}

    function PricingStructure(base_price, price_grid, quality_premiums,
                              seasonal_factors, volume_discounts)
        @assert base_price > 0 "Base price must be positive"
        @assert length(seasonal_factors) == 12 "Must have 12 monthly factors"
        @assert all(seasonal_factors .> 0) "Seasonal factors must be positive"

        new(base_price, price_grid, quality_premiums, seasonal_factors, volume_discounts)
    end
end

# Simple constructor
function PricingStructure(base_price::Float64;
                          quality_premiums::Dict{String, Float64} = Dict{String, Float64}(),
                          seasonal_factors::Vector{Float64} = ones(12),
                          volume_discounts::Vector{Tuple{Float64, Float64}} = Tuple{Float64, Float64}[])
    PricingStructure(base_price, Dict{String, Matrix{Float64}}(), quality_premiums,
                     seasonal_factors, volume_discounts)
end

"""
    calculate_price(pricing::PricingStructure, quantity::Float64;
                   quality::String = "", month::Int = 1) -> Float64

Calculate the price for a given quantity and quality.

# Arguments
- `pricing`: Pricing structure
- `quantity`: Quantity of product
- `quality`: Quality grade (optional)
- `month`: Month of sale (1-12)

# Returns
- Total price for the quantity
"""
function calculate_price(pricing::PricingStructure, quantity::Float64;
                        quality::String = "", month::Int = 1)
    @assert month ∈ 1:12 "Month must be in 1-12"

    # Base price with seasonal adjustment
    price = pricing.base_price * pricing.seasonal_factors[month]

    # Quality premium
    if !isempty(quality) && haskey(pricing.quality_premiums, quality)
        price += pricing.quality_premiums[quality]
    end

    # Volume discounts
    for (threshold, discount) in pricing.volume_discounts
        if quantity >= threshold
            price *= (1 - discount)
        end
    end

    return price * quantity
end

"""
    PricingGrid

A 2-trait pricing grid for products graded on two characteristics.

# Fields
- `trait1_name::String`: Name of first grading trait
- `trait2_name::String`: Name of second grading trait
- `trait1_breaks::Vector{Float64}`: Category boundaries for trait 1
- `trait2_breaks::Vector{Float64}`: Category boundaries for trait 2
- `prices::Matrix{Float64}`: Price matrix (trait1 categories × trait2 categories)

# Example
```julia
# Beef carcass pricing grid (weight × fat thickness)
grid = PricingGrid(
    trait1_name = "Carcass Weight",
    trait2_name = "Fat Thickness",
    trait1_breaks = [250, 300, 350, 400],  # kg
    trait2_breaks = [4, 8, 12, 16],         # mm
    prices = [3.20 3.40 3.30 3.10;
              3.50 3.70 3.60 3.40;
              3.40 3.60 3.50 3.30;
              3.10 3.30 3.20 3.00]
)
```
"""
struct PricingGrid
    trait1_name::String
    trait2_name::String
    trait1_breaks::Vector{Float64}
    trait2_breaks::Vector{Float64}
    prices::Matrix{Float64}

    function PricingGrid(trait1_name, trait2_name, trait1_breaks, trait2_breaks, prices)
        n1 = length(trait1_breaks)
        n2 = length(trait2_breaks)
        @assert size(prices) == (n1, n2) "Price matrix dimensions must match breaks"
        @assert issorted(trait1_breaks) "Trait 1 breaks must be sorted"
        @assert issorted(trait2_breaks) "Trait 2 breaks must be sorted"

        new(trait1_name, trait2_name, trait1_breaks, trait2_breaks, prices)
    end
end

"""
    lookup_price(grid::PricingGrid, trait1::Float64, trait2::Float64) -> Float64

Look up price from a 2-trait pricing grid.

# Arguments
- `grid`: PricingGrid structure
- `trait1`: Value of first trait
- `trait2`: Value of second trait

# Returns
- Price corresponding to the trait combination
"""
function lookup_price(grid::PricingGrid, trait1::Float64, trait2::Float64)
    # Find category indices
    i = searchsortedlast(grid.trait1_breaks, trait1)
    j = searchsortedlast(grid.trait2_breaks, trait2)

    # Handle boundary cases
    i = clamp(i, 1, length(grid.trait1_breaks))
    j = clamp(j, 1, length(grid.trait2_breaks))

    return grid.prices[i, j]
end

# =============================================================================
# COST STRUCTURES
# =============================================================================

"""
    CostStructure

Defines the cost structure for a production system.

# Fields
- `fixed_costs::Dict{String, Float64}`: Annual fixed costs by category
- `variable_costs::Dict{String, Float64}`: Variable costs per unit
- `cost_per_animal::Float64`: Direct cost per animal per year
- `feed_cost_per_kg::Float64`: Feed cost per kg dry matter
- `veterinary_cost::Float64`: Veterinary cost per animal per year
- `breeding_cost::Float64`: Breeding/AI cost per female per year
- `replacement_cost::Float64`: Cost of replacement animals

# Example
```julia
costs = CostStructure(
    fixed_costs = Dict("overhead" => 50000, "equipment" => 20000),
    variable_costs = Dict("marketing" => 0.05),
    cost_per_animal = 150.0,
    feed_cost_per_kg = 0.25,
    veterinary_cost = 50.0,
    breeding_cost = 30.0,
    replacement_cost = 1500.0
)
```
"""
struct CostStructure
    fixed_costs::Dict{String, Float64}
    variable_costs::Dict{String, Float64}
    cost_per_animal::Float64
    feed_cost_per_kg::Float64
    veterinary_cost::Float64
    breeding_cost::Float64
    replacement_cost::Float64
end

# Default constructor
function CostStructure(; fixed_costs::Dict{String, Float64} = Dict{String, Float64}(),
                        variable_costs::Dict{String, Float64} = Dict{String, Float64}(),
                        cost_per_animal::Float64 = 100.0,
                        feed_cost_per_kg::Float64 = 0.20,
                        veterinary_cost::Float64 = 40.0,
                        breeding_cost::Float64 = 25.0,
                        replacement_cost::Float64 = 1000.0)
    CostStructure(fixed_costs, variable_costs, cost_per_animal, feed_cost_per_kg,
                  veterinary_cost, breeding_cost, replacement_cost)
end

"""
    total_fixed_costs(costs::CostStructure) -> Float64

Calculate total annual fixed costs.
"""
total_fixed_costs(costs::CostStructure) = sum(values(costs.fixed_costs))

"""
    total_animal_cost(costs::CostStructure, n_animals::Int,
                     feed_consumption::Float64) -> Float64

Calculate total cost for a given number of animals.

# Arguments
- `costs`: Cost structure
- `n_animals`: Number of animals
- `feed_consumption`: Total feed consumed (kg DM)

# Returns
- Total cost (fixed + variable)
"""
function total_animal_cost(costs::CostStructure, n_animals::Int, feed_consumption::Float64)
    fixed = total_fixed_costs(costs)
    animal_costs = n_animals * (costs.cost_per_animal + costs.veterinary_cost + costs.breeding_cost)
    feed_costs = feed_consumption * costs.feed_cost_per_kg

    return fixed + animal_costs + feed_costs
end

# =============================================================================
# PRODUCTION SYSTEM (COMPLETE)
# =============================================================================

"""
    ProductionSystem

Complete production system specification integrating genetics with economics.

# Fields
- `name::String`: System identifier
- `species::Symbol`: Species (:cattle, :sheep, :swine, :poultry, :dairy)
- `environment::ProductionEnvironment`: Production environment
- `pricing::PricingStructure`: Market pricing
- `costs::CostStructure`: Cost structure
- `planning_horizon::Int`: Planning horizon (years)
- `discount_rate::Float64`: Annual discount rate
- `herd_size::Int`: Target herd/flock size

# Example
```julia
system = ProductionSystem(
    name = "Commercial Beef Operation",
    species = :cattle,
    environment = beef_environment,
    pricing = beef_pricing,
    costs = beef_costs,
    planning_horizon = 10,
    discount_rate = 0.05,
    herd_size = 500
)
```
"""
struct ProductionSystem
    name::String
    species::Symbol
    environment::ProductionEnvironment
    pricing::PricingStructure
    costs::CostStructure
    planning_horizon::Int
    discount_rate::Float64
    herd_size::Int

    function ProductionSystem(name, species, environment, pricing, costs,
                              planning_horizon, discount_rate, herd_size)
        @assert species ∈ [:cattle, :sheep, :swine, :poultry, :dairy, :other]
        @assert planning_horizon > 0 "Planning horizon must be positive"
        @assert 0 ≤ discount_rate < 1 "Discount rate must be in [0, 1)"
        @assert herd_size > 0 "Herd size must be positive"

        new(name, species, environment, pricing, costs, planning_horizon,
            discount_rate, herd_size)
    end
end

# =============================================================================
# BIOLOGICAL PRODUCTION FUNCTIONS
# =============================================================================

"""
    growth_curve(t::Float64, A::Float64, B::Float64, k::Float64;
                model::Symbol = :gompertz) -> Float64

Compute body weight at age t using standard growth models.

# Models
- `:gompertz`: W(t) = A × exp(-B × exp(-k×t))
- `:logistic`: W(t) = A / (1 + B × exp(-k×t))
- `:vonbertalanffy`: W(t) = A × (1 - B × exp(-k×t))³
- `:brody`: W(t) = A × (1 - B × exp(-k×t))

# Parameters
- `A`: Asymptotic (mature) weight
- `B`: Integration constant (determines initial weight)
- `k`: Maturation rate

# Example
```julia
# Beef cattle growth (Gompertz)
weight = growth_curve(365.0, 600.0, 2.5, 0.004)  # Weight at 1 year
```
"""
function growth_curve(t::Float64, A::Float64, B::Float64, k::Float64;
                     model::Symbol = :gompertz)
    @assert A > 0 "Asymptotic weight must be positive"
    @assert k > 0 "Maturation rate must be positive"
    @assert t ≥ 0 "Age must be non-negative"

    if model == :gompertz
        return A * exp(-B * exp(-k * t))
    elseif model == :logistic
        return A / (1 + B * exp(-k * t))
    elseif model == :vonbertalanffy
        return A * (1 - B * exp(-k * t))^3
    elseif model == :brody
        return A * (1 - B * exp(-k * t))
    else
        error("Unknown growth model: $model")
    end
end

"""
    feed_intake(body_weight::Float64, daily_gain::Float64;
               maintenance_coef::Float64 = 0.077,
               gain_coef::Float64 = 0.35) -> Float64

Estimate daily feed intake (kg DM) using NRC-style equations.

# Formula
DMI = maintenance_coef × BW^0.75 + gain_coef × ADG × BW^0.75

# Arguments
- `body_weight`: Current body weight (kg)
- `daily_gain`: Average daily gain (kg/day)
- `maintenance_coef`: Maintenance requirement coefficient
- `gain_coef`: Gain requirement coefficient

# Returns
- Daily dry matter intake (kg/day)
"""
function feed_intake(body_weight::Float64, daily_gain::Float64;
                    maintenance_coef::Float64 = 0.077,
                    gain_coef::Float64 = 0.35)
    @assert body_weight > 0 "Body weight must be positive"
    @assert daily_gain ≥ 0 "Daily gain must be non-negative"

    metabolic_weight = body_weight^0.75
    maintenance = maintenance_coef * metabolic_weight
    gain_requirement = gain_coef * daily_gain * metabolic_weight

    return maintenance + gain_requirement
end

"""
    feed_efficiency(total_gain::Float64, total_feed::Float64;
                   inverse::Bool = false) -> Float64

Calculate feed efficiency metrics.

# Arguments
- `total_gain`: Total weight gain (kg)
- `total_feed`: Total feed consumed (kg DM)
- `inverse`: If true, return feed conversion ratio (FCR); else return gain:feed

# Returns
- Feed efficiency (gain/feed) or FCR (feed/gain) if inverse=true
"""
function feed_efficiency(total_gain::Float64, total_feed::Float64; inverse::Bool = false)
    @assert total_gain > 0 "Total gain must be positive"
    @assert total_feed > 0 "Total feed must be positive"

    if inverse
        return total_feed / total_gain  # FCR
    else
        return total_gain / total_feed  # G:F
    end
end

"""
    lactation_curve(dim::Float64, a::Float64, b::Float64, c::Float64;
                   model::Symbol = :wood) -> Float64

Compute daily milk yield at a given days in milk (DIM).

# Models
- `:wood`: y = a × DIM^b × exp(-c × DIM)  (Wood, 1967)
- `:wilmink`: y = a + b × exp(-0.05 × DIM) + c × DIM (Wilmink, 1987)
- `:ali_schaeffer`: 5-parameter model for extended lactations

# Parameters (Wood model)
- `a`: Scale parameter
- `b`: Rate of increase to peak
- `c`: Rate of decline after peak

# Example
```julia
# Daily milk yield at 100 DIM
milk = lactation_curve(100.0, 20.0, 0.2, 0.003)
```
"""
function lactation_curve(dim::Float64, a::Float64, b::Float64, c::Float64;
                        model::Symbol = :wood)
    @assert dim > 0 "Days in milk must be positive"

    if model == :wood
        return a * dim^b * exp(-c * dim)
    elseif model == :wilmink
        return a + b * exp(-0.05 * dim) + c * dim
    else
        error("Unknown lactation model: $model")
    end
end

"""
    reproduction_rate(conception_rate::Float64, calving_interval::Float64,
                     calf_survival::Float64) -> Float64

Calculate effective reproduction rate (calves/female/year).

# Formula
RR = (conception_rate × calf_survival × 365) / calving_interval

# Arguments
- `conception_rate`: Probability of conception per breeding
- `calving_interval`: Average calving interval (days)
- `calf_survival`: Calf survival rate to weaning
"""
function reproduction_rate(conception_rate::Float64, calving_interval::Float64,
                          calf_survival::Float64)
    @assert 0 ≤ conception_rate ≤ 1 "Conception rate must be in [0, 1]"
    @assert calving_interval > 0 "Calving interval must be positive"
    @assert 0 ≤ calf_survival ≤ 1 "Calf survival must be in [0, 1]"

    return (conception_rate * calf_survival * 365) / calving_interval
end

# =============================================================================
# REVENUE AND PROFIT CALCULATIONS
# =============================================================================

"""
    calculate_revenue(system::ProductionSystem, production::Dict{String, Float64};
                     month::Int = 6) -> Float64

Calculate total revenue from production outputs.

# Arguments
- `system`: Production system
- `production`: Dictionary of products and quantities
- `month`: Month of sale (for seasonal pricing)

# Example
```julia
revenue = calculate_revenue(system, Dict("beef" => 500.0, "hides" => 100.0))
```
"""
function calculate_revenue(system::ProductionSystem, production::Dict{String, Float64};
                          month::Int = 6)
    total = 0.0
    for (product, quantity) in production
        price = calculate_price(system.pricing, quantity; month = month)
        total += price
    end
    return total
end

"""
    calculate_profit(revenue::Float64, costs::Float64) -> Float64

Calculate profit from revenue and costs.
"""
calculate_profit(revenue::Float64, costs::Float64) = revenue - costs

"""
    net_present_value(cash_flows::Vector{Float64}, discount_rate::Float64) -> Float64

Calculate net present value of a series of cash flows.

# Formula
NPV = Σ CF_t / (1 + r)^t

# Arguments
- `cash_flows`: Vector of annual cash flows (starting from year 0)
- `discount_rate`: Annual discount rate

# Example
```julia
npv = net_present_value([-100000, 30000, 35000, 40000, 45000], 0.08)
```
"""
function net_present_value(cash_flows::Vector{Float64}, discount_rate::Float64)
    @assert 0 ≤ discount_rate < 1 "Discount rate must be in [0, 1)"

    npv = 0.0
    for (t, cf) in enumerate(cash_flows)
        npv += cf / (1 + discount_rate)^(t - 1)
    end
    return npv
end

"""
    internal_rate_of_return(cash_flows::Vector{Float64};
                           tol::Float64 = 1e-6, max_iter::Int = 100) -> Float64

Calculate internal rate of return (IRR) using Newton-Raphson method.

# Arguments
- `cash_flows`: Vector of annual cash flows (starting from year 0)
- `tol`: Convergence tolerance
- `max_iter`: Maximum iterations

# Returns
- IRR as a decimal (e.g., 0.12 for 12%)
"""
function internal_rate_of_return(cash_flows::Vector{Float64};
                                tol::Float64 = 1e-6, max_iter::Int = 100)
    # NPV function and its derivative
    function npv_and_derivative(r)
        npv = 0.0
        dnpv = 0.0
        for (t, cf) in enumerate(cash_flows)
            discount = (1 + r)^(t - 1)
            npv += cf / discount
            if t > 1
                dnpv -= (t - 1) * cf / ((1 + r)^t)
            end
        end
        return npv, dnpv
    end

    # Initial guess
    r = 0.1

    for _ in 1:max_iter
        npv, dnpv = npv_and_derivative(r)
        if abs(npv) < tol
            return r
        end
        if abs(dnpv) < 1e-10
            # Derivative too small, use bisection step
            r += 0.01
            continue
        end
        r_new = r - npv / dnpv
        r_new = clamp(r_new, -0.99, 10.0)  # Keep in reasonable range
        r = r_new
    end

    @warn "IRR did not converge"
    return r
end

"""
    break_even_price(total_costs::Float64, quantity::Float64) -> Float64

Calculate break-even price per unit.
"""
break_even_price(total_costs::Float64, quantity::Float64) = total_costs / quantity

"""
    break_even_quantity(fixed_costs::Float64, price::Float64,
                       variable_cost::Float64) -> Float64

Calculate break-even quantity.

# Formula
Q = Fixed_Costs / (Price - Variable_Cost)
"""
function break_even_quantity(fixed_costs::Float64, price::Float64, variable_cost::Float64)
    margin = price - variable_cost
    @assert margin > 0 "Price must exceed variable cost"
    return fixed_costs / margin
end

# =============================================================================
# PRODUCTION CONSTRAINTS
# =============================================================================

"""
    ResourceConstraint

Defines a resource constraint in the production system.

# Fields
- `name::String`: Constraint identifier
- `resource::String`: Resource type
- `available::Float64`: Total available amount
- `usage_rate::Float64`: Usage rate per animal
- `elastic::Bool`: Whether constraint can be relaxed at additional cost
- `shadow_price::Float64`: Cost to relax constraint by one unit
"""
struct ResourceConstraint
    name::String
    resource::String
    available::Float64
    usage_rate::Float64
    elastic::Bool
    shadow_price::Float64
end

"""
    check_constraint(constraint::ResourceConstraint, n_animals::Int) -> NamedTuple

Check if a constraint is satisfied.

# Returns
Named tuple with:
- `satisfied`: Boolean indicating if constraint met
- `utilization`: Proportion of resource used
- `slack`: Unused resource amount
"""
function check_constraint(constraint::ResourceConstraint, n_animals::Int)
    used = n_animals * constraint.usage_rate
    satisfied = used ≤ constraint.available
    utilization = used / constraint.available
    slack = max(0.0, constraint.available - used)

    return (satisfied = satisfied, utilization = utilization, slack = slack)
end

"""
    optimal_herd_size(constraints::Vector{ResourceConstraint}) -> Int

Determine optimal herd size given resource constraints.

# Algorithm
Find the minimum across all constraints of (available / usage_rate)
"""
function optimal_herd_size(constraints::Vector{ResourceConstraint})
    sizes = [floor(Int, c.available / c.usage_rate) for c in constraints]
    return minimum(sizes)
end

# =============================================================================
# AGE STRUCTURE AND HERD DYNAMICS
# =============================================================================

"""
    stable_age_distribution(survival::Vector{Float64}, culling::Vector{Float64},
                           reproductive::Vector{Float64}) -> Vector{Float64}

Compute the stable age distribution for a population.

# Arguments
- `survival`: Annual survival rate by age class
- `culling`: Voluntary culling rate by age class
- `reproductive`: Offspring per female by age class

# Algorithm
Uses matrix population model (Leslie matrix) eigenvalue analysis.

# Returns
- Normalized age distribution vector
"""
function stable_age_distribution(survival::Vector{Float64}, culling::Vector{Float64},
                                reproductive::Vector{Float64})
    n = length(survival)
    @assert length(culling) == n && length(reproductive) == n "All vectors must have same length"

    # Build Leslie matrix
    L = zeros(n, n)

    # First row: reproduction (modified by survival)
    for j in 1:n
        L[1, j] = reproductive[j] * survival[j] * (1 - culling[j])
    end

    # Sub-diagonal: survival transitions
    for i in 2:n
        L[i, i-1] = survival[i-1] * (1 - culling[i-1])
    end

    # Find dominant eigenvector
    F = eigen(L)
    λ_max_idx = argmax(real.(F.values))
    w = real.(F.vectors[:, λ_max_idx])

    # Normalize to proportions
    w = abs.(w)
    return w ./ sum(w)
end

"""
    replacement_rate_from_age_structure(age_dist::Vector{Float64},
                                       survival::Vector{Float64},
                                       culling::Vector{Float64}) -> Float64

Calculate annual replacement rate needed to maintain stable population.

# Formula
RR = Proportion in youngest age class / Survival to first age class
"""
function replacement_rate_from_age_structure(age_dist::Vector{Float64},
                                            survival::Vector{Float64},
                                            culling::Vector{Float64})
    return age_dist[1] / (survival[1] * (1 - culling[1]))
end

"""
    project_herd(initial::Vector{Int}, survival::Vector{Float64},
                culling::Vector{Float64}, replacements::Int,
                n_years::Int) -> Matrix{Int}

Project herd composition over time.

# Arguments
- `initial`: Initial herd by age class
- `survival`: Annual survival rates
- `culling`: Annual voluntary culling rates
- `replacements`: Annual number of replacement animals
- `n_years`: Number of years to project

# Returns
- Matrix of herd composition (years × age classes)
"""
function project_herd(initial::Vector{Int}, survival::Vector{Float64},
                     culling::Vector{Float64}, replacements::Int, n_years::Int)
    n_ages = length(initial)
    herd = zeros(Int, n_years + 1, n_ages)
    herd[1, :] = initial

    for year in 1:n_years
        # Age animals with mortality and culling
        for age in 2:n_ages
            surviving = round(Int, herd[year, age-1] * survival[age-1] * (1 - culling[age-1]))
            herd[year + 1, age] = surviving
        end

        # Add replacements to youngest class
        herd[year + 1, 1] = replacements
    end

    return herd
end
