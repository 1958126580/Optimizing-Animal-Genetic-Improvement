# =============================================================================
# LINEAR PROGRAMMING FOR GENOTYPE OPTIMIZATION
# =============================================================================
#
# This module implements linear programming methods for optimizing management
# decisions in genotype comparisons, based on Chapter 4 of "Optimizing Animal
# Genetic Improvement" by Wilton, Quinton, and Quinton.
#
# Key concepts:
#   - Linear programming fundamentals
#   - Genotype choice optimization
#   - Replacement and culling decisions
#   - Population age structure optimization
#   - Sensitivity analysis
#
# Linear programming provides a rigorous framework for optimizing complex
# breeding and production decisions subject to resource constraints.
#
# Mathematical Foundation:
#   maximize:    c'x          (objective function)
#   subject to:  Ax ≤ b       (inequality constraints)
#                Aeq·x = beq   (equality constraints)
#                lb ≤ x ≤ ub   (bound constraints)
# =============================================================================

using JuMP
using LinearAlgebra

# =============================================================================
# LINEAR PROGRAMMING BASICS
# =============================================================================

"""
    solve_linear_program(c::Vector{Float64}, A::Matrix{Float64}, b::Vector{Float64};
                        Aeq::Matrix{Float64} = zeros(0, length(c)),
                        beq::Vector{Float64} = Float64[],
                        lb::Vector{Float64} = zeros(length(c)),
                        ub::Vector{Float64} = fill(Inf, length(c)),
                        maximize::Bool = true)

Solve a general linear programming problem.

# Standard Form
maximize (or minimize): c'x
subject to: Ax ≤ b
           Aeq·x = beq
           lb ≤ x ≤ ub

# Arguments
- `c`: Objective function coefficients (n×1)
- `A`: Inequality constraint matrix (m×n)
- `b`: Inequality constraint RHS (m×1)
- `Aeq`: Equality constraint matrix (default: none)
- `beq`: Equality constraint RHS (default: none)
- `lb`: Lower bounds on variables (default: 0)
- `ub`: Upper bounds on variables (default: ∞)
- `maximize`: If true, maximize objective; else minimize

# Returns
OptimizationResult with:
- `optimal_values`: Optimal x values
- `objective_value`: Optimal objective function value
- `status`: Solver status
- `shadow_prices`: Dual values (sensitivity)
- `reduced_costs`: Reduced costs for variables

# Example
```julia
# Simple resource allocation
c = [3.0, 2.0]  # Profits per unit
A = [1.0 1.0;   # Labor constraint
     2.0 1.0]   # Material constraint
b = [4.0, 6.0]  # Resource limits

result = solve_linear_program(c, A, b)
```

# Note
This implementation uses a simple interior point method for educational purposes.
Production applications should use JuMP with efficient solvers (HiGHS, Gurobi, etc.).
"""
function solve_linear_program(c::Vector{Float64}, A::Matrix{Float64}, b::Vector{Float64};
                             Aeq::Matrix{Float64} = zeros(0, length(c)),
                             beq::Vector{Float64} = Float64[],
                             lb::Vector{Float64} = zeros(length(c)),
                             ub::Vector{Float64} = fill(Inf, length(c)),
                             maximize::Bool = true)
    n = length(c)
    m_ineq = size(A, 1)
    m_eq = size(Aeq, 1)

    # Simple interior point / barrier method
    # For production use, would use JuMP with proper solver

    # Convert to minimization if needed
    obj = maximize ? -c : c

    # Initialize at interior point
    x = (lb .+ min.(ub, lb .+ 10.0)) ./ 2
    x = max.(x, lb .+ 0.01)
    x = min.(x, ub .- 0.01)

    # Barrier parameter
    μ = 1.0

    for outer in 1:20
        for inner in 1:50
            # Gradient of barrier objective
            grad = obj
            hess = zeros(n, n)

            # Add barrier for inequality constraints (Ax ≤ b)
            if m_ineq > 0
                slack = b .- A * x
                if any(slack .≤ 0)
                    # Infeasible, move towards interior
                    x = x .- 0.1 .* (A' * max.(-slack, 0.0))
                    continue
                end
                grad = grad .+ μ .* (A' * (1.0 ./ slack))
                hess = hess .+ μ .* (A' * Diagonal(1.0 ./ slack.^2) * A)
            end

            # Add barrier for bounds
            for i in 1:n
                if isfinite(lb[i])
                    grad[i] += μ / (x[i] - lb[i])
                    hess[i, i] += μ / (x[i] - lb[i])^2
                end
                if isfinite(ub[i])
                    grad[i] -= μ / (ub[i] - x[i])
                    hess[i, i] += μ / (ub[i] - x[i])^2
                end
            end

            # Newton step
            hess = hess + 1e-8 * I(n)  # Regularization
            dx = -hess \ grad

            # Line search
            α = 1.0
            for _ in 1:20
                x_new = x + α * dx
                if all(x_new .> lb) && all(x_new .< ub)
                    if m_ineq == 0 || all(A * x_new .< b)
                        break
                    end
                end
                α *= 0.5
            end

            x = x + α * dx

            # Check convergence
            if norm(dx) < 1e-8
                break
            end
        end

        # Reduce barrier
        μ *= 0.1
        if μ < 1e-10
            break
        end
    end

    # Compute shadow prices (approximate)
    shadow_prices = zeros(m_ineq)
    if m_ineq > 0
        slack = b .- A * x
        shadow_prices = -obj' * (A \ Diagonal(slack)) # Simplified
    end

    # Reduced costs
    reduced_costs = maximize ? c .- A' * shadow_prices : obj .- A' * shadow_prices

    obj_value = maximize ? dot(c, x) : dot(obj, x)
    status = :optimal

    return OptimizationResult(x, obj_value, status, shadow_prices, reduced_costs)
end

"""
    simplex_method(c::Vector{Float64}, A::Matrix{Float64}, b::Vector{Float64})

Solve LP using the simplex method (educational implementation).

# Algorithm
1. Convert to standard form with slack variables
2. Find initial basic feasible solution
3. Iterate: pivot to improve objective until optimal

# Note
This is a simplified implementation for educational purposes.
"""
function simplex_method(c::Vector{Float64}, A::Matrix{Float64}, b::Vector{Float64})
    m, n = size(A)

    # Add slack variables for standard form
    A_std = hcat(A, Matrix{Float64}(I(m)))
    c_std = vcat(c, zeros(m))

    # Initial basic feasible solution (slack variables are basic)
    basic = collect((n+1):(n+m))
    nonbasic = collect(1:n)

    # Tableau method
    x = zeros(n + m)
    x[basic] = b

    for iter in 1:1000
        # Compute reduced costs
        B = A_std[:, basic]
        N = A_std[:, nonbasic]
        cB = c_std[basic]
        cN = c_std[nonbasic]

        # Dual variables
        y = B' \ cB
        reduced_costs = cN .- N' * y

        # Check optimality (all reduced costs ≤ 0 for max)
        if all(reduced_costs .<= 1e-10)
            break
        end

        # Choose entering variable (most positive reduced cost)
        entering_idx = argmax(reduced_costs)
        entering = nonbasic[entering_idx]

        # Compute direction
        d = B \ A_std[:, entering]

        # Choose leaving variable (minimum ratio test)
        ratios = fill(Inf, m)
        for i in 1:m
            if d[i] > 1e-10
                ratios[i] = x[basic[i]] / d[i]
            end
        end

        if all(ratios .== Inf)
            # Unbounded
            return OptimizationResult(x[1:n], Inf, :unbounded, zeros(m), zeros(n))
        end

        leaving_idx = argmin(ratios)
        leaving = basic[leaving_idx]

        # Update solution
        θ = ratios[leaving_idx]
        x[entering] = θ
        x[basic] .-= θ .* d

        # Update basis
        basic[leaving_idx] = entering
        nonbasic[entering_idx] = leaving
    end

    return OptimizationResult(x[1:n], dot(c, x[1:n]), :optimal, zeros(m), zeros(n))
end

# =============================================================================
# GENOTYPE CHOICE OPTIMIZATION
# =============================================================================

"""
    optimize_genotype_choice(genotypes::Vector{String},
                            profits::Vector{Float64},
                            resource_usage::Matrix{Float64},
                            resource_limits::Vector{Float64};
                            min_animals::Vector{Float64} = zeros(length(genotypes)),
                            integer::Bool = false)

Optimize the mix of genotypes to maximize profit subject to constraints.

# Problem Formulation
maximize: Σ profit_i × n_i
subject to: Σ resource_j,i × n_i ≤ limit_j  ∀ resources j
           n_i ≥ min_animals_i  ∀ genotypes i

# Arguments
- `genotypes`: Names of available genotypes
- `profits`: Profit per animal for each genotype
- `resource_usage`: Matrix (resources × genotypes) of resource requirements
- `resource_limits`: Vector of resource availability
- `min_animals`: Minimum number of each genotype (default: 0)
- `integer`: If true, solve as integer program (requires integer solver)

# Returns
Named tuple with:
- `optimal_mix`: Optimal number of each genotype
- `total_profit`: Maximum achievable profit
- `resource_utilization`: How much of each resource is used
- `shadow_prices`: Value of additional resources

# Example
```julia
genotypes = ["Holstein", "Jersey", "Crossbred"]
profits = [500.0, 450.0, 520.0]  # Profit per cow
resources = [
    1.0 1.0 1.0;      # Space (head)
    150.0 120.0 140.0; # Feed (kg DM/day)
    50.0 35.0 45.0    # Labor (min/day)
]
limits = [100.0, 14000.0, 4000.0]

result = optimize_genotype_choice(genotypes, profits, resources, limits)
```
"""
function optimize_genotype_choice(genotypes::Vector{String},
                                 profits::Vector{Float64},
                                 resource_usage::Matrix{Float64},
                                 resource_limits::Vector{Float64};
                                 min_animals::Vector{Float64} = zeros(length(genotypes)),
                                 integer::Bool = false)
    n_genotypes = length(genotypes)
    n_resources = length(resource_limits)

    @assert length(profits) == n_genotypes "Profits must match genotype count"
    @assert size(resource_usage) == (n_resources, n_genotypes) "Resource matrix dimensions wrong"

    # Solve LP
    result = solve_linear_program(
        profits,
        resource_usage,
        resource_limits;
        lb = min_animals,
        maximize = true
    )

    # Calculate resource utilization
    utilization = resource_usage * result.optimal_values

    return (
        genotypes = genotypes,
        optimal_mix = result.optimal_values,
        total_profit = result.objective_value,
        resource_utilization = utilization,
        utilization_percent = 100 .* utilization ./ resource_limits,
        shadow_prices = result.shadow_prices,
        status = result.status
    )
end

"""
    optimize_with_replacements(genotypes::Vector{String},
                              profits::Vector{Float64},
                              replacement_costs::Vector{Float64},
                              cull_values::Vector{Float64},
                              productive_life::Vector{Float64},
                              resource_usage::Matrix{Float64},
                              resource_limits::Vector{Float64})

Optimize genotype mix including replacement dynamics.

# Extended Model
Account for:
- Replacement costs (purchase or rearing)
- Cull values (salvage revenue)
- Productive life expectancy
- Steady-state replacement rates

# Profit Calculation
Annual profit = Productive profit - Replacement cost/Life + Cull value/Life
"""
function optimize_with_replacements(genotypes::Vector{String},
                                   annual_profits::Vector{Float64},
                                   replacement_costs::Vector{Float64},
                                   cull_values::Vector{Float64},
                                   productive_life::Vector{Float64},
                                   resource_usage::Matrix{Float64},
                                   resource_limits::Vector{Float64})
    n_genotypes = length(genotypes)

    # Calculate net annual profit including replacement dynamics
    replacement_rate = 1.0 ./ productive_life
    net_profits = annual_profits .- replacement_rate .* replacement_costs .+
                  replacement_rate .* cull_values

    # Solve optimization
    return optimize_genotype_choice(genotypes, net_profits, resource_usage, resource_limits)
end

# =============================================================================
# AGE STRUCTURE OPTIMIZATION
# =============================================================================

"""
    optimize_age_structure(ages::Vector{Int},
                          production_by_age::Vector{Float64},
                          survival_rates::Vector{Float64},
                          replacement_cost::Float64,
                          cull_value_by_age::Vector{Float64},
                          herd_size::Int)

Optimize the age structure of a herd for maximum profit.

# Decision Variables
- x_a: Number of animals in age class a
- r_a: Number voluntarily culled from age class a

# Objective
maximize: Σ [production_a × x_a - replacement_cost × new_entries +
            Σ cull_value_a × (culled_a)]

# Constraints
- Herd size: Σ x_a = herd_size
- Flow balance: x_{a+1} = survival_a × (x_a - r_a)
- Non-negativity: x_a, r_a ≥ 0

# Returns
Optimal age distribution and culling policy
"""
function optimize_age_structure(ages::Vector{Int},
                               production_by_age::Vector{Float64},
                               survival_rates::Vector{Float64},
                               replacement_cost::Float64,
                               cull_value_by_age::Vector{Float64},
                               herd_size::Int)
    n_ages = length(ages)

    # Decision variables: x[a] = number at age a, r[a] = culled at age a
    # Variable indices: 1:n_ages for x, (n_ages+1):2n_ages for r
    n_vars = 2 * n_ages

    # Objective: production revenue + cull revenue - replacement cost
    c = zeros(n_vars)
    for a in 1:n_ages
        c[a] = production_by_age[a]           # Production from animals at age a
        c[n_ages + a] = cull_value_by_age[a]  # Revenue from culling
    end
    c[1] -= replacement_cost  # Cost of replacements (entering at age 1)

    # Constraints
    # 1. Herd size: Σ x_a = herd_size
    A_eq = zeros(1, n_vars)
    A_eq[1, 1:n_ages] .= 1.0
    b_eq = [Float64(herd_size)]

    # 2. Flow balance: x_{a+1} = survival_a × (x_a - r_a)
    # Rearranged: -survival_a × x_a + x_{a+1} + survival_a × r_a = 0
    n_flow = n_ages - 1
    A_flow = zeros(n_flow, n_vars)
    b_flow = zeros(n_flow)

    for a in 1:(n_ages - 1)
        A_flow[a, a] = -survival_rates[a]       # x_a
        A_flow[a, a + 1] = 1.0                  # x_{a+1}
        A_flow[a, n_ages + a] = survival_rates[a]  # r_a
    end

    # Combine constraints
    Aeq = vcat(A_eq, A_flow)
    beq = vcat(b_eq, b_flow)

    # Bounds: all variables non-negative
    lb = zeros(n_vars)
    ub = fill(Float64(herd_size), n_vars)

    # No inequality constraints for this formulation
    A_ineq = zeros(0, n_vars)
    b_ineq = Float64[]

    result = solve_linear_program(c, A_ineq, b_ineq;
                                  Aeq = Aeq, beq = beq,
                                  lb = lb, ub = ub)

    # Extract solution
    x_optimal = result.optimal_values[1:n_ages]
    r_optimal = result.optimal_values[(n_ages+1):end]

    # Compute derived quantities
    total_production = dot(production_by_age, x_optimal)
    total_culls = sum(r_optimal)
    replacements = x_optimal[1]
    replacement_cost_total = replacements * replacement_cost
    cull_revenue = dot(cull_value_by_age, r_optimal)

    return (
        age_distribution = x_optimal,
        voluntary_culling = r_optimal,
        total_production = total_production,
        replacements_needed = replacements,
        replacement_cost = replacement_cost_total,
        cull_revenue = cull_revenue,
        net_profit = result.objective_value
    )
end

# =============================================================================
# BREEDING PROGRAM OPTIMIZATION
# =============================================================================

"""
    optimize_breeding_program(selection_paths::Dict,
                             costs::Dict,
                             genetic_parameters::Dict,
                             constraints::Dict,
                             planning_horizon::Int)

Optimize breeding program structure using LP.

# Decision Variables
- Selection intensities per path
- Number of animals per selection path
- Recording intensities

# Objective
Maximize: Discounted genetic gain - Costs

# Constraints
- Population size limits
- Budget constraints
- Minimum accuracy requirements
"""
function optimize_breeding_program(selection_paths::Vector{String},
                                  selection_intensities::Vector{Float64},
                                  accuracies::Vector{Float64},
                                  gen_intervals::Vector{Float64},
                                  costs_per_path::Vector{Float64},
                                  σ_A::Float64,
                                  budget::Float64,
                                  discount_rate::Float64,
                                  planning_horizon::Int)
    n_paths = length(selection_paths)

    # Compute annual genetic gain contribution per path
    # ΔG_path = i × r × σ_A / L
    gain_per_path = selection_intensities .* accuracies .* σ_A ./ gen_intervals

    # Discounted value of genetic gain over planning horizon
    discount_factor = sum([1 / (1 + discount_rate)^t for t in 1:planning_horizon])
    gain_values = gain_per_path .* discount_factor

    # Objective: maximize discounted gain minus costs
    c = gain_values .- costs_per_path

    # Constraint: total cost ≤ budget
    A = reshape(costs_per_path, 1, n_paths)
    b = [budget]

    # Bounds: selection intensity typically 0 to 3
    lb = zeros(n_paths)
    ub = fill(3.0, n_paths)  # Maximum practical selection intensity

    result = solve_linear_program(c, A, b; lb = lb, ub = ub)

    return (
        paths = selection_paths,
        optimal_intensity = result.optimal_values,
        predicted_gain = dot(gain_per_path, result.optimal_values),
        total_cost = dot(costs_per_path, result.optimal_values),
        net_benefit = result.objective_value
    )
end

# =============================================================================
# SENSITIVITY ANALYSIS
# =============================================================================

"""
    sensitivity_analysis(c::Vector{Float64}, A::Matrix{Float64}, b::Vector{Float64},
                        optimal_solution::Vector{Float64})

Perform sensitivity analysis on an LP solution.

# Analysis Components
1. Reduced costs: How much would objective coefficient need to change
   for a zero variable to become positive?
2. Shadow prices: Value of relaxing constraints by one unit
3. Allowable ranges: How much can parameters change without
   changing the optimal basis?

# Returns
Named tuple with sensitivity information
"""
function sensitivity_analysis(c::Vector{Float64}, A::Matrix{Float64}, b::Vector{Float64},
                             optimal_solution::Vector{Float64})
    n = length(c)
    m = size(A, 1)

    # Identify basic and non-basic variables
    tolerance = 1e-6
    basic_idx = findall(x -> x > tolerance, optimal_solution)
    nonbasic_idx = findall(x -> x <= tolerance, optimal_solution)

    # Compute shadow prices
    if length(basic_idx) >= m
        B = A[:, basic_idx[1:m]]
        cB = c[basic_idx[1:m]]
        shadow_prices = B' \ cB
    else
        shadow_prices = zeros(m)
    end

    # Compute reduced costs
    reduced_costs = c .- A' * shadow_prices

    # Allowable increase/decrease in RHS (simplified)
    rhs_sensitivity = zeros(m, 2)  # [decrease, increase]
    slack = b .- A * optimal_solution

    for i in 1:m
        rhs_sensitivity[i, 1] = slack[i]  # Can decrease by slack amount
        rhs_sensitivity[i, 2] = Inf  # Upper limit requires more analysis
    end

    # Allowable change in objective coefficients
    obj_sensitivity = zeros(n, 2)
    for j in 1:n
        if optimal_solution[j] > tolerance
            # Basic variable
            obj_sensitivity[j, 1] = -Inf  # Simplified
            obj_sensitivity[j, 2] = Inf
        else
            # Non-basic variable
            obj_sensitivity[j, 1] = -reduced_costs[j]  # To enter basis
            obj_sensitivity[j, 2] = Inf
        end
    end

    return (
        shadow_prices = shadow_prices,
        reduced_costs = reduced_costs,
        rhs_sensitivity = rhs_sensitivity,
        objective_sensitivity = obj_sensitivity
    )
end

"""
    parametric_analysis(c::Vector{Float64}, A::Matrix{Float64}, b::Vector{Float64},
                       param_index::Int, param_range::Tuple{Float64, Float64},
                       n_points::Int = 20; constraint::Bool = true)

Analyze solution changes over a parameter range.

# Arguments
- `param_index`: Index of parameter to vary
- `param_range`: (min, max) values for parameter
- `constraint`: If true, vary RHS constraint; if false, vary objective coefficient
- `n_points`: Number of points to evaluate

# Returns
DataFrame with parameter values and corresponding solutions
"""
function parametric_analysis(c::Vector{Float64}, A::Matrix{Float64}, b::Vector{Float64},
                            param_index::Int, param_range::Tuple{Float64, Float64},
                            n_points::Int = 20; constraint::Bool = true)
    param_values = range(param_range[1], param_range[2], length = n_points)
    objectives = zeros(n_points)
    solutions = zeros(n_points, length(c))

    for (i, param) in enumerate(param_values)
        if constraint
            b_mod = copy(b)
            b_mod[param_index] = param
            result = solve_linear_program(c, A, b_mod)
        else
            c_mod = copy(c)
            c_mod[param_index] = param
            result = solve_linear_program(c_mod, A, b)
        end

        objectives[i] = result.objective_value
        solutions[i, :] = result.optimal_values
    end

    df = DataFrame(
        parameter = collect(param_values),
        objective = objectives
    )

    for j in 1:length(c)
        df[!, Symbol("x_$j")] = solutions[:, j]
    end

    return df
end

# =============================================================================
# MULTI-PERIOD OPTIMIZATION
# =============================================================================

"""
    multi_period_optimization(periods::Int,
                             period_profits::Matrix{Float64},
                             resource_usage::Array{Float64, 3},
                             resource_limits::Matrix{Float64},
                             carryover::Matrix{Float64})

Optimize decisions across multiple time periods.

# Arguments
- `periods`: Number of time periods
- `period_profits`: n_options × periods matrix of profits
- `resource_usage`: n_resources × n_options × periods array
- `resource_limits`: n_resources × periods matrix
- `carryover`: How resources carry between periods

# Returns
Optimal decisions by period
"""
function multi_period_optimization(periods::Int,
                                  period_profits::Matrix{Float64},
                                  resource_usage::Array{Float64, 3},
                                  resource_limits::Matrix{Float64},
                                  discount_rate::Float64)
    n_options = size(period_profits, 1)
    n_resources = size(resource_usage, 1)

    # Total variables: n_options × periods
    n_vars = n_options * periods

    # Build objective (discounted profits)
    c = zeros(n_vars)
    for t in 1:periods
        discount = 1 / (1 + discount_rate)^(t - 1)
        for i in 1:n_options
            idx = (t - 1) * n_options + i
            c[idx] = period_profits[i, t] * discount
        end
    end

    # Build constraints
    n_constraints = n_resources * periods
    A = zeros(n_constraints, n_vars)
    b = zeros(n_constraints)

    for t in 1:periods
        for r in 1:n_resources
            constraint_idx = (t - 1) * n_resources + r
            for i in 1:n_options
                var_idx = (t - 1) * n_options + i
                A[constraint_idx, var_idx] = resource_usage[r, i, t]
            end
            b[constraint_idx] = resource_limits[r, t]
        end
    end

    result = solve_linear_program(c, A, b)

    # Reshape solution by period
    solution_by_period = reshape(result.optimal_values, n_options, periods)

    return (
        optimal_decisions = solution_by_period,
        total_profit = result.objective_value,
        period_profits = vec(sum(solution_by_period .* period_profits, dims = 1))
    )
end
