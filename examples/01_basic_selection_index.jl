# =============================================================================
# EXAMPLE 1: Basic Selection Index Construction
# =============================================================================
#
# This example demonstrates how to construct and interpret a multi-trait
# selection index for a beef cattle breeding program.
#
# Based on Chapter 7 of "Optimizing Animal Genetic Improvement"
# =============================================================================

using AnimalGeneticOptimization
using LinearAlgebra
using Printf

println("="^70)
println("EXAMPLE 1: Basic Selection Index Construction")
println("="^70)

# =============================================================================
# STEP 1: Define Genetic Parameters
# =============================================================================

println("\n--- Step 1: Define Genetic Parameters ---\n")

# Three traits for beef cattle:
# 1. Weaning Weight (WW) - kg
# 2. Post-Weaning Gain (PWG) - kg/day
# 3. Feed Efficiency (FE) - kg feed/kg gain (lower is better)

# Trait parameters
trait_names = ["Weaning Weight", "Post-Weaning Gain", "Feed Efficiency"]
units = ["kg", "kg/day", "kg/kg"]

# Heritabilities (from literature)
h2 = [0.30, 0.35, 0.25]

# Phenotypic variances
σ²_P = [400.0, 0.04, 0.16]

# Genetic correlations (symmetric matrix)
r_g = [
    1.00  0.50 -0.20;
    0.50  1.00 -0.35;
   -0.20 -0.35  1.00
]

# Phenotypic correlations
r_p = [
    1.00  0.40 -0.15;
    0.40  1.00 -0.25;
   -0.15 -0.25  1.00
]

println("Trait Parameters:")
println("-"^50)
for i in 1:3
    @printf("  %s: h² = %.2f, σ²_P = %.2f %s²\n",
            trait_names[i], h2[i], σ²_P[i], units[i])
end

# =============================================================================
# STEP 2: Construct Covariance Matrices
# =============================================================================

println("\n--- Step 2: Construct Covariance Matrices ---\n")

# Calculate genetic variances
σ²_A = h2 .* σ²_P
σ_A = sqrt.(σ²_A)
σ_P = sqrt.(σ²_P)

# Build genetic covariance matrix (G)
G = zeros(3, 3)
for i in 1:3, j in 1:3
    G[i, j] = r_g[i, j] * σ_A[i] * σ_A[j]
end

# Build phenotypic covariance matrix (P)
P = zeros(3, 3)
for i in 1:3, j in 1:3
    P[i, j] = r_p[i, j] * σ_P[i] * σ_P[j]
end

println("Genetic Covariance Matrix (G):")
print_matrix(G; name = "G", max_size = 3)

println("\nPhenotypic Covariance Matrix (P):")
print_matrix(P; name = "P", max_size = 3)

# =============================================================================
# STEP 3: Define Economic Weights
# =============================================================================

println("\n--- Step 3: Define Economic Weights ---\n")

# Economic values ($/unit change)
# WW: $2.50 per kg
# PWG: $500 per kg/day improvement
# FE: -$100 per kg/kg (negative because lower is better)

economic_values = [2.50, 500.0, -100.0]

println("Economic Weights:")
println("-"^50)
for i in 1:3
    @printf("  %s: \$%.2f per %s\n", trait_names[i], economic_values[i], units[i])
end

# Calculate relative emphasis
relative_emphasis = abs.(economic_values .* σ_A)
relative_pct = 100 .* relative_emphasis ./ sum(relative_emphasis)

println("\nRelative Emphasis (economic weight × genetic SD):")
for i in 1:3
    @printf("  %s: %.1f%%\n", trait_names[i], relative_pct[i])
end

# =============================================================================
# STEP 4: Construct Selection Index
# =============================================================================

println("\n--- Step 4: Construct Selection Index ---\n")

# Selection intensity (top 10% selected, approximately i = 1.76)
selection_intensity = 1.76

# Construct index
index = SelectionIndex(G, P, economic_values; selection_intensity = selection_intensity)

println("Selection Index Results:")
println("-"^50)

println("\nIndex Weights (b):")
for i in 1:3
    @printf("  b_%d (%s): %.4f\n", i, trait_names[i], index.b[i])
end

println("\nIndex Equation:")
println("  I = ", join([@sprintf("%.4f × %s", index.b[i], trait_names[i]) for i in 1:3], " + "))

# =============================================================================
# STEP 5: Evaluate Index Performance
# =============================================================================

println("\n--- Step 5: Evaluate Index Performance ---\n")

@printf("Selection Accuracy (r_IH): %.4f\n", index.accuracy)
@printf("  - Reliability (r²_IH): %.4f\n", index.accuracy^2)

println("\nExpected Response per Generation:")
println("-"^50)
for i in 1:3
    direction = index.response[i] > 0 ? "increase" : "decrease"
    @printf("  %s: %.4f %s (%s)\n",
            trait_names[i], abs(index.response[i]), units[i], direction)
end

@printf("\nAggregate Response (ΔH): \$%.2f per animal per generation\n",
        index.aggregate_response)

# =============================================================================
# STEP 6: Annual Genetic Gain
# =============================================================================

println("\n--- Step 6: Annual Genetic Gain ---\n")

# Generation interval (years)
generation_interval = 4.5

annual_gain = index.aggregate_response / generation_interval
annual_trait_gains = index.response ./ generation_interval

println("Generation Interval: $(generation_interval) years")
println("\nAnnual Genetic Gain:")
println("-"^50)
for i in 1:3
    @printf("  %s: %.4f %s/year\n", trait_names[i], annual_trait_gains[i], units[i])
end
@printf("\nAggregate Annual Gain: \$%.2f per animal per year\n", annual_gain)

# =============================================================================
# STEP 7: Cumulative Gain Projection
# =============================================================================

println("\n--- Step 7: 10-Year Cumulative Gain Projection ---\n")

println("Year | " * join([@sprintf("%12s", t) for t in trait_names], " | ") * " | Total Value")
println("-"^80)

cumulative_value = 0.0
for year in 1:10
    cumulative_traits = year .* annual_trait_gains
    cumulative_value += annual_gain

    trait_str = join([@sprintf("%12.3f", cumulative_traits[i]) for i in 1:3], " | ")
    @printf("%4d | %s | \$%10.2f\n", year, trait_str, cumulative_value)
end

# =============================================================================
# STEP 8: Sensitivity Analysis
# =============================================================================

println("\n--- Step 8: Economic Weight Sensitivity ---\n")

println("Effect of 10% increase in each economic weight:")
println("-"^50)

base_response = index.aggregate_response

for i in 1:3
    # Perturb weight by 10%
    perturbed_weights = copy(economic_values)
    perturbed_weights[i] *= 1.10

    # Recalculate index
    perturbed_index = SelectionIndex(G, P, perturbed_weights;
                                     selection_intensity = selection_intensity)

    change_pct = 100 * (perturbed_index.aggregate_response - base_response) / base_response
    @printf("  %s +10%%: Response changes by %.2f%%\n", trait_names[i], change_pct)
end

# =============================================================================
# SUMMARY
# =============================================================================

println("\n" * "="^70)
println("SUMMARY")
println("="^70)

println("""
Key Findings:
1. Index accuracy of $(round(index.accuracy, digits=3)) indicates good prediction ability
2. All three traits show expected improvement in desired direction
3. Aggregate economic response of \$$(round(index.aggregate_response, digits=2)) per generation
4. Over 10 years, cumulative genetic value of \$$(round(cumulative_value, digits=2)) per animal

Recommendations:
- Maintain balanced selection across all three traits
- Monitor genetic correlations over time
- Re-evaluate economic weights annually based on market conditions
""")
