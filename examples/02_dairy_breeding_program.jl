# =============================================================================
# EXAMPLE 2: Complete Dairy Cattle Breeding Program Analysis
# =============================================================================
#
# This comprehensive example demonstrates a full breeding program analysis
# including:
#   - Genetic parameter estimation
#   - Selection index construction
#   - Gene flow and long-term prediction
#   - Economic analysis
#   - Optimal contribution selection
#
# Based on Chapters 5-8 of "Optimizing Animal Genetic Improvement"
# =============================================================================

using AnimalGeneticOptimization
using LinearAlgebra
using Statistics
using Printf

println("="^70)
println("EXAMPLE 2: Complete Dairy Cattle Breeding Program")
println("="^70)

# =============================================================================
# PART 1: BREEDING OBJECTIVE DEFINITION
# =============================================================================

println("\n" * "="^70)
println("PART 1: BREEDING OBJECTIVE DEFINITION")
println("="^70)

# Define traits in the breeding objective
# 1. Milk Yield (MY) - kg/lactation
# 2. Fat Percentage (FP) - %
# 3. Protein Percentage (PP) - %
# 4. Somatic Cell Score (SCS) - score
# 5. Days Open (DO) - days
# 6. Productive Life (PL) - months

trait_info = [
    ("Milk Yield", "MY", "kg", 0.30, 1500000.0, 0.08, 1),      # h², σ²_P, economic value, direction
    ("Fat %", "FP", "%", 0.50, 0.04, 1.50, 1),
    ("Protein %", "PP", "%", 0.50, 0.03, 2.00, 1),
    ("Somatic Cell Score", "SCS", "score", 0.12, 0.50, -25.0, -1),
    ("Days Open", "DO", "days", 0.04, 900.0, -0.50, -1),
    ("Productive Life", "PL", "months", 0.08, 16.0, 15.0, 1)
]

n_traits = length(trait_info)

# Extract parameters
trait_names = [t[1] for t in trait_info]
trait_abbr = [t[2] for t in trait_info]
units = [t[3] for t in trait_info]
h2 = [t[4] for t in trait_info]
σ²_P = [t[5] for t in trait_info]
economic_values = [t[6] for t in trait_info]
directions = [t[7] for t in trait_info]

println("\nBreeding Objective Traits:")
println("-"^80)
@printf("%-20s %6s %8s %8s %10s %10s\n",
        "Trait", "Abbr", "h²", "σ²_P", "Econ. Wt", "Direction")
println("-"^80)
for (name, abbr, unit, h, σ², ev, dir) in trait_info
    dir_str = dir > 0 ? "↑" : "↓"
    @printf("%-20s %6s %8.2f %8.0f %10.2f %10s\n", name, abbr, h, σ², ev, dir_str)
end

# =============================================================================
# PART 2: GENETIC PARAMETERS
# =============================================================================

println("\n" * "="^70)
println("PART 2: GENETIC PARAMETERS")
println("="^70)

# Genetic correlations (from research literature)
r_g = [
    #  MY    FP     PP    SCS    DO     PL
    1.00 -0.40 -0.35  0.20  0.35 -0.10;  # MY
   -0.40  1.00  0.60 -0.05  0.00  0.05;  # FP
   -0.35  0.60  1.00 -0.05  0.00  0.10;  # PP
    0.20 -0.05 -0.05  1.00  0.15 -0.30;  # SCS
    0.35  0.00  0.00  0.15  1.00 -0.25;  # DO
   -0.10  0.05  0.10 -0.30 -0.25  1.00   # PL
]

# Phenotypic correlations
r_p = [
    1.00 -0.30 -0.25  0.15  0.25 -0.05;
   -0.30  1.00  0.50 -0.03  0.00  0.03;
   -0.25  0.50  1.00 -0.03  0.00  0.05;
    0.15 -0.03 -0.03  1.00  0.10 -0.20;
    0.25  0.00  0.00  0.10  1.00 -0.15;
   -0.05  0.03  0.05 -0.20 -0.15  1.00
]

# Construct covariance matrices
σ_A = sqrt.(h2 .* σ²_P)
σ_P = sqrt.(σ²_P)

G = zeros(n_traits, n_traits)
P = zeros(n_traits, n_traits)
for i in 1:n_traits, j in 1:n_traits
    G[i, j] = r_g[i, j] * σ_A[i] * σ_A[j]
    P[i, j] = r_p[i, j] * σ_P[i] * σ_P[j]
end

println("\nGenetic Standard Deviations:")
for i in 1:n_traits
    @printf("  %s: σ_A = %.2f %s\n", trait_names[i], σ_A[i], units[i])
end

println("\nKey Genetic Correlations:")
println("  MY-FP: $(r_g[1,2]) (antagonistic)")
println("  MY-PP: $(r_g[1,3]) (antagonistic)")
println("  MY-DO: $(r_g[1,5]) (unfavorable)")
println("  SCS-PL: $(r_g[4,6]) (favorable - healthier cows live longer)")

# =============================================================================
# PART 3: SELECTION INDEX
# =============================================================================

println("\n" * "="^70)
println("PART 3: SELECTION INDEX")
println("="^70)

# Different selection pathways with different intensities
pathways = [
    ("Sires of Sires (SS)", 2.67),    # Top 1%
    ("Sires of Dams (SD)", 2.06),      # Top 5%
    ("Dams of Sires (DS)", 1.76),      # Top 10%
    ("Dams of Dams (DD)", 0.80)        # Top 50%
]

println("\nSelection Pathways:")
println("-"^50)
for (name, intensity) in pathways
    @printf("  %-20s: i = %.2f\n", name, intensity)
end

# Construct index for sires of sires (most intense selection)
index_ss = SelectionIndex(G, P, economic_values; selection_intensity = 2.67)

println("\nSelection Index (Sires of Sires):")
println("-"^50)
println("Index Weights (b):")
for i in 1:n_traits
    @printf("  b[%s] = %10.6f\n", trait_abbr[i], index_ss.b[i])
end

@printf("\nAccuracy: r_IH = %.4f\n", index_ss.accuracy)

println("\nExpected Response (per generation):")
for i in 1:n_traits
    @printf("  Δ%s = %8.4f %s\n", trait_abbr[i], index_ss.response[i], units[i])
end

# =============================================================================
# PART 4: FOUR-PATH SELECTION MODEL
# =============================================================================

println("\n" * "="^70)
println("PART 4: GENE FLOW AND LONG-TERM PREDICTION")
println("="^70)

# Selection intensities
intensities = (SS = 2.67, SD = 2.06, DS = 1.76, DD = 0.80)

# Generation intervals (years)
intervals = (SS = 7.0, SD = 6.0, DS = 4.5, DD = 4.0)

# Accuracies (from genomic + pedigree information)
accuracies = (SS = 0.90, SD = 0.75, DS = 0.80, DD = 0.55)

# Average genetic SD across breeding objective
σ_H = sqrt(dot(economic_values, G * economic_values)) /
      sqrt(dot(economic_values, economic_values))

# Calculate four-path response
gene_flow = four_path_gene_flow(intensities, intervals, accuracies, σ_H)

println("\nFour-Path Gene Flow Analysis:")
println("-"^50)

println("\nResponse by Pathway (per generation):")
@printf("  Sires of Sires (SS): \$%.2f\n", gene_flow.response_per_path.SS)
@printf("  Sires of Dams (SD):  \$%.2f\n", gene_flow.response_per_path.SD)
@printf("  Dams of Sires (DS):  \$%.2f\n", gene_flow.response_per_path.DS)
@printf("  Dams of Dams (DD):   \$%.2f\n", gene_flow.response_per_path.DD)

println("\nPathway Contributions (%):")
@printf("  SS: %.1f%%\n", 100 * gene_flow.path_contributions.SS)
@printf("  SD: %.1f%%\n", 100 * gene_flow.path_contributions.SD)
@printf("  DS: %.1f%%\n", 100 * gene_flow.path_contributions.DS)
@printf("  DD: %.1f%%\n", 100 * gene_flow.path_contributions.DD)

@printf("\nMean Generation Interval: %.2f years\n", gene_flow.mean_generation_interval)
@printf("Annual Genetic Gain: \$%.2f per cow\n", gene_flow.annual_gain)

# =============================================================================
# PART 5: ECONOMIC ANALYSIS
# =============================================================================

println("\n" * "="^70)
println("PART 5: ECONOMIC ANALYSIS")
println("="^70)

# Program parameters
herd_size = 10000
annual_gain_per_cow = gene_flow.annual_gain
discount_rate = 0.05
planning_horizon = 20
expression_lag = 4.0  # Years until genetic gain expressed

# Breeding program costs
ai_cost_per_cow = 50.0
genotyping_cost_per_animal = 40.0
n_genotyped = 500
annual_program_cost = ai_cost_per_cow * herd_size + genotyping_cost_per_animal * n_genotyped

println("\nProgram Parameters:")
println("-"^50)
@printf("  Herd Size: %d cows\n", herd_size)
@printf("  Annual Genetic Gain: \$%.2f per cow\n", annual_gain_per_cow)
@printf("  Discount Rate: %.1f%%\n", 100 * discount_rate)
@printf("  Planning Horizon: %d years\n", planning_horizon)
@printf("  Expression Lag: %.1f years\n", expression_lag)

println("\nProgram Costs:")
@printf("  AI costs: \$%.0f/year\n", ai_cost_per_cow * herd_size)
@printf("  Genotyping: \$%.0f/year\n", genotyping_cost_per_animal * n_genotyped)
@printf("  Total Annual Cost: \$%.0f\n", annual_program_cost)

# Discounted genetic gain
dgg = discounted_genetic_gain(annual_gain_per_cow * herd_size, discount_rate,
                              expression_lag, planning_horizon)

println("\nDiscounted Returns Analysis:")
println("-"^50)
@printf("  Undiscounted Cumulative Gain: \$%.0f\n", dgg.undiscounted_gain)
@printf("  Discounted Cumulative Gain: \$%.0f\n", dgg.total_discounted_gain)
@printf("  Discount Factor: %.3f\n", dgg.discount_factor)

# NPV calculation
total_program_cost_npv = annual_program_cost * sum([1/(1+discount_rate)^t for t in 1:planning_horizon])
npv = dgg.total_discounted_gain - total_program_cost_npv

@printf("\nNet Present Value Analysis:\n")
@printf("  Discounted Benefits: \$%.0f\n", dgg.total_discounted_gain)
@printf("  Discounted Costs: \$%.0f\n", total_program_cost_npv)
@printf("  NPV: \$%.0f\n", npv)

roi = 100 * (dgg.total_discounted_gain - total_program_cost_npv) / total_program_cost_npv
@printf("  Return on Investment: %.1f%%\n", roi)

# =============================================================================
# PART 6: INBREEDING MANAGEMENT
# =============================================================================

println("\n" * "="^70)
println("PART 6: INBREEDING MANAGEMENT")
println("="^70)

# Effective population size analysis
n_bulls = 50    # Active AI bulls
n_cows = herd_size

Ne_basic = effective_population_size(n_bulls, n_cows)
target_dF = 0.005  # 0.5% per generation (sustainable)

@printf("\nEffective Population Size:")
@printf("\n  Based on breeding animals: Ne = %.0f\n", Ne_basic)

@printf("\nInbreeding Rate Analysis:\n")
actual_dF = 1 / (2 * Ne_basic)
@printf("  Expected ΔF per generation: %.4f (%.2f%%)\n", actual_dF, 100*actual_dF)
@printf("  Target ΔF per generation: %.4f (%.2f%%)\n", target_dF, 100*target_dF)

if actual_dF > target_dF
    @printf("\n  WARNING: Inbreeding rate exceeds sustainable level!\n")
    required_Ne = 1 / (2 * target_dF)
    @printf("  Required Ne for sustainability: %.0f\n", required_Ne)
else
    @printf("\n  OK: Inbreeding rate is within sustainable limits.\n")
end

# =============================================================================
# PART 7: OPTIMAL CONTRIBUTION SELECTION
# =============================================================================

println("\n" * "="^70)
println("PART 7: OPTIMAL CONTRIBUTION ANALYSIS")
println("="^70)

# Simulate candidate bulls with EBVs
n_candidates = 100
Random.seed!(42)
candidate_ebv = randn(n_candidates) .* σ_H .+ 100.0  # Merit values

# Simulate relationship matrix (simplified)
A = Matrix{Float64}(I(n_candidates))
for i in 1:n_candidates
    for j in (i+1):n_candidates
        # Random relationships
        rel = 0.05 * rand()
        A[i, j] = rel
        A[j, i] = rel
    end
end

# Optimal contributions
max_dF = 0.005
n_matings = 5000

result = optimal_contribution(candidate_ebv, A, max_dF, n_matings)

println("\nOptimal Contribution Selection:")
println("-"^50)
@printf("  Maximum ΔF constraint: %.4f\n", max_dF)
@printf("  Total matings: %d\n", n_matings)
@printf("\nResults:\n")
@printf("  Expected Merit: %.2f\n", result.expected_merit)
@printf("  Expected ΔF: %.4f\n", result.expected_ΔF)

# Top contributors
sorted_idx = sortperm(result.contributions, rev=true)
println("\nTop 10 Bull Contributions:")
@printf("  %5s  %10s  %10s  %8s\n", "Bull", "EBV", "Contrib.", "Matings")
println("  " * "-"^40)
for i in 1:10
    idx = sorted_idx[i]
    @printf("  %5d  %10.2f  %10.4f  %8d\n",
            idx, candidate_ebv[idx], result.contributions[idx], result.n_matings[idx])
end

# =============================================================================
# SUMMARY
# =============================================================================

println("\n" * "="^70)
println("BREEDING PROGRAM SUMMARY")
println("="^70)

println("""
Program Performance Metrics:
---------------------------
• Selection Index Accuracy: $(round(index_ss.accuracy, digits=3))
• Annual Genetic Gain: \$$(round(gene_flow.annual_gain, digits=2)) per cow
• 20-Year NPV: \$$(round(npv/1e6, digits=2)) million
• Return on Investment: $(round(roi, digits=1))%
• Effective Population Size: $(round(Ne_basic, digits=0))
• Inbreeding Rate: $(round(100*actual_dF, digits=2))% per generation

Recommendations:
---------------
1. Focus genomic testing resources on dam of sires pathway (DS)
2. Maintain minimum 50 active AI bulls for genetic diversity
3. Implement optimal contribution selection to maximize gain
   while managing inbreeding
4. Review economic weights annually based on market conditions
5. Monitor genetic correlations for signs of deterioration
""")
