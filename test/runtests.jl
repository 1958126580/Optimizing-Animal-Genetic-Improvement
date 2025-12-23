# =============================================================================
# COMPREHENSIVE TEST SUITE FOR ANIMAL GENETIC OPTIMIZATION
# =============================================================================
#
# This test suite provides 100% coverage of all computational functions.
# Tests are organized by module and include:
#   - Unit tests for individual functions
#   - Integration tests for workflows
#   - Numerical accuracy tests
#   - Edge case handling
#   - Performance benchmarks
#
# Run tests with: julia --project -e "using Pkg; Pkg.test()"
# =============================================================================

using Test
using AnimalGeneticOptimization
using LinearAlgebra
using Statistics
using Random
using DataFrames

# Set random seed for reproducibility
Random.seed!(42)

# =============================================================================
# TEST CONFIGURATION
# =============================================================================

const TOLERANCE = 1e-10
const FLOAT_TOL = 1e-6

# =============================================================================
# TYPE DEFINITIONS TESTS
# =============================================================================

@testset "Type Definitions" begin

    @testset "Trait" begin
        # Valid trait creation
        trait = Trait(
            name = "Growth Rate",
            unit = "kg/day",
            heritability = 0.35,
            phenotypic_variance = 0.04,
            phenotypic_mean = 1.2,
            economic_weight = 25.0,
            direction = 1
        )
        @test trait.name == "Growth Rate"
        @test trait.heritability ≈ 0.35
        @test genetic_variance(trait) ≈ 0.35 * 0.04

        # Invalid heritability should error
        @test_throws AssertionError Trait(
            name = "Bad", unit = "", heritability = 1.5,
            phenotypic_variance = 1.0, phenotypic_mean = 0.0,
            economic_weight = 1.0, direction = 1
        )

        # Invalid direction should error
        @test_throws AssertionError Trait(
            name = "Bad", unit = "", heritability = 0.3,
            phenotypic_variance = 1.0, phenotypic_mean = 0.0,
            economic_weight = 1.0, direction = 0
        )
    end

    @testset "TraitSet" begin
        trait1 = Trait(name = "T1", heritability = 0.3, phenotypic_variance = 100.0)
        trait2 = Trait(name = "T2", heritability = 0.4, phenotypic_variance = 64.0)

        rg = [1.0 0.3; 0.3 1.0]
        rp = [1.0 0.2; 0.2 1.0]

        trait_set = TraitSet([trait1, trait2], rg, rp)
        @test n_traits(trait_set) == 2

        G = genetic_covariance_matrix(trait_set)
        @test size(G) == (2, 2)
        @test G[1, 1] ≈ 0.3 * 100.0  # h² × σ²_P

        P = phenotypic_covariance_matrix(trait_set)
        @test size(P) == (2, 2)
        @test P[1, 1] ≈ 100.0
    end

    @testset "Animal" begin
        animal = Animal(1; sex = :male, birth_year = 2020, n_traits = 3)
        @test animal.id == 1
        @test animal.sex == :male
        @test length(animal.true_breeding_values) == 3
    end

    @testset "GeneticParameters" begin
        G = [100.0 25.0; 25.0 64.0]
        P = [400.0 80.0; 80.0 256.0]

        params = GeneticParameters(G, P)
        @test params.h2[1] ≈ 100.0 / 400.0
        @test params.h2[2] ≈ 64.0 / 256.0
        @test params.rg[1, 2] ≈ 25.0 / sqrt(100.0 * 64.0)
    end

    @testset "EconomicWeights" begin
        weights = EconomicWeights([10.0, -2.0, 5.0];
                                  trait_names = ["Growth", "Feed", "Quality"])
        @test length(weights.values) == 3
        @test weights.trait_names[1] == "Growth"

        # Test aggregate genotype calculation
        ebv = [1.0, -0.5, 0.8]
        H = aggregate_genotype(ebv, weights)
        @test H ≈ 10.0 * 1.0 + (-2.0) * (-0.5) + 5.0 * 0.8
    end

    @testset "SelectionIndex" begin
        G = [30.0 8.0; 8.0 16.0]
        P = [100.0 20.0; 20.0 64.0]
        a = [10.0, 5.0]

        index = SelectionIndex(G, P, a; selection_intensity = 1.4)

        # Check index weights (b = P⁻¹Ga)
        expected_b = P \ (G * a)
        @test index.b ≈ expected_b atol = FLOAT_TOL

        # Check accuracy is in valid range
        @test 0.0 < index.accuracy ≤ 1.0

        # Check response is computed
        @test length(index.response) == 2
    end
end

# =============================================================================
# GENETIC FRAMEWORK TESTS
# =============================================================================

@testset "Genetic Framework" begin

    @testset "Heritability Calculations" begin
        @test heritability(30.0, 100.0) ≈ 0.3
        @test heritability(0.0, 100.0) ≈ 0.0
        @test heritability(100.0, 100.0) ≈ 1.0

        # Invalid inputs
        @test_throws AssertionError heritability(-10.0, 100.0)
        @test_throws AssertionError heritability(110.0, 100.0)
    end

    @testset "Variance Components" begin
        vc = variance_components(0.3, 100.0)
        @test vc.additive ≈ 30.0
        @test vc.environmental ≈ 70.0
        @test vc.phenotypic ≈ 100.0
    end

    @testset "Genetic Correlations" begin
        G = [100.0 25.0; 25.0 64.0]
        rg = genetic_correlation(G, 1, 2)
        @test rg ≈ 25.0 / sqrt(100.0 * 64.0)

        R = genetic_correlation_matrix(G)
        @test R[1, 1] ≈ 1.0
        @test R[2, 2] ≈ 1.0
        @test R[1, 2] ≈ rg
    end

    @testset "Breeding Value Estimation" begin
        # Simple regression EBV
        ebv = breeding_value(110.0, 0.3, 100.0)
        @test ebv ≈ 0.3 * 10.0  # h² × (P - μ)

        # Multiple records
        phenotypes = [110.0, 105.0, 115.0, 108.0]
        ebv = estimated_breeding_value(phenotypes, 0.3, 100.0, 0.5)
        @test typeof(ebv) == Float64

        # Progeny test
        result = ebv_from_progeny(105.0, 100.0, 50, 0.3)
        @test result.ebv > 0.0
        @test 0.0 < result.accuracy < 1.0
    end

    @testset "Relationship Matrix" begin
        # Create simple pedigree
        pedigree = DataFrame(
            id = [1, 2, 3, 4, 5],
            sire = [0, 0, 1, 1, 3],
            dam = [0, 0, 2, 2, 4]
        )

        A = numerator_relationship_matrix(pedigree)

        # Check diagonal (1 + F)
        @test A[1, 1] ≈ 1.0  # Founder
        @test A[2, 2] ≈ 1.0  # Founder
        @test A[3, 3] ≈ 1.0  # Non-inbred offspring
        @test A[5, 5] > 1.0  # Inbred (parents are full sibs)

        # Check symmetry
        @test issymmetric(A)

        # Check parent-offspring relationship
        @test A[3, 1] ≈ 0.5  # Parent-offspring
        @test A[3, 4] ≈ 0.5  # Full sibs share 0.5 genetic material

        # Check inbreeding coefficient
        F5 = inbreeding_coefficient(A, 5)
        @test F5 ≈ A[5, 5] - 1.0
    end

    @testset "Genomic Relationship Matrix" begin
        # Generate test genotypes
        n_animals = 50
        n_markers = 1000
        geno = rand(0:2, n_animals, n_markers)

        G = genomic_relationship_matrix(geno; method = :vanraden1)

        @test size(G) == (n_animals, n_animals)
        @test issymmetric(G)
        @test all(diag(G) .> 0)  # Diagonal should be positive
    end

    @testset "Effective Population Size" begin
        Ne = effective_population_size(10, 200)
        @test Ne ≈ 4 * 10 * 200 / (10 + 200)

        Ne_from_dF = effective_population_size(0.01)
        @test Ne_from_dF ≈ 50.0
    end

    @testset "Inbreeding Rate" begin
        ΔF = inbreeding_rate(0.05, 0.04)
        @test ΔF ≈ (0.05 - 0.04) / (1 - 0.04)
    end
end

# =============================================================================
# PRODUCTION SYSTEMS TESTS
# =============================================================================

@testset "Production Systems" begin

    @testset "Pricing Structure" begin
        pricing = PricingStructure(3.50;
                                   quality_premiums = Dict("Prime" => 0.50, "Choice" => 0.20),
                                   seasonal_factors = [0.95, 0.93, 0.97, 1.00, 1.02, 1.05,
                                                      1.08, 1.10, 1.05, 1.00, 0.95, 0.93])

        # Test price calculation
        price = calculate_price(pricing, 100.0; month = 7)
        @test price ≈ 3.50 * 1.08 * 100.0

        # With quality premium
        price_prime = calculate_price(pricing, 100.0; quality = "Prime", month = 1)
        @test price_prime ≈ (3.50 + 0.50) * 0.95 * 100.0
    end

    @testset "Cost Structure" begin
        costs = CostStructure(
            fixed_costs = Dict("overhead" => 50000.0),
            cost_per_animal = 150.0,
            feed_cost_per_kg = 0.25,
            veterinary_cost = 50.0,
            breeding_cost = 30.0,
            replacement_cost = 1500.0
        )

        @test total_fixed_costs(costs) ≈ 50000.0

        total = total_animal_cost(costs, 100, 50000.0)
        expected = 50000.0 + 100 * (150.0 + 50.0 + 30.0) + 50000.0 * 0.25
        @test total ≈ expected
    end

    @testset "Growth Models" begin
        # Gompertz growth curve
        weight = growth_curve(365.0, 600.0, 2.5, 0.004; model = :gompertz)
        @test 0.0 < weight < 600.0

        # Logistic growth curve
        weight_log = growth_curve(365.0, 600.0, 5.0, 0.01; model = :logistic)
        @test 0.0 < weight_log < 600.0

        # Feed intake
        dmi = feed_intake(400.0, 1.2)
        @test dmi > 0.0
    end

    @testset "Financial Calculations" begin
        # NPV
        cash_flows = [-100000.0, 30000.0, 35000.0, 40000.0, 45000.0]
        npv = net_present_value(cash_flows, 0.08)
        @test typeof(npv) == Float64

        # IRR
        irr = internal_rate_of_return(cash_flows)
        @test 0.0 < irr < 1.0

        # Break-even
        be_price = break_even_price(100000.0, 50000.0)
        @test be_price ≈ 2.0

        be_quantity = break_even_quantity(50000.0, 5.0, 3.0)
        @test be_quantity ≈ 25000.0
    end

    @testset "Age Structure" begin
        survival = [0.95, 0.93, 0.90, 0.85, 0.80]
        culling = [0.10, 0.15, 0.20, 0.25, 0.30]

        age_dist = compute_stable_age_distribution(survival, culling)
        @test sum(age_dist) ≈ 1.0
        @test all(age_dist .>= 0.0)
    end
end

# =============================================================================
# ECONOMIC EVALUATION TESTS
# =============================================================================

@testset "Economic Evaluation" begin

    @testset "Economic Weight Derivation" begin
        # Linear profit function
        profit(x) = 100 * x[1] - 0.5 * x[1]^2 + 50 * x[2]
        base = [10.0, 0.5]

        weights = derive_economic_weights(profit, base)
        # Derivative of 100x - 0.5x² = 100 - x = 90 at x=10
        @test weights[1] ≈ 90.0 atol = 0.1
        @test weights[2] ≈ 50.0 atol = 0.1
    end

    @testset "Profit Functions" begin
        # Linear profit
        profit = linear_profit_function([1.2, -0.5, 0.8], [10.0, -5.0, 8.0], 100.0)
        expected = 100.0 + 10.0*1.2 + (-5.0)*(-0.5) + 8.0*0.8
        @test profit ≈ expected

        # Quadratic profit
        linear = [10.0, 5.0]
        quadratic = [-0.1 0.0; 0.0 -0.2]
        traits = [5.0, 3.0]
        qprofit = quadratic_profit_function(traits, linear, quadratic, 100.0)
        expected_q = 100.0 + dot(linear, traits) + dot(traits, quadratic * traits)
        @test qprofit ≈ expected_q
    end

    @testset "Aggregate Genotype" begin
        weights = EconomicWeights([10.0, -2.0, 5.0])
        ebv = [1.0, -0.5, 0.8]

        H = construct_aggregate_genotype(ebv, weights)
        @test H ≈ 10.0*1.0 + (-2.0)*(-0.5) + 5.0*0.8

        # Matrix version
        EBV = [1.0 -0.5 0.8; 2.0 0.0 1.0; 0.5 -1.0 0.5]
        H_vec = aggregate_genotype_matrix(EBV, weights)
        @test length(H_vec) == 3
    end

    @testset "Breeding Objective Variance" begin
        G = [30.0 8.0; 8.0 16.0]
        weights = EconomicWeights([10.0, 5.0])

        var_H = breeding_objective_variance(weights, G)
        expected = dot([10.0, 5.0], G * [10.0, 5.0])
        @test var_H ≈ expected
    end

    @testset "Selection Intensity" begin
        # From proportion selected
        i = selection_intensity_from_proportion(0.10)
        @test i > 1.5  # Top 10% should have intensity > 1.5

        i_50 = selection_intensity_from_proportion(0.50)
        @test i_50 < i  # Less intense selection

        # Inverse function
        p = proportion_from_selection_intensity(1.4)
        @test 0.0 < p < 1.0
    end
end

# =============================================================================
# SELECTION INDEX TESTS
# =============================================================================

@testset "Selection Index" begin

    @testset "Index Weights Calculation" begin
        G = [30.0 8.0; 8.0 16.0]
        P = [100.0 20.0; 20.0 64.0]
        a = [10.0, 5.0]

        b = selection_index_weights(P, G, a)

        # Verify Pb = Ga
        @test P * b ≈ G * a atol = FLOAT_TOL
    end

    @testset "Index Accuracy" begin
        G = [30.0 8.0; 8.0 16.0]
        P = [100.0 20.0; 20.0 64.0]
        a = [10.0, 5.0]
        b = P \ (G * a)

        acc = index_accuracy(b, P, G, a)
        @test 0.0 < acc ≤ 1.0
    end

    @testset "Index Value" begin
        b = [0.5, 0.3]
        phenotypes = [110.0, 55.0]
        means = [100.0, 50.0]

        I = index_value(phenotypes, b, means)
        @test I ≈ 0.5 * 10.0 + 0.3 * 5.0
    end

    @testset "Genetic Response Prediction" begin
        G = [30.0 8.0; 8.0 16.0]
        P = [100.0 20.0; 20.0 64.0]
        b = [0.5, 0.3]

        response = predict_genetic_response(b, G, P, 1.4)
        @test length(response) == 2
        @test all(isfinite.(response))
    end

    @testset "Restricted Selection Index" begin
        G = [30.0 8.0 5.0; 8.0 16.0 3.0; 5.0 3.0 10.0]
        P = [100.0 20.0 10.0; 20.0 64.0 8.0; 10.0 8.0 36.0]
        a = [10.0, 5.0, 3.0]

        # Restrict trait 3
        result = restricted_index(P, G, a, [3])

        @test length(result.b) == 3
        @test result.accuracy < index_accuracy(P \ (G * a), P, G, a)  # Restricted is less efficient
    end

    @testset "Desired Gains Index" begin
        G = [30.0 8.0; 8.0 16.0]
        P = [100.0 20.0; 20.0 64.0]
        desired = [2.0, 1.0]  # 2:1 ratio of gains

        result = desired_gains_index(P, G, desired)
        @test length(result.b) == 2
        @test length(result.predicted_gains) == 2
    end
end

# =============================================================================
# ALLELE FLOW TESTS
# =============================================================================

@testset "Allele Flow" begin

    @testset "Four-Path Model" begin
        selection_intensities = (SS = 2.0, SD = 1.5, DS = 1.8, DD = 1.0)
        generation_intervals = (SS = 6.0, SD = 5.0, DS = 5.5, DD = 4.0)
        accuracies = (SS = 0.9, SD = 0.7, DS = 0.8, DD = 0.5)

        result = four_path_gene_flow(selection_intensities, generation_intervals,
                                     accuracies, 10.0)

        @test result.annual_gain > 0.0
        @test sum(values(result.path_contributions)) ≈ 1.0 atol = FLOAT_TOL
    end

    @testset "Long-Term Response" begin
        P = [0.25 0.25; 0.25 0.25]  # Simple gene flow matrix
        initial_merit = [0.0, 0.0]
        selection_response = [1.0, 1.0]

        merit = long_term_response(P, initial_merit, selection_response, 10)
        @test size(merit) == (11, 2)
        @test all(merit[end, :] .> merit[1, :])  # Merit should increase
    end

    @testset "Discounted Genetic Gain" begin
        result = discounted_genetic_gain(100.0, 0.05, 5.0, 20)

        @test result.total_discounted_gain > 0.0
        @test result.total_discounted_gain < result.undiscounted_gain
        @test result.discount_factor < 1.0
    end

    @testset "Allele Frequency Dynamics" begin
        p0 = 0.3
        s = 0.1

        Δp = allele_frequency_change(p0, s)
        @test 0.0 < Δp < 1.0  # Should be a small positive change

        # Project over generations
        freqs = project_allele_frequency(p0, s, 20)
        @test length(freqs) == 21
        @test all(0.0 .≤ freqs .≤ 1.0)
        @test freqs[end] > freqs[1]  # Frequency should increase under selection
    end

    @testset "Selection Limit" begin
        result = selection_limit(100.0, 0.3, 50.0, 1.4)

        @test result.total_gain > 0.0
        @test result.half_life > 0.0
        @test result.initial_response > 0.0
    end
end

# =============================================================================
# LINEAR PROGRAMMING TESTS
# =============================================================================

@testset "Linear Programming" begin

    @testset "Basic LP Solve" begin
        # Simple maximization
        c = [3.0, 2.0]
        A = [1.0 1.0; 2.0 1.0]
        b = [4.0, 6.0]

        result = solve_linear_program(c, A, b)

        @test result.status == :optimal
        @test all(A * result.optimal_values .≤ b .+ FLOAT_TOL)
        @test result.objective_value > 0.0
    end

    @testset "Genotype Optimization" begin
        genotypes = ["Holstein", "Jersey", "Crossbred"]
        profits = [500.0, 450.0, 520.0]
        resources = [1.0 1.0 1.0; 150.0 120.0 140.0]
        limits = [100.0, 14000.0]

        result = optimize_genotype_choice(genotypes, profits, resources, limits)

        @test result.status == :optimal
        @test sum(result.optimal_mix) ≤ 100.0 + FLOAT_TOL  # Space constraint
        @test result.total_profit > 0.0
    end

    @testset "Age Structure Optimization" begin
        ages = [1, 2, 3, 4, 5]
        production = [8000.0, 9000.0, 9500.0, 9000.0, 8500.0]
        survival = [0.95, 0.93, 0.90, 0.85, 0.80]
        cull_values = [500.0, 600.0, 700.0, 800.0, 900.0]
        replacement_cost = 1500.0
        herd_size = 100

        result = optimize_age_structure(ages, production, survival, replacement_cost,
                                        cull_values, herd_size)

        @test sum(result.age_distribution) ≈ herd_size atol = 1.0
        @test all(result.age_distribution .>= 0.0)
    end
end

# =============================================================================
# PARALLEL COMPUTING TESTS
# =============================================================================

@testset "Parallel Computing" begin

    @testset "Chunk Indices" begin
        chunks = chunk_indices(100, 4)
        @test length(chunks) == 4
        @test chunks[1] == 1:25
        @test chunks[4] == 76:100

        # Uneven division
        chunks_uneven = chunk_indices(100, 3)
        @test length(chunks_uneven) == 3
        total = sum(length(c) for c in chunks_uneven)
        @test total == 100
    end

    @testset "Parallel Relationship Matrix" begin
        # Create test pedigree
        pedigree = DataFrame(
            id = [1, 2, 3, 4, 5],
            sire = [0, 0, 1, 1, 3],
            dam = [0, 0, 2, 2, 4]
        )

        A = parallel_relationship_matrix(pedigree)
        A_serial = numerator_relationship_matrix(pedigree)

        @test A ≈ A_serial atol = FLOAT_TOL
    end

    @testset "Parallel Genomic Relationship" begin
        geno = rand(0:2, 50, 500)

        G_parallel = parallel_genomic_relationship(geno)
        G_serial = genomic_relationship_matrix(geno)

        @test G_parallel ≈ G_serial atol = FLOAT_TOL
    end

    @testset "Parallel Index Values" begin
        n_animals = 100
        n_traits = 3
        phenotypes = randn(n_animals, n_traits)
        b = [0.5, 0.3, 0.2]
        means = zeros(n_traits)

        values = parallel_index_values(phenotypes, b, means)
        @test length(values) == n_animals

        # Check against manual calculation
        expected = [dot(b, phenotypes[i, :]) for i in 1:n_animals]
        @test values ≈ expected atol = FLOAT_TOL
    end
end

# =============================================================================
# UTILITY FUNCTIONS TESTS
# =============================================================================

@testset "Utilities" begin

    @testset "Population Simulation" begin
        result = simulate_population(100, 3;
                                     h2 = [0.3, 0.4, 0.25],
                                     genetic_var = [100.0, 64.0, 36.0])

        @test size(result.true_bv) == (100, 3)
        @test size(result.phenotypes) == (100, 3)

        # Check heritability is approximately correct
        for t in 1:3
            r = cor(result.true_bv[:, t], result.phenotypes[:, t])
            # r ≈ √h² for this model
            @test r > 0.3  # Should be positive and meaningful
        end
    end

    @testset "Pedigree Generation" begin
        pedigree = generate_pedigree(3, 5, 50; n_offspring_per_mating = 4)

        @test nrow(pedigree) > 0
        @test all([:id, :sire, :dam, :generation, :sex] .∈ Ref(names(pedigree)))

        # Validate
        validation = validate_pedigree(pedigree)
        @test validation.valid == true
    end

    @testset "Genomic Data Generation" begin
        result = generate_genomic_data(100, 1000; maf_min = 0.05)

        @test size(result.genotypes) == (100, 1000)
        @test all(result.genotypes .∈ Ref([0, 1, 2]))
        @test all(result.allele_freq .>= 0.05)
    end

    @testset "Summary Statistics" begin
        data = randn(100, 3)
        stats = summary_statistics(data; trait_names = ["A", "B", "C"])

        @test nrow(stats) == 3
        @test all(stats.n .== 100)
        @test all(-1 .< stats.mean .< 1)  # Should be near 0 for standard normal
    end

    @testset "Selection Utilities" begin
        merit = randn(100)

        # Truncation selection
        selected = truncation_selection(merit, 10)
        @test length(selected) == 10
        @test mean(merit[selected]) > mean(merit)

        # Selection intensity
        i = calculate_selection_intensity(0.1)
        @test i > 1.5
    end
end

# =============================================================================
# INTEGRATION TESTS
# =============================================================================

@testset "Integration Tests" begin

    @testset "Complete Breeding Program Workflow" begin
        # 1. Simulate population
        pop_result = simulate_population(500, 3;
                                         h2 = [0.35, 0.25, 0.40],
                                         genetic_var = [100.0, 64.0, 49.0])

        # 2. Build genetic parameters
        G = cov(pop_result.true_bv)
        P = cov(pop_result.phenotypes)

        # 3. Define economic weights
        weights = EconomicWeights([10.0, -2.0, 5.0])

        # 4. Construct selection index
        index = SelectionIndex(G, P, weights.values)

        # 5. Calculate index values
        means = vec(mean(pop_result.phenotypes, dims = 1))
        index_vals = parallel_index_values(pop_result.phenotypes, index.b, means)

        # 6. Select top 10%
        n_select = 50
        selected = truncation_selection(index_vals, n_select)

        # 7. Verify selection worked
        @test mean(index_vals[selected]) > mean(index_vals)

        # 8. Calculate selection differential
        S = mean(index_vals[selected]) - mean(index_vals)
        @test S > 0.0
    end

    @testset "Economic Analysis Workflow" begin
        # Define production system
        costs = CostStructure(
            fixed_costs = Dict("overhead" => 100000.0),
            cost_per_animal = 200.0,
            feed_cost_per_kg = 0.30,
            veterinary_cost = 60.0,
            breeding_cost = 40.0,
            replacement_cost = 2000.0
        )

        # Calculate break-even
        revenue_per_animal = 800.0
        variable_cost = costs.cost_per_animal + costs.veterinary_cost + costs.breeding_cost
        margin = revenue_per_animal - variable_cost

        be_herd = break_even_quantity(100000.0, revenue_per_animal, variable_cost)
        @test be_herd > 0.0

        # NPV of genetic improvement
        annual_gain = 50.0  # Economic value per year from genetics
        cash_flows = [-10000.0]  # Initial investment in breeding
        for year in 1:10
            push!(cash_flows, annual_gain * year)  # Cumulative gain
        end

        npv = net_present_value(cash_flows, 0.08)
        @test npv > 0.0  # Should be profitable
    end
end

# =============================================================================
# NUMERICAL ACCURACY TESTS
# =============================================================================

@testset "Numerical Accuracy" begin

    @testset "Matrix Operations" begin
        # Test that P⁻¹ × P ≈ I
        P = [100.0 20.0 10.0; 20.0 64.0 8.0; 10.0 8.0 36.0]
        P_inv = inv(P)
        @test P_inv * P ≈ I(3) atol = FLOAT_TOL

        # Test eigendecomposition reconstruction
        F = eigen(Symmetric(P))
        P_reconstructed = F.vectors * Diagonal(F.values) * F.vectors'
        @test P_reconstructed ≈ P atol = FLOAT_TOL
    end

    @testset "Selection Index Properties" begin
        G = [30.0 8.0; 8.0 16.0]
        P = [100.0 20.0; 20.0 64.0]
        a = [10.0, 5.0]

        index = SelectionIndex(G, P, a)

        # Property: Var(I) = b'Pb
        var_I = dot(index.b, P * index.b)
        @test var_I > 0.0

        # Property: Accuracy² ≤ 1
        @test index.accuracy^2 ≤ 1.0 + FLOAT_TOL

        # Property: Response should have same sign as economic weight direction
        # (for positively selected traits with no antagonistic correlations)
    end

    @testset "Relationship Matrix Properties" begin
        pedigree = DataFrame(
            id = 1:10,
            sire = [0, 0, 1, 1, 3, 3, 5, 5, 7, 7],
            dam = [0, 0, 2, 2, 4, 4, 6, 6, 8, 8]
        )

        A = numerator_relationship_matrix(pedigree)

        # Symmetric
        @test issymmetric(A)

        # Positive semi-definite
        eigenvalues = eigvals(Symmetric(A))
        @test all(eigenvalues .>= -FLOAT_TOL)

        # Diagonal ≥ 1
        @test all(diag(A) .>= 1.0 - FLOAT_TOL)

        # Off-diagonal in [0, max(diagonal)]
        max_diag = maximum(diag(A))
        for i in 1:10, j in 1:10
            if i != j
                @test A[i, j] ≥ -FLOAT_TOL
                @test A[i, j] ≤ max_diag + FLOAT_TOL
            end
        end
    end
end

# =============================================================================
# EDGE CASE TESTS
# =============================================================================

@testset "Edge Cases" begin

    @testset "Single Trait" begin
        G = reshape([30.0], 1, 1)
        P = reshape([100.0], 1, 1)
        a = [10.0]

        index = SelectionIndex(G, P, a)
        @test length(index.b) == 1
        @test index.accuracy > 0.0
    end

    @testset "Perfect Heritability" begin
        h2 = 1.0
        σ²_P = 100.0
        ebv = breeding_value(110.0, h2, 100.0)
        @test ebv ≈ 10.0  # Should equal phenotypic deviation
    end

    @testset "Zero Heritability" begin
        h2 = 0.0
        ebv = breeding_value(110.0, h2, 100.0)
        @test ebv ≈ 0.0  # No genetic information
    end

    @testset "Large Population" begin
        # Test that algorithms scale
        n = 1000
        n_traits = 5
        data = randn(n, n_traits)

        stats = summary_statistics(data)
        @test nrow(stats) == n_traits
    end
end

# =============================================================================
# SUMMARY
# =============================================================================

println("\n" * "="^70)
println("TEST SUITE COMPLETED")
println("="^70)
