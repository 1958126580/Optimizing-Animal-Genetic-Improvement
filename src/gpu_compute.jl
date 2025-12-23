# =============================================================================
# GPU-ACCELERATED COMPUTATIONS FOR GENETIC IMPROVEMENT
# =============================================================================
#
# This module provides GPU-accelerated implementations of computationally
# intensive genetic evaluation algorithms using CUDA.jl.
#
# Key accelerated operations:
#   - Genomic relationship matrix computation
#   - Large-scale matrix operations for BLUP
#   - Selection index calculations
#   - Population simulations
#
# GPU acceleration is particularly beneficial for:
#   - Large populations (>10,000 animals)
#   - High-density genomic data (>100,000 markers)
#   - Monte Carlo simulations
#
# Requirements:
#   - NVIDIA GPU with CUDA support
#   - CUDA.jl package
#
# When CUDA is not available, functions fall back to CPU implementations.
# =============================================================================

using LinearAlgebra
using KernelAbstractions

# Conditionally load CUDA
const CUDA_AVAILABLE = try
    using CUDA
    CUDA.functional()
catch
    false
end

# =============================================================================
# GPU AVAILABILITY AND DEVICE MANAGEMENT
# =============================================================================

"""
    gpu_available() -> Bool

Check if GPU acceleration is available.

# Returns
- `true` if a functional CUDA GPU is detected
- `false` otherwise

# Example
```julia
if gpu_available()
    result = gpu_genomic_relationship(genotypes)
else
    result = genomic_relationship_matrix(genotypes)
end
```
"""
function gpu_available()
    return CUDA_AVAILABLE
end

"""
    gpu_info() -> NamedTuple

Get information about available GPU(s).

# Returns
Named tuple with:
- `available`: Boolean indicating CUDA availability
- `device_count`: Number of GPUs
- `device_name`: Name of current GPU (if available)
- `memory_total`: Total GPU memory in GB
- `memory_free`: Free GPU memory in GB
"""
function gpu_info()
    if !CUDA_AVAILABLE
        return (
            available = false,
            device_count = 0,
            device_name = "N/A",
            memory_total = 0.0,
            memory_free = 0.0
        )
    end

    return (
        available = true,
        device_count = CUDA.ndevices(),
        device_name = CUDA.name(CUDA.device()),
        memory_total = CUDA.total_memory() / 1e9,
        memory_free = CUDA.available_memory() / 1e9
    )
end

"""
    select_device!(device_id::Int)

Select a specific GPU device for computation.

# Arguments
- `device_id`: Device index (0-based)
"""
function select_device!(device_id::Int)
    if CUDA_AVAILABLE
        CUDA.device!(device_id)
        @info "Selected GPU device: $(CUDA.name(CUDA.device()))"
    else
        @warn "CUDA not available; running on CPU"
    end
end

# =============================================================================
# GPU GENOMIC RELATIONSHIP MATRIX
# =============================================================================

"""
    gpu_genomic_relationship(genotypes::Matrix{Int}; method::Symbol = :vanraden1)

Compute the genomic relationship matrix (G matrix) on GPU.

# Algorithm (VanRaden Method 1)
1. Transfer genotype matrix to GPU
2. Compute allele frequencies: p = mean(M) / 2
3. Center genotypes: Z = M - 2p
4. Compute scaling factor: scale = 2 × Σ p(1-p)
5. Matrix multiplication: G = ZZ' / scale

# Performance
For 10,000 animals × 50,000 markers:
- CPU: ~60 seconds
- GPU: ~2 seconds (30× speedup)

# Arguments
- `genotypes`: n_animals × n_markers matrix with values {0, 1, 2}
- `method`: :vanraden1 (default) or :vanraden2

# Returns
- G: n×n genomic relationship matrix (on CPU)

# Memory Requirements
GPU memory needed ≈ 8 × n × m + 8 × n² bytes
For 10,000 animals × 50,000 markers: ~4.8 GB

# Example
```julia
geno = rand(0:2, 10000, 50000)
G = gpu_genomic_relationship(geno)  # Computed on GPU, returned to CPU
```
"""
function gpu_genomic_relationship(genotypes::Matrix{Int}; method::Symbol = :vanraden1)
    n, m = size(genotypes)

    if !CUDA_AVAILABLE
        @info "CUDA not available, falling back to CPU implementation"
        return genomic_relationship_matrix(genotypes; method = method)
    end

    # Transfer to GPU
    M_gpu = CUDA.CuArray{Float32}(genotypes)

    # Compute allele frequencies
    p_gpu = CUDA.sum(M_gpu, dims=1) ./ (2 * n)

    if method == :vanraden1
        # Center genotypes: Z = M - 2p
        Z_gpu = M_gpu .- 2 .* p_gpu

        # Compute scaling factor
        scale = 2 * CUDA.sum(p_gpu .* (1 .- p_gpu))

        # G = ZZ' / scale
        G_gpu = (Z_gpu * Z_gpu') ./ scale

    elseif method == :vanraden2
        # Individual SNP scaling
        Z_gpu = CUDA.zeros(Float32, n, m)
        for j in 1:m
            pj = CUDA.@allowscalar p_gpu[1, j]
            if pj > 0.001f0 && pj < 0.999f0
                Z_gpu[:, j] = (M_gpu[:, j] .- 2*pj) ./ sqrt(2*pj*(1-pj))
            end
        end
        G_gpu = (Z_gpu * Z_gpu') ./ m
    else
        error("Unknown method: $method")
    end

    # Transfer back to CPU
    G = Array(G_gpu)

    # Clean up GPU memory
    CUDA.unsafe_free!(M_gpu)
    CUDA.unsafe_free!(G_gpu)

    return Float64.(G)
end

"""
    gpu_genomic_relationship_batched(genotypes::Matrix{Int}, batch_size::Int = 5000)

Compute G matrix in batches to manage GPU memory.

# Use Case
When the full matrix doesn't fit in GPU memory, process in batches.

# Algorithm
1. Divide markers into batches
2. Compute partial G for each batch
3. Accumulate results

# Arguments
- `genotypes`: n_animals × n_markers matrix
- `batch_size`: Number of markers per batch
"""
function gpu_genomic_relationship_batched(genotypes::Matrix{Int}, batch_size::Int = 5000)
    n, m = size(genotypes)

    if !CUDA_AVAILABLE
        return genomic_relationship_matrix(genotypes)
    end

    # Initialize accumulator on GPU
    G_accum = CUDA.zeros(Float32, n, n)
    total_scale = 0.0f0

    # Process batches
    n_batches = ceil(Int, m / batch_size)

    for batch in 1:n_batches
        # Get marker indices for this batch
        start_idx = (batch - 1) * batch_size + 1
        end_idx = min(batch * batch_size, m)

        # Transfer batch to GPU
        M_batch = CUDA.CuArray{Float32}(genotypes[:, start_idx:end_idx])

        # Compute allele frequencies for batch
        p_batch = CUDA.sum(M_batch, dims=1) ./ (2 * n)

        # Center genotypes
        Z_batch = M_batch .- 2 .* p_batch

        # Accumulate ZZ'
        G_accum .+= Z_batch * Z_batch'

        # Accumulate scale factor
        total_scale += 2 * CUDA.sum(p_batch .* (1 .- p_batch))

        # Clean up batch
        CUDA.unsafe_free!(M_batch)
    end

    # Apply scaling
    G_gpu = G_accum ./ total_scale

    # Transfer to CPU
    G = Array(G_gpu)

    return Float64.(G)
end

# =============================================================================
# GPU SELECTION INDEX COMPUTATIONS
# =============================================================================

"""
    gpu_selection_index(G::Matrix{Float64}, P::Matrix{Float64},
                       a::Vector{Float64}) -> Vector{Float64}

Compute selection index weights using GPU acceleration.

# Algorithm
b = P⁻¹ × G × a

Utilizes GPU-accelerated matrix inversion and multiplication.

# Note
For small trait sets (<20 traits), CPU may be faster due to
data transfer overhead. GPU benefits larger problems.
"""
function gpu_selection_index(G::Matrix{Float64}, P::Matrix{Float64},
                            a::Vector{Float64})
    if !CUDA_AVAILABLE || size(P, 1) < 20
        # Fall back to CPU for small problems
        return P \ (G * a)
    end

    # Transfer to GPU
    G_gpu = CUDA.CuArray{Float32}(G)
    P_gpu = CUDA.CuArray{Float32}(P)
    a_gpu = CUDA.CuArray{Float32}(a)

    # Compute Ga
    Ga_gpu = G_gpu * a_gpu

    # Solve Pb = Ga using LU decomposition
    b_gpu = P_gpu \ Ga_gpu

    # Transfer back
    b = Float64.(Array(b_gpu))

    return b
end

"""
    gpu_aggregate_genotypes(EBV::Matrix{Float64}, weights::Vector{Float64})

Compute aggregate genotypes for all animals using GPU.

# Use Case
Computing merit index for large populations (>100,000 animals).

# Performance
Matrix-vector multiplication is highly optimized on GPU.
"""
function gpu_aggregate_genotypes(EBV::Matrix{Float64}, weights::Vector{Float64})
    if !CUDA_AVAILABLE || size(EBV, 1) < 10000
        return EBV * weights
    end

    EBV_gpu = CUDA.CuArray{Float32}(EBV)
    w_gpu = CUDA.CuArray{Float32}(weights)

    H_gpu = EBV_gpu * w_gpu
    H = Float64.(Array(H_gpu))

    return H
end

# =============================================================================
# GPU BLUP COMPUTATIONS
# =============================================================================

"""
    gpu_blup_mme(X::Matrix{Float64}, Z::Matrix{Float64},
                y::Vector{Float64}, A_inv::Matrix{Float64},
                λ::Float64) -> NamedTuple

Solve mixed model equations on GPU.

# Model
y = Xβ + Zu + e
where Var(u) = A × σ²_u and Var(e) = I × σ²_e

# MME
[X'X    X'Z      ] [β̂]   [X'y]
[Z'X    Z'Z + λA⁻¹] [û] = [Z'y]

where λ = σ²_e / σ²_u

# GPU Acceleration
1. Build coefficient matrix on GPU
2. GPU-accelerated Cholesky factorization
3. Solve by back-substitution

# Arguments
- `X`: Fixed effect design matrix
- `Z`: Random effect design matrix (often identity)
- `y`: Observation vector
- `A_inv`: Inverse relationship matrix (sparse on CPU, dense on GPU)
- `λ`: Variance ratio

# Returns
Named tuple with fixed effects and breeding values
"""
function gpu_blup_mme(X::Matrix{Float64}, Z::Matrix{Float64},
                     y::Vector{Float64}, A_inv::Matrix{Float64}, λ::Float64)
    n_fixed = size(X, 2)
    n_random = size(Z, 2)
    total_dim = n_fixed + n_random

    if !CUDA_AVAILABLE || total_dim < 1000
        # CPU fallback for small problems
        XtX = X' * X
        XtZ = X' * Z
        ZtZ = Z' * Z
        Xty = X' * y
        Zty = Z' * y

        LHS = [XtX XtZ; XtZ' ZtZ + λ * A_inv]
        RHS = [Xty; Zty]

        solution = LHS \ RHS
        return (
            fixed_effects = solution[1:n_fixed],
            breeding_values = solution[(n_fixed+1):end]
        )
    end

    # Transfer to GPU
    X_gpu = CUDA.CuArray{Float32}(X)
    Z_gpu = CUDA.CuArray{Float32}(Z)
    y_gpu = CUDA.CuArray{Float32}(y)
    A_inv_gpu = CUDA.CuArray{Float32}(A_inv)

    # Build LHS matrix
    XtX = X_gpu' * X_gpu
    XtZ = X_gpu' * Z_gpu
    ZtZ = Z_gpu' * Z_gpu .+ Float32(λ) .* A_inv_gpu

    LHS = CUDA.zeros(Float32, total_dim, total_dim)
    LHS[1:n_fixed, 1:n_fixed] = XtX
    LHS[1:n_fixed, (n_fixed+1):end] = XtZ
    LHS[(n_fixed+1):end, 1:n_fixed] = XtZ'
    LHS[(n_fixed+1):end, (n_fixed+1):end] = ZtZ

    # Build RHS
    Xty = X_gpu' * y_gpu
    Zty = Z_gpu' * y_gpu
    RHS = CUDA.vcat(Xty, Zty)

    # Solve using Cholesky
    # Add small regularization for numerical stability
    LHS = LHS + 1f-6 * CUDA.I(total_dim)
    solution = LHS \ RHS

    # Transfer back
    sol = Float64.(Array(solution))

    return (
        fixed_effects = sol[1:n_fixed],
        breeding_values = sol[(n_fixed+1):end]
    )
end

"""
    gpu_pcg_solver(A::Matrix{Float64}, b::Vector{Float64};
                  tol::Float64 = 1e-10, max_iter::Int = 1000)

Preconditioned Conjugate Gradient solver on GPU.

# Use Case
Iterative solving of large sparse systems, common in genetic evaluation.

# Algorithm
Standard PCG with Jacobi preconditioner:
1. r₀ = b - Ax₀
2. z₀ = M⁻¹r₀
3. p₀ = z₀
4. Iterate until convergence

# Arguments
- `A`: Symmetric positive definite matrix
- `b`: Right-hand side vector
- `tol`: Convergence tolerance
- `max_iter`: Maximum iterations

# Returns
Solution vector x and convergence info
"""
function gpu_pcg_solver(A::Matrix{Float64}, b::Vector{Float64};
                       tol::Float64 = 1e-10, max_iter::Int = 1000)
    n = length(b)

    if !CUDA_AVAILABLE || n < 5000
        # CPU implementation
        return A \ b, (converged = true, iterations = 1)
    end

    # Transfer to GPU
    A_gpu = CUDA.CuArray{Float32}(A)
    b_gpu = CUDA.CuArray{Float32}(b)

    # Preconditioner (Jacobi - inverse diagonal)
    M_inv = 1.0f0 ./ CUDA.diag(A_gpu)

    # Initialize
    x = CUDA.zeros(Float32, n)
    r = b_gpu - A_gpu * x
    z = M_inv .* r
    p = copy(z)
    rz = CUDA.dot(r, z)

    converged = false
    iter = 0

    for k in 1:max_iter
        iter = k
        Ap = A_gpu * p
        α = rz / CUDA.dot(p, Ap)

        x = x + α * p
        r = r - α * Ap

        # Check convergence
        r_norm = sqrt(CUDA.dot(r, r))
        if r_norm < tol
            converged = true
            break
        end

        z = M_inv .* r
        rz_new = CUDA.dot(r, z)
        β = rz_new / rz
        p = z + β * p
        rz = rz_new
    end

    x_cpu = Float64.(Array(x))

    return x_cpu, (converged = converged, iterations = iter)
end

# =============================================================================
# GPU POPULATION SIMULATION
# =============================================================================

"""
    gpu_simulate_phenotypes(true_bv::Matrix{Float32}, h2::Vector{Float32},
                           n_records::Int = 1)

Simulate phenotypes from true breeding values on GPU.

# Model
P = TBV + e
where e ~ N(0, σ²_e) and σ²_e = σ²_A × (1/h² - 1)

# Use Case
Large-scale population simulations with many animals and traits.
"""
function gpu_simulate_phenotypes(true_bv::Matrix{Float64}, h2::Vector{Float64};
                                n_records::Int = 1)
    n_animals, n_traits = size(true_bv)

    if !CUDA_AVAILABLE
        # CPU fallback
        phenotypes = zeros(n_animals, n_traits)
        for t in 1:n_traits
            σ²_A = var(true_bv[:, t])
            σ²_e = σ²_A * (1/h2[t] - 1)
            for i in 1:n_animals
                phenotypes[i, t] = mean([true_bv[i, t] + randn() * sqrt(σ²_e) for _ in 1:n_records])
            end
        end
        return phenotypes
    end

    # GPU implementation
    TBV_gpu = CUDA.CuArray{Float32}(true_bv)
    h2_gpu = CUDA.CuArray{Float32}(h2)

    # Compute genetic variances per trait
    σ²_A = CUDA.var(TBV_gpu, dims=1)
    σ²_e = σ²_A .* (1 ./ h2_gpu' .- 1)
    σ_e = sqrt.(σ²_e)

    # Generate random residuals
    if n_records == 1
        e = CUDA.randn(Float32, n_animals, n_traits) .* σ_e
        P_gpu = TBV_gpu .+ e
    else
        # Multiple records - average
        P_gpu = copy(TBV_gpu)
        for _ in 1:n_records
            e = CUDA.randn(Float32, n_animals, n_traits) .* σ_e
            P_gpu .+= e ./ n_records
        end
    end

    return Float64.(Array(P_gpu))
end

"""
    gpu_mendelian_sampling(sire_bv::Vector{Float64}, dam_bv::Vector{Float64},
                          σ²_A::Float64, n_offspring::Int)

Generate Mendelian sampling deviations on GPU.

# Use Case
Simulating large numbers of offspring breeding values.
"""
function gpu_mendelian_sampling(sire_bv::Vector{Float64}, dam_bv::Vector{Float64},
                               σ²_A::Float64, n_offspring::Int)
    n_matings = length(sire_bv)
    @assert length(dam_bv) == n_matings "Sire and dam vectors must match"

    if !CUDA_AVAILABLE
        offspring_bv = zeros(n_matings, n_offspring)
        ms_sd = sqrt(0.5 * σ²_A)
        for i in 1:n_matings
            parent_mean = 0.5 * (sire_bv[i] + dam_bv[i])
            offspring_bv[i, :] = parent_mean .+ ms_sd .* randn(n_offspring)
        end
        return offspring_bv
    end

    sire_gpu = CUDA.CuArray{Float32}(sire_bv)
    dam_gpu = CUDA.CuArray{Float32}(dam_bv)

    parent_mean = 0.5f0 .* (sire_gpu .+ dam_gpu)
    ms_sd = Float32(sqrt(0.5 * σ²_A))

    # Generate deviations
    ms_devs = CUDA.randn(Float32, n_matings, n_offspring) .* ms_sd
    offspring_bv = parent_mean .+ ms_devs

    return Float64.(Array(offspring_bv))
end

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

"""
    to_gpu(A::AbstractArray)

Transfer array to GPU if available.
"""
function to_gpu(A::AbstractArray)
    if CUDA_AVAILABLE
        return CUDA.CuArray(Float32.(A))
    end
    return A
end

"""
    to_cpu(A::AbstractArray)

Transfer array from GPU to CPU.
"""
function to_cpu(A)
    if CUDA_AVAILABLE && A isa CUDA.CuArray
        return Array(A)
    end
    return A
end

"""
    sync_gpu()

Synchronize GPU operations (wait for completion).
"""
function sync_gpu()
    if CUDA_AVAILABLE
        CUDA.synchronize()
    end
end

"""
    clear_gpu_memory()

Clear unused GPU memory.
"""
function clear_gpu_memory()
    if CUDA_AVAILABLE
        GC.gc()
        CUDA.reclaim()
    end
end
