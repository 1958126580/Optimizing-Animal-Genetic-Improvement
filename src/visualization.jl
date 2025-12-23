# =============================================================================
# VISUALIZATION FUNCTIONS FOR GENETIC IMPROVEMENT
# =============================================================================
#
# This module provides visualization functions for:
#   - Genetic trends over time
#   - Selection response plots
#   - Relationship matrices
#   - Economic analysis plots
#   - Distribution plots
#
# Uses Plots.jl for flexible backend support (GR, PyPlot, Plotly, etc.)
# =============================================================================

# Note: Plots is loaded conditionally to avoid dependency issues
# Users should load Plots.jl in their scripts for visualization

"""
    plot_genetic_trend(years::Vector{Int}, means::Vector{Float64};
                      title::String = "Genetic Trend",
                      ylabel::String = "Mean EBV",
                      show_regression::Bool = true)

Plot genetic trend over time with optional regression line.

# Arguments
- `years`: Vector of years
- `means`: Mean EBV or genetic merit by year
- `title`: Plot title
- `ylabel`: Y-axis label
- `show_regression`: Whether to show linear trend line

# Returns
- Plot object

# Example
```julia
using Plots
years = 2010:2020
means = cumsum(randn(11) .+ 0.5)
p = plot_genetic_trend(years, means)
savefig(p, "genetic_trend.png")
```
"""
function plot_genetic_trend end  # Defined when Plots is loaded

"""
    plot_selection_response(response::SelectionResponse;
                           traits::Vector{String} = String[])

Plot predicted selection response by trait over generations.

# Arguments
- `response`: SelectionResponse structure
- `traits`: Trait names for legend

# Returns
- Multi-panel plot with cumulative response per trait
"""
function plot_selection_response end

"""
    plot_relationship_heatmap(A::Matrix{Float64};
                             title::String = "Relationship Matrix",
                             animal_ids::Vector{Int} = Int[])

Create a heatmap visualization of relationship matrix.

# Arguments
- `A`: Relationship matrix (pedigree or genomic)
- `title`: Plot title
- `animal_ids`: Optional animal IDs for axis labels

# Returns
- Heatmap plot object
"""
function plot_relationship_heatmap end

"""
    plot_ebv_distribution(ebv::Vector{Float64};
                         title::String = "EBV Distribution",
                         selected::Vector{Int} = Int[])

Plot histogram of EBV distribution with optional highlighting of selected animals.

# Arguments
- `ebv`: Vector of EBV values
- `title`: Plot title
- `selected`: Indices of selected animals to highlight

# Returns
- Histogram plot with optional overlay
"""
function plot_ebv_distribution end

"""
    plot_economic_analysis(years::Vector{Int}, costs::Vector{Float64},
                          returns::Vector{Float64}, genetic_gain::Vector{Float64})

Create multi-panel economic analysis plot.

# Panels
1. Costs vs Returns over time
2. Net profit trajectory
3. Cumulative genetic gain
4. Return on investment

# Arguments
- `years`: Time points
- `costs`: Annual costs
- `returns`: Annual returns
- `genetic_gain`: Annual genetic gain value
"""
function plot_economic_analysis end

"""
    plot_selection_index(index::SelectionIndex; trait_names::Vector{String} = String[])

Visualize selection index weights and predicted responses.

# Panels
1. Bar chart of index weights
2. Bar chart of predicted response per trait
3. Pie chart of variance contributions

# Arguments
- `index`: SelectionIndex structure
- `trait_names`: Names for traits
"""
function plot_selection_index end

"""
    plot_allele_frequency(generations::Vector{Int}, frequencies::Vector{Float64};
                         title::String = "Allele Frequency Over Time")

Plot allele frequency trajectory over generations.

# Arguments
- `generations`: Generation numbers
- `frequencies`: Allele frequencies

# Features
- Shows trajectory with confidence band
- Horizontal lines at p=0 and p=1 (fixation)
"""
function plot_allele_frequency end

"""
    plot_inbreeding_trend(generations::Vector{Int}, F::Vector{Float64};
                         target_rate::Float64 = 0.01)

Plot inbreeding coefficient trend with reference line.

# Arguments
- `generations`: Generation numbers
- `F`: Average inbreeding coefficients
- `target_rate`: Target maximum rate for reference

# Features
- Shows observed trend
- Reference line for sustainable rate
- Warning zone for excessive inbreeding
"""
function plot_inbreeding_trend end

"""
    plot_breeding_objective_breakdown(weights::EconomicWeights,
                                     contributions::NamedTuple)

Create breakdown visualization of breeding objective.

# Visualizations
- Pie chart of trait contributions to variance
- Bar chart comparing direct vs correlated contributions
"""
function plot_breeding_objective_breakdown end

# =============================================================================
# PLOT IMPLEMENTATIONS (when Plots.jl is available)
# =============================================================================

# Check if Plots is loaded and define implementations
function __init_plots__()
    @eval begin
        using Plots

        function plot_genetic_trend(years::Vector{Int}, means::Vector{Float64};
                                   title::String = "Genetic Trend",
                                   ylabel::String = "Mean EBV",
                                   show_regression::Bool = true)
            p = plot(years, means,
                    xlabel = "Year",
                    ylabel = ylabel,
                    title = title,
                    legend = :bottomright,
                    marker = :circle,
                    linewidth = 2,
                    label = "Observed")

            if show_regression
                # Fit linear regression
                x = Float64.(years)
                y = means
                β = [ones(length(x)) x] \ y
                trend = β[1] .+ β[2] .* x

                plot!(p, years, trend,
                      linestyle = :dash,
                      linewidth = 2,
                      label = "Trend ($(round(β[2], digits=2))/year)")
            end

            return p
        end

        function plot_selection_response(cumulative::Matrix{Float64},
                                        trait_names::Vector{String})
            n_gen, n_traits = size(cumulative)
            generations = 0:(n_gen-1)

            p = plot(xlabel = "Generation",
                    ylabel = "Cumulative Response",
                    title = "Selection Response by Trait",
                    legend = :topleft)

            for t in 1:n_traits
                plot!(p, generations, cumulative[:, t],
                      label = trait_names[t],
                      linewidth = 2,
                      marker = :circle)
            end

            return p
        end

        function plot_relationship_heatmap(A::Matrix{Float64};
                                          title::String = "Relationship Matrix")
            return heatmap(A,
                          title = title,
                          color = :viridis,
                          aspect_ratio = :equal,
                          xlabel = "Animal",
                          ylabel = "Animal")
        end

        function plot_ebv_distribution(ebv::Vector{Float64};
                                      title::String = "EBV Distribution",
                                      selected::Vector{Int} = Int[])
            p = histogram(ebv,
                         xlabel = "Estimated Breeding Value",
                         ylabel = "Frequency",
                         title = title,
                         legend = :topright,
                         alpha = 0.7,
                         label = "All Animals")

            if !isempty(selected)
                histogram!(p, ebv[selected],
                          alpha = 0.7,
                          label = "Selected",
                          color = :red)
            end

            return p
        end

        function plot_allele_frequency(generations::Vector{Int}, frequencies::Vector{Float64};
                                      title::String = "Allele Frequency Over Time")
            p = plot(generations, frequencies,
                    xlabel = "Generation",
                    ylabel = "Allele Frequency",
                    title = title,
                    linewidth = 2,
                    ylim = (0, 1),
                    legend = false)

            # Add fixation lines
            hline!(p, [0.0, 1.0], linestyle = :dash, color = :gray, alpha = 0.5)

            return p
        end

        function plot_inbreeding_trend(generations::Vector{Int}, F::Vector{Float64};
                                      target_rate::Float64 = 0.01)
            p = plot(generations, F,
                    xlabel = "Generation",
                    ylabel = "Inbreeding Coefficient",
                    title = "Inbreeding Trend",
                    linewidth = 2,
                    marker = :circle,
                    legend = :topleft,
                    label = "Observed F")

            # Add target line (cumulative from target rate)
            F_target = target_rate .* generations
            plot!(p, generations, F_target,
                  linestyle = :dash,
                  label = "Target (ΔF = $target_rate)",
                  color = :green)

            return p
        end
    end
end

# =============================================================================
# TEXT-BASED VISUALIZATIONS (for terminal output)
# =============================================================================

"""
    ascii_histogram(values::Vector{Float64}; bins::Int = 20, width::Int = 50)

Create ASCII histogram for terminal display.

# Example
```julia
julia> ascii_histogram(randn(1000))
   -3.2 |██
   -2.6 |████
   -2.0 |████████
   ...
```
"""
function ascii_histogram(values::Vector{Float64}; bins::Int = 20, width::Int = 50)
    min_val, max_val = extrema(values)
    bin_width = (max_val - min_val) / bins

    # Count values in each bin
    counts = zeros(Int, bins)
    for v in values
        bin_idx = min(bins, max(1, ceil(Int, (v - min_val) / bin_width)))
        counts[bin_idx] += 1
    end

    max_count = maximum(counts)
    scale = width / max_count

    # Print histogram
    println("\n  Value    | Frequency")
    println("  " * "-"^10 * "|" * "-"^(width + 5))

    for i in 1:bins
        bin_start = min_val + (i - 1) * bin_width
        bar_length = round(Int, counts[i] * scale)
        bar = "█"^bar_length

        @printf("  %7.2f  |%s %d\n", bin_start, bar, counts[i])
    end
end

"""
    ascii_scatter(x::Vector{Float64}, y::Vector{Float64};
                 width::Int = 60, height::Int = 20)

Create ASCII scatter plot for terminal display.
"""
function ascii_scatter(x::Vector{Float64}, y::Vector{Float64};
                      width::Int = 60, height::Int = 20)
    x_min, x_max = extrema(x)
    y_min, y_max = extrema(y)

    # Create grid
    grid = fill(' ', height, width)

    # Plot points
    for (xi, yi) in zip(x, y)
        col = round(Int, (xi - x_min) / (x_max - x_min) * (width - 1)) + 1
        row = height - round(Int, (yi - y_min) / (y_max - y_min) * (height - 1))
        col = clamp(col, 1, width)
        row = clamp(row, 1, height)
        grid[row, col] = '*'
    end

    # Print plot
    println("\n" * " "^10 * "┌" * "─"^width * "┐")
    for i in 1:height
        y_val = y_max - (i - 1) * (y_max - y_min) / (height - 1)
        @printf("%9.2f │", y_val)
        println(String(grid[i, :]) * "│")
    end
    println(" "^10 * "└" * "─"^width * "┘")

    # X-axis labels
    @printf("%10s", "")
    @printf("%-$(width÷2)s", string(round(x_min, digits = 2)))
    @printf("%$(width÷2)s\n", string(round(x_max, digits = 2)))
end

"""
    print_summary_table(data::DataFrame; max_rows::Int = 20)

Print a formatted summary table to the terminal.
"""
function print_summary_table(df::DataFrame; max_rows::Int = 20)
    # Get column widths
    n_cols = ncol(df)
    col_names = names(df)
    col_widths = [max(length(string(n)), 10) for n in col_names]

    # Header
    header = join([rpad(string(n), w) for (n, w) in zip(col_names, col_widths)], " | ")
    println("\n" * header)
    println("-"^length(header))

    # Rows
    n_rows = min(nrow(df), max_rows)
    for i in 1:n_rows
        row_str = join([rpad(string(round(df[i, j], digits = 4)), col_widths[j])
                       for j in 1:n_cols], " | ")
        println(row_str)
    end

    if nrow(df) > max_rows
        println("... ($(nrow(df) - max_rows) more rows)")
    end
end

"""
    print_matrix(A::Matrix{Float64}; name::String = "Matrix", max_size::Int = 10)

Print a matrix in formatted form.
"""
function print_matrix(A::Matrix{Float64}; name::String = "Matrix", max_size::Int = 10)
    m, n = size(A)
    println("\n$name ($m × $n):")

    show_m = min(m, max_size)
    show_n = min(n, max_size)

    for i in 1:show_m
        print("  [")
        for j in 1:show_n
            @printf("%8.4f", A[i, j])
            if j < show_n
                print(", ")
            end
        end
        if n > show_n
            print(", ...")
        end
        println("]")
    end

    if m > show_m
        println("  ...")
    end
end

# =============================================================================
# REPORT GENERATION
# =============================================================================

"""
    generate_analysis_report(results::NamedTuple; filename::String = "report.txt")

Generate a text-based analysis report.

# Sections
1. Executive Summary
2. Genetic Parameters
3. Selection Results
4. Economic Analysis
5. Recommendations
"""
function generate_analysis_report(results::Dict; filename::String = "report.txt")
    open(filename, "w") do io
        println(io, "="^70)
        println(io, "        ANIMAL GENETIC IMPROVEMENT ANALYSIS REPORT")
        println(io, "="^70)
        println(io, "\nGenerated: $(Dates.now())")
        println(io, "\n" * "-"^70)

        # Print each section
        for (section, data) in results
            println(io, "\n## $section\n")

            if data isa DataFrame
                # Print DataFrame
                show(io, data; allrows = true)
            elseif data isa Dict
                for (key, value) in data
                    println(io, "  $key: $value")
                end
            else
                println(io, "  $data")
            end

            println(io, "\n" * "-"^70)
        end
    end

    println("Report saved to: $filename")
end
