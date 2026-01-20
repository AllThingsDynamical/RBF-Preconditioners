include("../../src/kernels.jl")
include("../../src/grids.jl")
include("../../src/custom_plots.jl")
using PrettyTables

R = [0.01, 0.1, 1.0, 10.0]
N = [1.0, 2.0, 3.0, 4.0, 5.0]
grid = rectilinear_grid()

covariances = []
covariances_plots = []
covariances_condition = []

for rho in R
    l_cond = []
    for nu in N
        kernel_object = Matern(nu, rho)
        kernel_f = kernel_object.kernel
        K = eval_kernel(grid, kernel_f)
        push!(covariances, K)

        kappa = cond(K)
        push!(l_cond, kappa)
        
        figure = heatmap(K, label=false, title="ν = $(nu), ρ = $(rho)")
        savefig("experiments/rectilinear_grid/covariances/rectilinear_ν=$(nu)_ρ=$(rho).png")
        push!(covariances_plots, figure)
    end
    push!(covariances_condition, l_cond)
end

data = reduce(hcat, covariances_condition)
table = pretty_table(data,
                    backend = :latex,
                    tf = tf_latex_booktabs)