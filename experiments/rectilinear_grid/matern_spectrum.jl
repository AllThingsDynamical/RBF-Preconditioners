include("../../src/laplacians.jl")
include("../../src/grids.jl")
include("../../src/custom_plots.jl")
include("../../src/kernels.jl")
using LinearAlgebra

begin
    xlim = (-π, π)
    ylim = (-π, π)
    Nx = Ny = 50
    ndims = 2
end

rho = 0.3
ν = 7.0

begin
    _, D = laplacian1d_periodic(xlim[1], xlim[2], Nx)
    L = full_laplacian(D, ndims)

    d = ndims
    a = Int(ν + d/2)

    P = (2*ν / rho^2)*I - L
    Op = P^a
    E1 = eigvals(Array(Op));
end

begin
    grid = rectilinear_grid()
    kernel_object = Matern(ν, rho)
    kernel_f = kernel_object.kernel

    K = eval_kernel(grid, kernel_f)
    Ek = eigvals(K)

    Op_normalized = Op ./ maximum(Op)
    Pre = K*Op_normalized
    E_Pre = eigvals(Pre);
end

begin
    figure1 = heatmap(Pre, title="Preconditioned matrix")
    figure2 = plot(real.(E_Pre), label="After", yaxis=:log)
    plot!(Ek, label="Before", title="Spectrum")
    figure = plot(figure1, figure2, size=(1000, 300))
    display(figure)
    @show cond(K), cond(K)/cond(Pre)
    savefig("experiments/rectilinear_grid/preconditioned/$(ν)_$(rho)_conditioned.png")
end