include("../../src/laplacians.jl")
include("../../src/grids.jl")
include("../../src/custom_plots.jl")
using LinearAlgebra

xlim = (-π, π)
ylim = (-π, π)
Nx = Ny = 50
ndims = 2
rho = 0.1
ν = 1.0


begin
    _, D = laplacian1d_periodic(xlim[1], xlim[2], Nx)
    L = full_laplacian(D, ndims)

    d = ndims
    a = ν + d/2

    P = (2*ν / rho^2)*I - L
    E1 = eigvals(Array(P))

    figure1 = heatmap(P, title="Periodic Primitive matrix")
    figure2 = plot(E1, label="Periodic")
    figure = plot(figure1, figure2, size=(1000, 300))
    savefig("experiments/rectilinear_grid/laplacians/p_periodic.png")
end

begin
    _, D = laplacian1d_dirichlet0(xlim[1], xlim[2], Nx)
    L = full_laplacian(D, ndims)

    d = ndims
    a = ν + d/2

    P = (2*ν / rho^2)*I - L
    E2 = eigvals(Array(P))

    figure1 = heatmap(P, title="Dirichlet Primitive matrix")
    figure2 = plot(E2, label="Dirichlet")
    figure = plot(figure1, figure2, size=(1000, 300))
    savefig("experiments/rectilinear_grid/laplacians/p_dirichlet.png")
end

begin
    _, D = laplacian1d_neumann0(xlim[1], xlim[2], Nx)
    L = full_laplacian(D, ndims)

    d = ndims
    a = ν + d/2

    P = (2*ν / rho^2)*I - L
    E3 = eigvals(Array(P))

    figure1 = heatmap(P, title="Neumann Primitive matrix")
    figure2 = plot(E3, label="Neumann")
    figure = plot(figure1, figure2, size=(1000, 300))
    savefig("experiments/rectilinear_grid/laplacians/p_neumann.png")
end

begin
    figure = plot(E1, label="Periodic")
    plot!(E2, label="Dirichlet")
    plot!(E3, label="Neumann")
    savefig("experiments/rectilinear_grid/laplacians/p_spectrum.png")
end