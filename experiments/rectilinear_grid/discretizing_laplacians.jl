using SparseArrays
using LinearAlgebra
include("../../src/custom_plots.jl")


function laplacian1d_periodic(a::Real, b::Real, N::Int)
    N ≥ 3 || throw(ArgumentError("Need N ≥ 3 for a meaningful periodic Laplacian."))
    a = float(a); b = float(b)
    Ldom = b - a
    Ldom > 0 || throw(ArgumentError("Require b > a."))

    h = Ldom / N
    x = a .+ (0:N-1) .* h

    # Tridiagonal part
    L = spdiagm(-1 => ones(N-1), 0 => -2.0 .* ones(N), 1 => ones(N-1))

    # Periodic wrap
    L[1, N] = 1.0
    L[N, 1] = 1.0

    L ./= h^2
    return x, sparse(L)
end

function laplacian1d_dirichlet0(a::Real, b::Real, N::Int)
    N ≥ 2 || throw(ArgumentError("Need N ≥ 2."))
    a = float(a); b = float(b)
    Ldom = b - a
    Ldom > 0 || throw(ArgumentError("Require b > a."))

    h = Ldom / (N - 1)
    x = a .+ (0:N-1) .* h

    # Interior second-difference
    L = spdiagm(-1 => ones(N-1), 0 => -2.0 .* ones(N), 1 => ones(N-1))

    # Strong Dirichlet on boundary nodes: u1=0, uN=0
    L[1, :] .= 0.0
    L[1, 1]  = 1.0
    L[end, :] .= 0.0
    L[end, end] = 1.0

    L ./= h^2
    return x, sparse(L)
end

function laplacian1d_neumann0(a::Real, b::Real, N::Int)
    N ≥ 2 || throw(ArgumentError("Need N ≥ 2."))
    a = float(a); b = float(b)
    Ldom = b - a
    Ldom > 0 || throw(ArgumentError("Require b > a."))

    h = Ldom / (N - 1)
    x = a .+ (0:N-1) .* h

    I = Int[]
    J = Int[]
    V = Float64[]

    if N == 2
        # With only two points, Neumann0 + second difference is degenerate.
        # This is the minimal consistent operator: u_xx at endpoints from ghost elimination.
        push!(I,1); push!(J,1); push!(V,-2.0)
        push!(I,1); push!(J,2); push!(V, 2.0)
        push!(I,2); push!(J,1); push!(V, 2.0)
        push!(I,2); push!(J,2); push!(V,-2.0)
        L = sparse(I, J, V, 2, 2) / (h^2)
        return x, L
    end

    # interior rows: standard stencil
    for i in 2:N-1
        push!(I,i); push!(J,i-1); push!(V, 1.0)
        push!(I,i); push!(J,i);   push!(V,-2.0)
        push!(I,i); push!(J,i+1); push!(V, 1.0)
    end

    # Neumann boundary rows (ghost-point elimination)
    # row 1: -2 u1 + 2 u2
    push!(I,1); push!(J,1); push!(V,-2.0)
    push!(I,1); push!(J,2); push!(V, 2.0)

    # row N: 2 u_{N-1} - 2 uN
    push!(I,N); push!(J,N-1); push!(V, 2.0)
    push!(I,N); push!(J,N);   push!(V,-2.0)

    L = sparse(I, J, V, N, N) / (h^2)
    return x, L
end



function full_laplacian(D::AbstractMatrix, ndims::Int)
    ndims ≥ 1 || throw(ArgumentError("ndims must be ≥ 1"))
    n, m = size(D)
    n == m || throw(ArgumentError("D must be square"))
    n ≥ 2 || throw(ArgumentError("D must be at least 2×2"))

    Ds = sparse(D)
    Id = I(n)

    # Build L = sum_k kron(I,...,Ds,...,I)
    L = spzeros(eltype(Ds), n^ndims, n^ndims)

    for k in 1:ndims
        term = nothing
        for j in 1:ndims
            Fj = (j == k) ? Ds : Id
            term = term === nothing ? Fj : kron(term, Fj)
        end
        L .+= term
    end

    return sparse(L)
end


begin
xmin = -π
xmax = π
N = 10
ndims = 2
x, D = laplacian1d_periodic(xmin, xmax, N)
L = full_laplacian(D, ndims)
figure1 = heatmap(L, title="Periodic")
savefig("experiments/rectilinear_grid/laplacians/periodic.png")
end

begin
xmin = -π
xmax = π
N = 10
ndims = 2
x, D = laplacian1d_dirichlet0(xmin, xmax, N)
L = full_laplacian(D, ndims)
figure2 = heatmap(L, title="Dirichlet")
savefig("experiments/rectilinear_grid/laplacians/dirichlet.png")
end

begin
xmin = -π
xmax = π
N = 10
ndims = 2
x, D = laplacian1d_neumann0(xmin, xmax, N)
L = full_laplacian(D, ndims)
figure3 = heatmap(L, title="Neumann")
savefig("experiments/rectilinear_grid/laplacians/neumann.png")
end