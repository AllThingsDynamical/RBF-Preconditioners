include("../../src/custom_plots.jl")

xlim = (-π, π)
ylim = (-π, π)
Nx = Ny = 50
x = LinRange(xlim[1], xlim[2], Nx)
y = LinRange(ylim[1], ylim[2], Ny)

rectilinear_grid = zeros(2, Nx*Ny)
k = 1
for i=1:Nx
    for j=1:Ny
        rectilinear_grid[1, k] = x[i]
        rectilinear_grid[2, k] = y[j]
        k += 1
    end
end

figure = scatter(rectilinear_grid[1,:], 
                rectilinear_grid[2,:],
                label=false, 
                xlabel="x", ylabel="y")
savefig("experiments/rectilinear_grid/rectilinear_grid.png")