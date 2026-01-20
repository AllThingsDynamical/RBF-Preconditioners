using LinearAlgebra
using SpecialFunctions

struct Matern{T}
    ν::T
    l::T
    kernel::Function

    function Matern(ν::T, l::T) where {T}
        kernel_function = function (x::Vector{T}, y::Vector{T}) where{T}
            d = norm(x-y)
            normalization_constant = 2^(1-ν) / gamma(ν)
            polynomial_part = (sqrt(2*ν)*d/l)^(ν)
            bessel_part = besselk(ν, sqrt(2*ν)*d/l)
            if abs(d) < 1e-6
                return 1.0
            else
                return normalization_constant*polynomial_part*bessel_part
            end
        end
        new{typeof(l)}(ν, l, kernel_function)
    end
end

function eval_kernel(X::Matrix{T}, kernel::Function) where {T}
    d, M = size(X)
    G = zeros(M, M)
    Base.Threads.@threads for i=1:M
        @inbounds for j=1:M
            G[i,j] = kernel(X[:,i], X[:,j])
        end 
    end
    return G
end

function eval_kernel(X::Matrix{T}, Y::Matrix{T}, kernel::Function) where {T}
    _, M1 = size(X)
    _, M2 = size(Y)
    G = zeros(M1, M2)
    Base.Threads.@threads for i=1:M1
        @inbounds for j=1:M2
            G[i,j] = kernel(X[:,i], Y[:,j])
        end
    end
    return G
end