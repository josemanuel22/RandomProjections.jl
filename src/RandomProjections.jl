module RandomProjections

using Random
using LinearAlgebra

export RandomProjection, random_slice, get_slice, apply_defining_function,
       linear_projection, circular_projection, poly_projection, get_powers,
       homopoly, max_rand_proj, max_rand_proj_with_nn

"""
    RandomProjection(ftype="linear", nofprojections=10, degree=2, radius=2.0)

Configure linear, homogeneous polynomial ("poly") or circular slices.
The floating-point type of the radius determines the sampling precision.
The optional theta field is reserved for user-managed directions.
"""
mutable struct RandomProjection{T<:AbstractFloat}
    ftype::String
    nofprojections::Int
    degree::Int
    radius::T
    theta::Union{Nothing,Matrix{T}}

    function RandomProjection(ftype::String="linear", nofprojections::Int=10,
                              degree::Int=2, radius::Real=2.0)
        ftype in ("linear", "poly", "circular") || throw(ArgumentError("unknown projection: $ftype"))
        nofprojections > 0 || throw(ArgumentError("expected at least one projection"))
        degree >= 0 || throw(ArgumentError("degree must be nonnegative"))
        r = float(radius)
        isfinite(r) && r >= 0 || throw(ArgumentError("radius must be finite and nonnegative"))
        new{typeof(r)}(ftype, nofprojections, degree, r, nothing)
    end
end

"""Count degree-k monomials in d variables without enumerating them."""
function homopoly(d::Int, k::Int)
    d > 0 || throw(ArgumentError("dimension must be positive"))
    k >= 0 || throw(ArgumentError("degree must be nonnegative"))
    return binomial(Base.Checked.checked_add(d - 1, k), k)
end

"""List homogeneous exponents in lexicographic order, e.g. get_powers(2, 1) == [(0, 1), (1, 0)]."""
function get_powers(d::Int, k::Int)
    count = homopoly(d, k)
    result = Vector{NTuple{d,Int}}(undef, count)
    powers = zeros(Int, d)
    _fill_powers!(result, powers, 1, k, 1)
    return result
end

function _fill_powers!(result, powers, i, remaining, index)
    if i == length(powers)
        powers[i] = remaining
        result[index] = Tuple(powers)
        return index + 1
    end
    for exponent in 0:remaining
        powers[i] = exponent
        index = _fill_powers!(result, powers, i + 1, remaining - exponent, index)
    end
    return index
end

"""
    random_slice([rng], rp, d)

Draw one independent Gaussian direction per row and normalize it to unit
length. Circular centers instead have norm rp.radius. Pass an RNG to replay draws.
"""
function random_slice(rng::AbstractRNG, rp::RandomProjection{T}, d::Int) where T
    d > 0 || throw(ArgumentError("dimension must be positive"))
    width = rp.ftype == "poly" ? homopoly(d, rp.degree) : d
    theta = randn(rng, T, rp.nofprojections, width)
    scale = rp.ftype == "circular" ? rp.radius : one(T)
    for row in eachrow(theta)
        normalize!(row)
        row .*= scale
    end
    return theta
end

random_slice(rp::RandomProjection, d::Int) = random_slice(Random.default_rng(), rp, d)

"""Project N row samples onto L row directions, returning an N × L matrix."""
linear_projection(X::AbstractMatrix{<:Real}, theta::AbstractMatrix{<:Real}) = X * transpose(theta)

"""Evaluate homogeneous polynomials with one coefficient row per slice, in get_powers order."""
function poly_projection(rp::RandomProjection, X::AbstractMatrix{<:Real}, theta::AbstractMatrix{<:Real})
    n, d = size(X)
    width = homopoly(d, rp.degree)
    size(theta, 2) == width || throw(DimensionMismatch("expected $width coefficients per row"))
    T = float(promote_type(eltype(X), eltype(theta)))
    features = ones(T, n, width)
    for (j, powers) in enumerate(get_powers(d, rp.degree))
        for (i, exponent) in enumerate(powers)
            iszero(exponent) && continue
            @views features[:, j] .*= T.(X[:, i]) .^ exponent
        end
    end
    return linear_projection(features, theta)
end

"""Return Euclidean distances from every sample row to every center row."""
function circular_projection(X::AbstractMatrix{<:Real}, theta::AbstractMatrix{<:Real})
    size(X, 2) == size(theta, 2) || throw(DimensionMismatch("center width must match sample width"))
    T = float(promote_type(eltype(X), eltype(theta)))
    distances = Matrix{T}(undef, size(X, 1), size(theta, 1))
    for (j, center) in enumerate(eachrow(theta)), (i, x) in enumerate(eachrow(X))
        s = zero(T)
        for k in eachindex(x, center)
            s += abs2(T(x[k]) - T(center[k]))
        end
        distances[i, j] = sqrt(s)
    end
    return distances
end

"""Apply a supplied bank of directions or centers to the rows of X."""
function get_slice(rp::RandomProjection, X::AbstractMatrix, theta::AbstractMatrix)
    rp.ftype == "linear" && return linear_projection(X, theta)
    rp.ftype == "poly" && return poly_projection(rp, X, theta)
    rp.ftype == "circular" && return circular_projection(X, theta)
    throw(ArgumentError("unknown projection: $(rp.ftype)"))
end

"""Alias for get_slice(rp, X, theta)."""
const apply_defining_function = get_slice

"""
    max_rand_proj(rp, X, Y, score; rng=Random.default_rng(), theta=...)

Maximize a finite real score over a shared bank of slices. The score receives
two column views as vectors. Return the best value, row index and a one-row
matrix for reuse. Ties select the first row. No parameters are mutated.
"""
function max_rand_proj(rp::RandomProjection, X::AbstractMatrix, Y::AbstractMatrix, score;
                       rng=Random.default_rng(), theta=random_slice(rng, rp, size(X, 2)))
    size(X, 2) == size(Y, 2) || throw(DimensionMismatch("sample widths must match"))
    size(theta, 1) > 0 || throw(ArgumentError("empty projection bank"))
    A, B = get_slice(rp, X, theta), get_slice(rp, Y, theta)
    values = map(eachcol(A), eachcol(B)) do x, y
        value = score(x, y)
        value isa Real && isfinite(value) || throw(ArgumentError("expected a finite real score"))
        value
    end
    value, index = findmax(values)
    return (value=value, index=index, theta=theta[index:index, :])
end

"""
    max_rand_proj_with_nn(model, X, Y, score, iterations=50, lr=1e-4)

Load Flux first. Ascend a differentiable scalar score with Adam, updating
model in place. Inputs here use Flux convention (features × samples).
Return the score before each update. Use a bounded objective or constrain
the model to prevent unbounded scaling.
"""
function max_rand_proj_with_nn end

# Julia before 1.9 treats Flux as a regular dependency.
if !isdefined(Base, :get_extension)
    import Flux
    include("neural.jl")
end

end
