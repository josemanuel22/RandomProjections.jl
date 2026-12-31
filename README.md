# RandomProjections.jl

[![CI](https://github.com/josemanuel22/RandomProjections.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/josemanuel22/RandomProjections.jl/actions/workflows/CI.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Turn two multivariate samples into comparable one-dimensional slices.
Draw a bank of linear directions, homogeneous polynomials or circular
centers once, then apply it to both samples. You can also search the bank
for the slice that best separates them under your own score.

## Installation

From the Julia REPL, press `]` and run

```text
add https://github.com/josemanuel22/RandomProjections.jl
```

Julia 1.6.7 or later is supported. On Julia 1.9+ the core uses only
`Random` and `LinearAlgebra`. Install and load Flux separately for neural
projections. Older Julia versions install Flux with the package.

## Compare two samples

Rows are observations. If `X` has shape `N × d` and you request `L` slices,
the result has shape `N × L`, even when `L = 1`.

```julia
using RandomProjections, Random, Statistics

rng = MersenneTwister(42)
X = randn(rng, 500, 3)
Y = randn(rng, 500, 3)
Y[:, 1] .+= 1

rp = RandomProjection("linear", 64)
theta = random_slice(rng, rp, size(X, 2))
A = get_slice(rp, X, theta)
B = get_slice(rp, Y, theta)
@assert size(A) == (500, 64)

# Empirical sliced W₁ with equal sample sizes and uniform weights
sw1 = mean(abs.(sort(A; dims=1) .- sort(B; dims=1)))
@assert isfinite(sw1)
```

Each column compares the same direction in both samples. Drawing a second
bank for Y would change the comparison. Save the actual matrix to reproduce
the directions across Julia versions.

## Choose a map

`RandomProjection(kind, L, degree, radius)` defaults to
`RandomProjection("linear", 10, 2, 2.0)`.

| Kind | One output per row x | Width of theta | Norm of each sampled row |
| --- | --- | --- | --- |
| `"linear"` | dot product with a direction | d | 1 |
| `"poly"` | weighted sum of degree-k monomials | binomial(d + k − 1, k) | 1 |
| `"circular"` | Euclidean distance to a center | d | radius |

Use a Float32 radius such as `2f0` to sample Float32 directions. Explicit
coefficients and centers are used as supplied, without rescaling.

```julia
using RandomProjections

points = [1 2; 3 4]
quadratic = RandomProjection("poly", 2, 2)
@assert get_powers(2, 2) == [(0, 2), (1, 1), (2, 0)]
# Columns of the feature matrix are y², xy, x²
coefficients = [1 0 0; 0 1 1]
@assert get_slice(quadratic, points, coefficients) == [4 3; 16 21]

centers = [0 0; 3 4]
@assert circular_projection(points, centers) ≈ [sqrt(5) sqrt(8); 5 0]
```

Check `homopoly(d, k)` before choosing a high degree. Polynomial evaluation
materializes an N × binomial(d + k − 1, k) feature matrix. Even degrees
map x and −x to the same features.

## Find a separating direction

```julia
using RandomProjections, Statistics

P = [0 0; 2 0]
Q = [0 3; 1 3; 2 3]
bank = [1 0; 0 1]
gap(a, b) = abs(mean(a) - mean(b))
best = max_rand_proj(RandomProjection(), P, Q, gap; theta=bank)
@assert best.value == 3 && best.index == 2
@assert best.theta == [0 1]
```

Omit `theta` to sample a bank and pass `rng` for repeatability.
The score receives two vector views and must return a finite real number.
The first maximizer wins. This searches only the supplied or sampled rows.
For inference, select on independent data or repeat selection inside each
permutation.

## API guide

- `linear_projection(X, theta)`, `poly_projection(rp, X, theta)` and
  `circular_projection(X, theta)` evaluate individual maps.
- `get_slice(rp, X, theta)` dispatches by kind. `apply_defining_function` is an alias.
- `max_rand_proj_with_nn(model, X, Y, score, iterations, lr)` updates a Flux
  model in place using Adam and returns the score before each update.
  **Only this function uses features × observations**, following Flux.
  Use a bounded score or constrain the model to avoid arbitrary rescaling.
  See the [executable Flux example](test/neural.jl).

## Development

From a checkout, run the core tests, including the three examples above.

```sh
julia --project -e 'using Pkg; Pkg.test()'
```

Run the neural test in an isolated environment.

```sh
julia -e 'using Pkg; Pkg.activate(temp=true); Pkg.develop(path="."); Pkg.add("Flux"); include("test/neural.jl")'
```

### Migration from the original development version

Sampling now normalizes **rows**. Regenerate old banks if you need unit
directions. Circular centers must have d coordinates even for one center.
Polynomial coefficients always have one row per slice. The positional
constructor and the ordering of monomials are unchanged.
