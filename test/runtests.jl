using RandomProjections
using Test, LinearAlgebra, Random

@testset "RandomProjections" begin
    @testset "Configuration and sampling" begin
        @test RandomProjection().theta === nothing
        @test_throws ArgumentError RandomProjection("unknown")
        @test_throws ArgumentError RandomProjection("linear", 0)
        @test_throws ArgumentError RandomProjection("poly", 1, -1)
        @test_throws ArgumentError RandomProjection("circular", 1, 2, Inf)
        @test_throws ArgumentError random_slice(RandomProjection(), 0)
        for kind in ("linear", "poly", "circular"), T in (Float32, Float64), L in (1, 7)
            rp = RandomProjection(kind, L, 2, T(2.5))
            theta = random_slice(MersenneTwister(23), rp, 3)
            @test theta == random_slice(MersenneTwister(23), rp, 3)
            @test eltype(theta) == T
            @test size(theta) == (L, kind == "poly" ? 6 : 3)
            @test all(row -> norm(row) ≈ (kind == "circular" ? 2.5 : 1), eachrow(theta))
            @test size(get_slice(rp, ones(T, 5, 3), theta)) == (5, L)
        end
    end

    @testset "Monomials" begin
        @test get_powers(3, 2) == [(0,0,2), (0,1,1), (0,2,0), (1,0,1), (1,1,0), (2,0,0)]
        @test get_powers(1, 0) == [(0,)]
        for d in 1:5, k in 0:4
            powers = get_powers(d, k)
            @test length(unique(powers)) == length(powers) == homopoly(d, k)
            @test all(p -> sum(p) == k, powers)
            @test issorted(powers)
        end
        @test homopoly(1000, 3) == 167167000
        @test_throws ArgumentError get_powers(0, 1)
        @test_throws ArgumentError homopoly(2, -1)
    end

    @testset "Exact values and shapes" begin
        X = [1 2; 3 4; 0 0]
        directions = [1 0; 1 -1]
        @test apply_defining_function(RandomProjection(), X, directions) == [1 -1; 3 -1; 0 0]
        @test linear_projection(view(X, :, :), directions[1:1, :]) == X[:, 1:1]
        rp = RandomProjection("poly")
        @test poly_projection(rp, X, [1 0 0; 0 1 1]) == [4 3; 16 21; 0 0]
        @test poly_projection(RandomProjection("poly", 1, 0), X, fill(3, 1, 1)) == fill(3, 3, 1)
        @test circular_projection(X, [1 2]) ≈ reshape([0, sqrt(8), sqrt(5)], 3, 1)
        @test circular_projection(X, [0 0; 3 4]) ≈ [sqrt(5) sqrt(8); 5 0; 0 5]
        for kind in ("linear", "poly", "circular")
            @test_throws DimensionMismatch get_slice(RandomProjection(kind), X, ones(1, 4))
        end
    end

    @testset "Shared search" begin
        rp = RandomProjection()
        X, Y = [1 2; 3 4], zeros(3, 2)
        theta = [1 0; 0 1; 0 -1]
        score(a, b) = abs(sum(a) - sum(b))
        best = max_rand_proj(rp, X, Y, score; theta=theta)
        @test best == (value=6, index=2, theta=[0 1])
        @test_throws ArgumentError max_rand_proj(rp, X, Y, (a,b) -> NaN)
        @test_throws DimensionMismatch max_rand_proj(rp, X, zeros(3, 1), score)
    end

    @testset "README" begin
        readme = read(joinpath(@__DIR__, "..", "README.md"), String)
        snippets = collect(eachmatch(r"```julia\n(.*?)\n```"s, readme))
        @test length(snippets) == 3
        for snippet in snippets
            include_string(Main, String(snippet.captures[1]), "README.md")
        end
    end
end
