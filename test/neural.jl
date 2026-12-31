using RandomProjections, Flux, Test

@testset "Flux gradient ascent" begin
    model = Dense(ones(Float32, 1, 2), false)
    X = ones(Float32, 2, 4)
    Y = zeros(Float32, 2, 3)
    score(a, b) = tanh(sum(a) / length(a) - sum(b) / length(b))
    history = max_rand_proj_with_nn(model, X, Y, score, 5, 0.01)
    @test history isa Vector{Float64}
    @test length(history) == 5
    @test first(history) ≈ tanh(2f0)
    @test last(history) > first(history)
    @test all(model.weight .> 1)
    @test_throws DimensionMismatch max_rand_proj_with_nn(model, X, Y[1:1, :], score)
    @test_throws ArgumentError max_rand_proj_with_nn(model, X, Y, score, -1)
end
