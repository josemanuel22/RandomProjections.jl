function max_rand_proj_with_nn(model, X::AbstractMatrix, Y::AbstractMatrix,
                               score, iterations::Int=50, lr::Real=1e-4)
    size(X, 1) == size(Y, 1) || throw(DimensionMismatch("feature counts must match"))
    iterations >= 0 || throw(ArgumentError("iterations must be nonnegative"))
    isfinite(lr) && lr > 0 || throw(ArgumentError("expected a positive finite learning rate"))
    state = Flux.setup(Flux.Adam(lr), model)
    history = Vector{Float64}(undef, iterations)
    for i in eachindex(history)
        loss, grads = Flux.withgradient(model) do m
            -score(m(X), m(Y))
        end
        isfinite(loss) || throw(DomainError(loss, "nonfinite loss"))
        history[i] = -loss
        Flux.update!(state, model, grads[1])
    end
    return history
end
