fixture_randn(rng, ::Type{T}, dims...) where {T <: Real} = randn(rng, T, dims...)
fixture_randn(rng, ::Type{T}, dims...) where {T <: Complex} = complex_randn(rng, T, dims...)

# Generate complex fixtures from StableRNGs' guaranteed real streams.
function complex_randn(rng, ::Type{Complex{T}}, dims...) where {T}
    return Complex{T}.(randn(rng, T, dims...), randn(rng, T, dims...)) ./ sqrt(T(2))
end
