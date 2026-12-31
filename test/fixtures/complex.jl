# Generate complex fixtures from StableRNGs' guaranteed real streams.
function complex_randn(rng, ::Type{Complex{T}}, dims...) where {T}
    return Complex{T}.(randn(rng, T, dims...), randn(rng, T, dims...)) ./ sqrt(T(2))
end
