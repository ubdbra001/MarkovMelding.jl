
"""
    Abstract Pooling

A rule the combines the submodel prior marginals of the link parameter into the pooled prior
"""
abstract type AbstractPooling end

"""
    ProductOfExperts()

Product-of-experts pooling: ``p_{\\text{pool}}(\\phi) \\propto \\prod_m p_m(\\phi)``.
Every ``p_m(\\phi)`` cancels, so the melded density is the product of the submodel joints and
no marginal of the link is ever evaluated.
"""
struct ProductOfExperts <: AbstractPooling end

"""
    Dictatorial(k::Int)

Dictatorial pooling, ``p_{\\text{pool}}(\\phi) = p_k(\\phi)``: submodel `k` keeps its prior on
the link and every other submodel has its own prior on the link divided out.
"""
struct Dictatorial <: AbstractPooling
    dictator::Int
    function Dictatorial(k::Integer)
        k >= 1 || throw(ArgumentError("the dictator must be positive, got $k"))
        return new(Int(k))
    end
end

"""
    LogPooling(w::AbstractVector{<:Real})

Logarithmic pooling, ``p_{\\text{pool}}(\\phi) \\propto \\prod_{m=1}^M p_m(\\phi)^{w_m}``: combines
submodel priors on the link as a weighted geometric average using non-negative weights `w`.
"""
struct LogPooling <: AbstractPooling
    weights::Vector{Float64}
    function LogPooling(w::AbstractVector{<:Real})
        isempty(w) && throw(ArgumentError("Weight vector is empty"))
        any(isinf, w) && throw(ArgumentError("Invalid value in weight vector: Inf"))
        any(isnan, w) && throw(ArgumentError("Invalid value in weight vector: NaN"))
        any(<(0), w) && throw(ArgumentError("Invalid negative value in weight vector"))
        all(==(0), w) && throw(ArgumentError("Weights vector needs at least 1 non-zero weight"))
        sum(w) ≈ 1.0 || @warn("Values in weights vector do not sum to 1.0 ")
        return new(Float64.(w))
    end
end

""" SharedLink

Holds details of link parameters

# Fields
- `names`: The name of the link parameter in each submodel.
- `priors`: The priors for the link parameter in each submodel.
- `inv_b`: Inverse bijector mapping the link parameter from unconstrained space to its
  constrained prior support (shared across all submodels).
"""
struct SharedLink{B}
    names::Vector{<:VarName}
    priors::Vector
    inv_b::B
end

"""
    Base.show(io::IO, sl::SharedLink)

Display a human-readable summary of `sl`, detailing the number of submodels,
the shared parameter support, the inverse bijector type, and each submodel's
link variable name and marginal prior distribution.
"""
function Base.show(io::IO, sl::SharedLink)
    n = length(sl.names)
    support = isempty(sl.priors) ? "unknown" : (minimum(sl.priors[1]), maximum(sl.priors[1]))
    transform = nameof(typeof(sl.inv_b))
    pad = isempty(sl.names) ? 0 : maximum(length ∘ string, sl.names)

    println(io, "SharedLink")
    println(io, "  submodels : $n")
    println(io, "  support   : $support")
    println(io, "  transform : $transform")
    print(io,   "  marginals :")
    for (i, (name, prior)) in enumerate(zip(sl.names, sl.priors))
        println(io)
        print(io, "    [$i] ", rpad(string(name), pad), " ~ ", prior)
    end
end

"""
    ParameterMap{N}

Mapping between a global unconstrained parameter vector and the local parameter
vectors of `N` submodels in a [`MeldedModel`](@ref).

# Fields
- `names::NTuple{N, Vector{VarName}}`: Ordered parameter names for each submodel.
- `indices::NTuple{N, Vector{Int}}`: Global vector indices corresponding to each submodel's parameters. The shared link parameter always maps to index `1`.
- `dimension::Int`: Total number of unique unconstrained parameters across all submodels.
"""
struct ParameterMap{N}
    names::NTuple{N, Vector{VarName}}
    indices::NTuple{N, Vector{Int}}
    dimension::Int
end

"""
    Base.show(io::IO, pm::ParameterMap)

Display a human-readable summary of `pm`, showing its total global dimension and
each submodel's parameter-to-global-index mappings (`name => index`).
"""
function Base.show(io::IO, pm::ParameterMap)
    println(io, "ParameterMap (dimension = $(pm.dimension)):")
    for (i, (names, idxs)) in enumerate(zip(pm.names, pm.indices))
        pairs = join(("$n => $idx" for (n, idx) in zip(names, idxs)), ", ")
        print(io, "  Submodel $i: [$pairs]")
        i < length(pm.indices) && println(io)
    end
end

"""
    MeldedModel{P<:AbstractPooling, B}

The Markov melded target model constructed by [`meld`](@ref).

# Fields
- `submodels::Vector`: The compiled submodels combined in the melded target.
- `link::SharedLink{B}`: Shared link parameter metadata, marginal priors, and link transformation.
- `pooling::P`: The pooling strategy used to combine the link parameter's marginal priors.
- `param_map::ParameterMap`: Index mapping between the global parameter vector and each submodel's local parameters.
"""
struct MeldedModel{P<:AbstractPooling, B}
    submodels::Vector
    link::SharedLink{B}
    pooling::P
    param_map::ParameterMap
end

"""
    Base.show(io::IO, m::MeldedModel)

Display a human-readable summary of `m`, showing the number of submodels, total global
parameter dimension, pooling strategy, shared link parameter specification, and per-submodel
parameter-to-index mappings.
"""
function Base.show(io::IO, m::MeldedModel)
    n_sub = length(m.submodels)
    dim = m.param_map.dimension
    sl = m.link
    support = isempty(sl.priors) ? "unknown" : (minimum(sl.priors[1]), maximum(sl.priors[1]))
    transform = nameof(typeof(sl.inv_b))
    pad = isempty(sl.names) ? 0 : maximum(length ∘ string, sl.names)

    println(io, "MeldedModel ($n_sub submodels, global dimension = $dim)")
    println(io, "  Pooling : $(m.pooling)")
    println(io, "  Link    : support = $support, transform = $transform")
    for (i, (name, prior)) in enumerate(zip(sl.names, sl.priors))
        println(io, "    [$i] ", rpad(string(name), pad), " ~ ", prior)
    end
    print(io, "  Parameters :")
    for (i, (names, idxs)) in enumerate(zip(m.param_map.names, m.param_map.indices))
        pairs = join(("$n => $idx" for (n, idx) in zip(names, idxs)), ", ")
        println(io)
        print(io, "    [$i] $pairs")
    end
end
