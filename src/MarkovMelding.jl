"""
Markov Melding for `BUGSModel`s, based on Goudie, Presanis, Lunn, De Angelis and Wernisch,
*Joining and Splitting Models with Markov Melding*, Bayesian Analysis 14(1), 2019

Several submodels that share a link parameter are 'melded' into a single target density with 
the following posterior distribution:

```math
p_{\\text{meld}}(\\phi, \\psi_1, \\ldots, \\psi_M \\mid y_1, \\ldots, y_M)
  \\;\\propto\\; p_{\\text{pool}}(\\phi) \\prod_{m=1}^{M} \\frac{p_m(\\phi, \\psi_m, y_m)}{p_m(\\phi)},
```

where ``p_{\\text{pool}}`` is a pooling of the submodel marginals.
"""

module MarkovMelding


import LogDensityProblems, AbstractMCMC, AdvancedMH
using JuliaBUGS: model_parameters, BUGSModel, Bijectors

using Random
using Distributions
using AbstractPPL: VarName
using MetaGraphsNext: inneighbor_labels

export meld, MeldedModel
export AbstractPooling, ProductOfExperts, Dictatorial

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
    extract_prior(model, link_symbol::Symbol)

Extracts the prior distribution of the specified parameter from the model.
"""
function extract_prior(model, link_symbol::VarName)
    node_info = model.g[link_symbol]

    !node_info.is_stochastic && error("Link parameter $link_symbol must be a stochastic variable (~).")

    env = hasproperty(model, :evaluation_env) ? model.evaluation_env : NamedTuple()
    loop_vars = hasproperty(node_info, :loop_vars) ? node_info.loop_vars : NamedTuple()

    return node_info.node_function(env, loop_vars)
end

"""
    validate_link_parameter(model::BUGSModel, link_name::VarName)

Validate that `link_name` is a valid root prior parameter in `model` for Markov melding.

# Arguments
- `model::BUGSModel`: A compiled submodel whose graph contains `link_name`.
- `link_name::VarName`: The variable name of the candidate link parameter.

# Throws
- `ArgumentError`: If `link_name` is missing from `model`, is deterministic rather than stochastic, is observed data, or depends on parent nodes in the model graph.

# Returns
- `nothing` if all checks pass.
"""
function validate_link_parameter(model::BUGSModel, link_name::VarName)
    g = model.g
    haskey(g, link_name) || throw(
        ArgumentError("Link parameter `$link_name` not found in submodel.")
    )

    info = g[link_name]
    info.is_stochastic || throw(
        ArgumentError("Deterministic link parameters are not currently supported (got `$link_name`).")
    )
    !info.is_observed || throw(
        ArgumentError("Link parameter `$link_name` cannot be observed data.")
    )
    isempty(inneighbor_labels(g, link_name)) || throw(
        ArgumentError("Link parameter `$link_name` cannot have parent nodes in the submodel graph.")
    )

    return nothing
end

"""
    validate_link_priors(priors::AbstractVector{<:Distributions.Distribution})

Validate that the prior distributions assigned to the shared link parameter across all
submodels are mutually compatible.

Throws an `ArgumentError` if:
- `priors` mixes continuous and discrete distributions across submodels.
- `priors` have mismatched supports across submodels (for example, combining a constrained
  prior such as `Gamma` with an unconstrained prior such as `Normal`), ensuring a single
  shared bijector applies uniformly across all submodels.

Returns `nothing` when all priors pass validation (or when `length(priors) <= 1`).
"""
function validate_link_priors(priors::AbstractVector{<:Distributions.Distribution})
    length(priors) <= 1 && return nothing

    # Prevent mixing continuous and discrete distributions
    !allequal(p isa Distributions.ContinuousDistribution for p in priors) &&
        throw(ArgumentError("""
            Link parameter mixes continuous and discrete priors across submodels.
            This is not currently supported. Please re-examine your link parameter definitions."""
        ))

    # Prevent mixing constrained and unconstrained priors (or mismatched bounds)
    !allequal((minimum(p), maximum(p)) for p in priors) &&
        throw(ArgumentError("""
            Link parameter has mismatched prior supports across submodels (e.g. constrained vs. unconstrained).
            This is not currently supported. Please re-examine your link parameter definitions."""
        ))

    return nothing
end

"""
    validate_pooling(pooling::AbstractPooling, M::Integer)

Validate that `pooling` is compatible with `M` submodels.

By default, performs no validation and returns `nothing`. Specialized methods
throw an error if `pooling` cannot be applied to `M` submodels:

- `pooling::Dictatorial`: Throws a `BoundsError` if `pooling.dictator > M`.
"""
validate_pooling(pooling::AbstractPooling, M::Integer) = nothing

function validate_pooling(pooling::Dictatorial, M::Integer)
    pooling.dictator <= M || throw(
        ArgumentError("Dictator pooling with index $(pooling.dictator) exceeds the number of submodels ($M)")
    )
    return nothing
end

"""
    build_param_map(submodels::AbstractVector{<:BUGSModel}, links::AbstractVector{<:VarName}) -> ParameterMap

Construct a [`ParameterMap`](@ref) aligning the parameters of `submodels` into a single
global parameter space.

Each submodel's link parameter in `links` is assigned to global index `1`, while all
remaining local parameters are assigned sequential indices starting from `2`.

# Arguments
- `submodels`: Compiled submodels to be melded.
- `links`: Variable names identifying the shared link parameter in each submodel.

# Returns
- A [`ParameterMap`](@ref) storing per-submodel parameter names, global index mappings, and the total global dimension.
"""
function build_param_map(submodels::AbstractVector{<:BUGSModel}, links::AbstractVector{<:VarName})
    curr_slot = 1

    all_names = Vector{Vector{VarName}}()
    all_indices = Vector{Vector{Int}}()

    for (model, link) in zip(submodels, links)

        names = collect(VarName, model_parameters(model))
        indices = [var == link ? 1 : (curr_slot += 1) for var in names]

        push!(all_names, names)
        push!(all_indices, indices)
    end

    return ParameterMap(Tuple(all_names), Tuple(all_indices), curr_slot)
end

"""
    extract_submodel_params(param_map::ParameterMap, theta_global::AbstractVector)

Extract a tuple of parameter vectors for each submodel from `theta_global` according
to the index mappings in `param_map`.
"""
function extract_submodel_params(param_map::ParameterMap, theta_global::AbstractVector)
    return map(idx -> theta_global[idx], param_map.indices)
end

"""
    extract_submodel_params(melded::MeldedModel, theta_global::AbstractVector)

Convenience method to extract submodel parameter vectors directly from a [`MeldedModel`](@ref).
"""
extract_submodel_params(melded::MeldedModel, theta_global::AbstractVector) =
    extract_submodel_params(melded.param_map, theta_global)

"""
    meld(
    submodels::AbstractVector{<:BUGSModel},
    link_syms::AbstractVector{Symbol},
    pooling::AbstractPooling
)

Meld the submodels in preparation for sampling. 
The user should provide a Vector of BUGS models, a Vector of symbols identifying the linking
parameter for each model, and a pooling method.
"""
function meld(
    submodels::AbstractVector{<:BUGSModel},
    link_syms::AbstractVector{Symbol},
    pooling::AbstractPooling
)
    M = length(submodels)
    M >= 1 || throw(ArgumentError("There should be at least one submodel for melding"))

    length(link_syms) == M || throw(ArgumentError("got $(length(link_syms)) link specifications for $M submodels"))

    links = map(s -> VarName{s}(), link_syms)

    validate_pooling(pooling, M)

    validate_link_parameter.(submodels, links)
    
    priors = extract_prior.(submodels, links)
    
    # Ensure that all priors have the same support
    validate_link_priors(priors)

    b = Bijectors.bijector(priors[1])
    inv_b = Bijectors.inverse(b)

    shared_link = SharedLink(links, priors, inv_b)

    param_map = build_param_map(submodels, links)

    return MeldedModel(
        submodels,
        shared_link,
        pooling,
        param_map
    )
end

"""
    adjust_prior_logdensity(::ProductOfExperts, priors, phi_val)

Product of Experts adjustment to logdensity probability for a sample.
In this case no adjustment needed as the PoE pooling and adjustment cancel each other out.
"""
function adjust_prior_logdensity(::ProductOfExperts, priors, phi_val)
    return 0.0
end


"""
    adjust_prior_logdensity(p::Dictatorial, priors, phi_val)

Dictatorial adjustment to logdensity probability for a sample.
In this case the logdensity for each of the non-dicattorial priors needs to be
subtracted to prevent double counting.
"""
function adjust_prior_logdensity(p::Dictatorial, priors, phi_val)
    adj = 0.0
    for i in 1:length(priors)
        if i != p.dictator
            adj -= Distributions.logpdf(priors[i], phi_val)
        end
    end
    return adj
end

# Set the total count of unique parameters across all submodels
LogDensityProblems.dimension(melded::MeldedModel) = melded.param_map.dimension

# Declare basic log-density capability (LogDensityOrder{0} means target evaluation only)
LogDensityProblems.capabilities(::Type{<:MeldedModel}) = LogDensityProblems.LogDensityOrder{0}()

"""
    LogDensityProblems.logdensity(melded::MeldedModel, theta_global)

Evaluate the total log-density for a the melded model 
"""
function LogDensityProblems.logdensity(melded::MeldedModel, theta_global)

    phi_val, logjac = Bijectors.with_logabsdet_jacobian(
        melded.link.inv_b,
        theta_global[1],
    )

    submodel_thetas = extract_submodel_params(melded, theta_global)
    submodel_lps = LogDensityProblems.logdensity.(melded.submodels, submodel_thetas)

    M = length(melded.submodels)

    base_lp = sum(submodel_lps) - (M - 1) * logjac

    prior_adj = adjust_prior_logdensity(melded.pooling, melded.link.priors, phi_val)

    return base_lp + prior_adj
end

"""
    _bundle_melded(samples::AbstractVector, melded::MeldedModel, sampler::AbstractMCMC.AbstractSampler)

Slice raw sampler transitions into submodel parameter vectors, untransform each submodel's
draws to constrained `VarName` values, and merge them into a `Vector{AbstractMCMC.ParamsWithStats}`.
"""
function _bundle_melded(
    samples::AbstractVector,
    melded::MeldedModel,
    sampler::AbstractMCMC.AbstractSampler,
)
    all_draws = [
        AbstractMCMC.bundle_samples(
            [AdvancedMH.Transition(t.params[idx], t.lp, t.accepted) for t in samples],
            AbstractMCMC.LogDensityModel(m),
            sampler,
            nothing,
            Vector{AbstractMCMC.ParamsWithStats},
        )
        for (m, idx) in zip(melded.submodels, melded.param_map.indices)
    ]

    return [
        AbstractMCMC.ParamsWithStats(
            merge((d[i].params for d in all_draws)...),
            all_draws[1][i].stats,
        )
        for i in eachindex(samples)
    ]
end

"""
    _finish_chain(merged, chain_type::Type, discard_initial::Int, thinning::Int)

Return `merged` as-is when `chain_type` is `Any` or a vector of `ParamsWithStats`, or convert
it into the requested `chain_type` via `AbstractMCMC.from_samples`.
"""
function _finish_chain(
    merged::Vector{<:AbstractMCMC.ParamsWithStats},
    chain_type::Type,
    discard_initial::Int,
    thinning::Int,
)
    if chain_type === Any || chain_type <: AbstractVector{<:AbstractMCMC.ParamsWithStats}
        return merged
    end
    return AbstractMCMC.from_samples(
        chain_type,
        reshape(merged, :, 1);
        start=discard_initial + 1,
        thin=thinning,
    )
end

"""
    AbstractMCMC.bundle_samples(samples, wrapped::LogDensityModel{<:MeldedModel}, sampler, state, ::Type{<:AbstractVector{<:ParamsWithStats}}; kwargs...)

Bundle raw transitions from a `MeldedModel` into constrained `ParamsWithStats` draws.
"""
function AbstractMCMC.bundle_samples(
    samples::Vector,
    wrapped::AbstractMCMC.LogDensityModel{<:MeldedModel},
    sampler::AbstractMCMC.AbstractSampler,
    state,
    ::Type{<:AbstractVector{<:AbstractMCMC.ParamsWithStats}};
    kwargs...,
)
    return _bundle_melded(samples, wrapped.logdensity, sampler)
end

"""
    AbstractMCMC.sample(rng::Random.AbstractRNG, melded::MeldedModel, sampler::AbstractMCMC.AbstractSampler, N_or_isdone; chain_type=Any, discard_initial=0, thinning=1, kwargs...)

Draw MCMC samples from `melded`, untransforming and merging submodel parameters before
converting to `chain_type`.
"""
function AbstractMCMC.sample(
    rng::Random.AbstractRNG,
    melded::MeldedModel,
    sampler::AbstractMCMC.AbstractSampler,
    N_or_isdone;
    chain_type::Type=Any,
    discard_initial::Int=0,
    thinning::Int=1,
    kwargs...,
)
    merged = AbstractMCMC.sample(
        rng,
        AbstractMCMC.LogDensityModel(melded),
        sampler,
        N_or_isdone;
        chain_type=Vector{AbstractMCMC.ParamsWithStats},
        discard_initial=discard_initial,
        thinning=thinning,
        kwargs...,
    )
    return _finish_chain(merged, chain_type, discard_initial, thinning)
end

end
