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

"""
    adjust_prior_logdensity(p::LogPooling, priors, phi_val)

Logarithmic pooling adjustment to logdensity probability for a sample.
In this case `(weight - 1.0)` times each prior's logdensity is added to replace the
unweighted submodel priors with the weighted geometric average.
"""
function adjust_prior_logdensity(p::LogPooling, priors, phi_val)
    adj = 0.0
    for (weight, prior) in zip(p.weights, priors)
        # Skip weight == 1.0: avoids 0.0 * -Inf = NaN outside prior support and saves a logpdf call at other times
        weight == 1.0 && continue
        adj += (weight - 1.0) * Distributions.logpdf(prior, phi_val)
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
