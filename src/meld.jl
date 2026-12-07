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

- `pooling::Dictatorial`: Throws an `ArgumentError` if `pooling.dictator > M`.
- `pooling::LogPooling`: Throws an `ArgumentError` if `length(pooling.weights) != M`.
"""
validate_pooling(pooling::AbstractPooling, M::Integer) = nothing

function validate_pooling(pooling::Dictatorial, M::Integer)
    pooling.dictator <= M || throw(
        ArgumentError("Dictator pooling with index $(pooling.dictator) exceeds the number of submodels ($M)")
    )
    return nothing
end

function validate_pooling(pooling::LogPooling, M::Integer)
    W = length(pooling.weights)
    W == M || throw(
        ArgumentError("Mismatch between number of sub-models $M and number of weights $W")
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