using JuliaBUGS
using Distributions

JuliaBUGS.@bugs_primitive Normal Logistic Gamma Exponential

# Standard models with matching support (-Inf, Inf) for valid melding & PoE/Dictatorial tests
const M_NORM_1 = compile((@bugs begin
    phi ~ Normal(0, 1)
    y ~ Normal(phi, 1)
end), (; y = 0.5))

const M_NORM_2 = compile((@bugs begin
    theta ~ Logistic(2, 1)
    z ~ Normal(theta, 2)
end), (; z = 1.0))

const M_MULTI_PARAM = compile((@bugs begin
    theta ~ Normal(0, 2)
    mu_local ~ Normal(0, 5)
    sigma ~ Exponential(1.0)
    y ~ Normal(theta + mu_local, sigma)
end), (; y = 1.0))

# Constrained support (0, Inf) — tests Gamma/Exponential melding AND support mismatch against M_NORM_1
const M_GAMMA = compile((@bugs begin
    phi ~ Gamma(2, 1)
    y ~ Normal(phi, 1)
end), (; y = 1.5))

# Edge-case model — contains deterministic, observed, and hierarchical nodes all in one model
const M_INVALID_NODES = compile((@bugs begin
    hyper ~ Normal(0, 10)
    phi_hier ~ Normal(hyper, 1)   # Invalid: has parent
    phi_det = 2 * hyper           # Invalid: deterministic
    phi_obs ~ Normal(0, 1)        # Invalid: observed (passed in data below)
    y ~ Normal(phi_hier, 1)
end), (; phi_obs = 1.2, y = 0.5))