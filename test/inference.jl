
# 1. Unconstrained (-Inf, Inf) 2-model meld (dimension = 3: shared link + mu_local, sigma)
const MELDED_POE = meld(
    [M_NORM_1, M_MULTI_PARAM],
    [:phi, :theta],
    ProductOfExperts(),
)

# 2. Dictatorial pooling fixtures (using 3 submodels lets you test first, middle, and last dictator)
const MELDED_DICT_1 = meld(
    [M_NORM_1, M_NORM_2, M_MULTI_PARAM],
    [:phi, :theta, :theta],
    Dictatorial(1),
)

const MELDED_DICT_2 = meld(
    [M_NORM_1, M_NORM_2, M_MULTI_PARAM],
    [:phi, :theta, :theta],
    Dictatorial(2),
)

# 3. Constrained (0, Inf) meld with non-first link placement
# `M_GAMMA` links on `phi ~ Gamma(2, 1)` (pos 1) and `M_MULTI_PARAM` links on `sigma ~ Exponential(1.0)` (pos 3)
const MELDED_CONSTRAINED = meld(
    [M_GAMMA, M_MULTI_PARAM],
    [:phi, :sigma],
    ProductOfExperts(),
)

