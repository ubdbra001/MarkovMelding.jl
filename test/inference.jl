using LogDensityProblems
using Bijectors
using AdvancedMH
using AbstractMCMC
using Random
using LinearAlgebra
using MCMCChains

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

@testset "Helper tests" begin
    
    @testset "Extract submodel param tests" begin
        
        pm = MM.ParameterMap(
            (
                VarName[VarName{:phi}(), VarName{:mu1}()],
                VarName[VarName{:sigma2}(), VarName{:theta}(), VarName{:mu2}()],
                VarName[VarName{:eta}()],
            ),
            ([1, 2], [3, 1, 4], [1]),
            4,
        )

        theta_global = [10.0, 20.0, 30.0, 40.0]

        @testset "ParameterMap overload" begin
            sub_params = MM.extract_submodel_params(pm, theta_global)

            @test sub_params isa NTuple{3, Vector{Float64}}
            @test sub_params[1] == [10.0, 20.0]
            @test sub_params[2] == [30.0, 10.0, 40.0]
            @test sub_params[3] == [10.0]
        end

        @testset "MeldedModel convenience overload" begin
            for melded in (MELDED_POE, MELDED_CONSTRAINED)
                theta = collect(1.0:Float64(melded.param_map.dimension))
                expected = MM.extract_submodel_params(melded.param_map, theta)

                actual = MM.extract_submodel_params(melded, theta)
                @test actual == expected
                @test typeof(actual) === typeof(expected)
            end
        end

        @testset "Param extraction bounds tests" begin
            short_theta = ones(MELDED_POE.param_map.dimension - 1)
            @test_throws BoundsError MM.extract_submodel_params(MELDED_POE, short_theta)
            @test_throws BoundsError MM.extract_submodel_params(MELDED_POE, Float64[])
        end
    end

    @testset "Adjust prior logdensity tests" begin
        priors_unconstrained = (Normal(0.0, 1.0), Logistic(2.0, 1.0), Normal(0.0, 2.0))
        priors_constrained = (Gamma(2.0, 1.0), Exponential(1.0))

        @testset "PoE pooling adjustments" begin
            poe = ProductOfExperts()

            # Always 0.0 regardless of priors, phi value, or number of submodels
            @test MM.adjust_prior_logdensity(poe, priors_unconstrained, 0.5) === 0.0
            @test MM.adjust_prior_logdensity(poe, priors_constrained, 1.2) === 0.0
            @test MM.adjust_prior_logdensity(poe, (), 0.0) === 0.0
            # Even outside prior support, PoE performs no prior adjustment
            @test MM.adjust_prior_logdensity(poe, priors_constrained, -1.0) === 0.0
        end

        @testset "Dictatorial pooling adjustments" begin
            phi_val = 0.75

            # Dictator = 1 (first submodel): subtracts logpdf of priors 2 and 3
            expected_1 = -(
                Distributions.logpdf(priors_unconstrained[2], phi_val) +
                Distributions.logpdf(priors_unconstrained[3], phi_val)
            )

            @test (@inferred MM.adjust_prior_logdensity(
                Dictatorial(1), priors_unconstrained, phi_val
            )) ≈ expected_1

            # Dictator = 2 (middle submodel): subtracts logpdf of priors 1 and 3
            expected_2 = -(
                Distributions.logpdf(priors_unconstrained[1], phi_val) +
                Distributions.logpdf(priors_unconstrained[3], phi_val)
            )
            @test MM.adjust_prior_logdensity(
                Dictatorial(2), priors_unconstrained, phi_val
            ) ≈ expected_2

            # Dictator = 3 (last submodel): subtracts logpdf of priors 1 and 2
            expected_3 = -(
                Distributions.logpdf(priors_unconstrained[1], phi_val) +
                Distributions.logpdf(priors_unconstrained[2], phi_val)
            )
            @test MM.adjust_prior_logdensity(
                Dictatorial(3), priors_unconstrained, phi_val
            ) ≈ expected_3

            # Constrained priors (Gamma + Exponential)
            @test MM.adjust_prior_logdensity(
                Dictatorial(1), priors_constrained, 1.5
            ) ≈ -Distributions.logpdf(priors_constrained[2], 1.5)

            # Single-prior tuple with Dictatorial(1): loop skips index 1, adjustment is 0.0
            @test MM.adjust_prior_logdensity(
                Dictatorial(1), (Normal(0, 1),), 0.5
            ) === 0.0
        end
    end
end

@testset "LogDensityProblems interface & logdensity" begin
    @testset "Interface traits" begin
        for melded in (MELDED_POE, MELDED_DICT_1, MELDED_DICT_2, MELDED_CONSTRAINED)
            @test LogDensityProblems.dimension(melded) == melded.param_map.dimension
            @test LogDensityProblems.capabilities(typeof(melded)) ==
                  LogDensityProblems.LogDensityOrder{0}()
        end
    end

    @testset "Unconstrained PoE (zero log-Jacobian)" begin
        # MELDED_POE: [M_NORM_1, M_MULTI_PARAM], dimension = 3
        theta = [0.4, -1.2, 0.3]
        s1, s2 = MM.extract_submodel_params(MELDED_POE, theta)

        # For (-Inf, Inf) links, inv_b is identity so logjac == 0 and PoE adjustment == 0
        expected_lp =
            LogDensityProblems.logdensity(MELDED_POE.submodels[1], s1) +
            LogDensityProblems.logdensity(MELDED_POE.submodels[2], s2)

        actual_lp = LogDensityProblems.logdensity(MELDED_POE, theta)
        @test actual_lp ≈ expected_lp
    end

    @testset "Constrained PoE (non-zero log-Jacobian & non-first link)" begin
        # MELDED_CONSTRAINED: [M_GAMMA (phi ~ Gamma), M_MULTI_PARAM (sigma ~ Exponential)]
        # Tests that -(M - 1) * logjac is subtracted AND that sigma at index 3 of M_MULTI_PARAM
        # receives the transformed link value properly inside submodel logdensity
        theta = [0.2, 0.8, -0.5]
        phi_val, logjac = Bijectors.with_logabsdet_jacobian(
            MELDED_CONSTRAINED.link.inv_b, theta[1]
        )
        @test logjac != 0.0

        s1, s2 = MM.extract_submodel_params(MELDED_CONSTRAINED, theta)
        expected_lp =
            LogDensityProblems.logdensity(MELDED_CONSTRAINED.submodels[1], s1) +
            LogDensityProblems.logdensity(MELDED_CONSTRAINED.submodels[2], s2) -
            logjac

        actual_lp = LogDensityProblems.logdensity(MELDED_CONSTRAINED, theta)
        @test actual_lp ≈ expected_lp
    end

    @testset "Dictatorial logdensity & dictator-swap invariant" begin
        # MELDED_DICT_1 & MELDED_DICT_2: [M_NORM_1, M_NORM_2, M_MULTI_PARAM], dimension = 4
        theta = [0.6, -0.4, 0.2, 1.1]
        phi_val, logjac = Bijectors.with_logabsdet_jacobian(
            MELDED_DICT_1.link.inv_b, theta[1]
        )
        sub_thetas = MM.extract_submodel_params(MELDED_DICT_1, theta)
        base_lp =
            sum(LogDensityProblems.logdensity.(MELDED_DICT_1.submodels, sub_thetas)) -
            2 * logjac

        # 1. Analytical verification for Dictatorial(1)
        expected_dict1 =
            base_lp -
            Distributions.logpdf(MELDED_DICT_1.link.priors[2], phi_val) -
            Distributions.logpdf(MELDED_DICT_1.link.priors[3], phi_val)
        @test LogDensityProblems.logdensity(MELDED_DICT_1, theta) ≈ expected_dict1

        # 2. Algebraic invariant: swapping dictator from 1 to 2 shifts logdensity by
        #    logpdf(prior_1, phi_val) - logpdf(prior_2, phi_val)
        diff =
            LogDensityProblems.logdensity(MELDED_DICT_1, theta) -
            LogDensityProblems.logdensity(MELDED_DICT_2, theta)
        expected_diff =
            Distributions.logpdf(MELDED_DICT_1.link.priors[1], phi_val) -
            Distributions.logpdf(MELDED_DICT_1.link.priors[2], phi_val)
        @test diff ≈ expected_diff
    end

    @testset "logdensity numerical boundaries" begin
        # Truncated or empty parameter vectors
        @test_throws BoundsError LogDensityProblems.logdensity(MELDED_POE, [0.1, 0.2])
        @test_throws BoundsError LogDensityProblems.logdensity(MELDED_POE, Float64[])
    end
end

@testset "MCMC sampling & chain bundling" begin
    rng = MersenneTwister(88)
    n_draws = 50

    @testset "Default chain_type (Vector{ParamsWithStats})" begin
        d = LogDensityProblems.dimension(MELDED_POE)
        sampler = AdvancedMH.RWMH(MvNormal(zeros(d), 0.25 * I))

        draws = AbstractMCMC.sample(rng, MELDED_POE, sampler, n_draws, progress = false)

        @test draws isa Vector{<:AbstractMCMC.ParamsWithStats}
        @test length(draws) == n_draws

        # All parameters from both submodels are present in every draw
        expected_keys = Set([
            VarName{:phi}(),
            VarName{:theta}(),
            VarName{:mu_local}(),
            VarName{:sigma}(),
        ])
        @test all(d -> expected_keys ⊆ keys(d.params), draws)
        @test all(d -> d.params[VarName{:sigma}()] > 0.0, draws)
        @test all(d -> d.params[VarName{:phi}()] == d.params[VarName{:theta}()], draws)
        @test all(d -> hasproperty(d.stats, :lp), draws)
    end

    @testset "Constrained link untransformation" begin
        d = LogDensityProblems.dimension(MELDED_CONSTRAINED)
        sampler = AdvancedMH.RWMH(MvNormal(zeros(d), 0.25 * I))

        draws = AbstractMCMC.sample(rng, MELDED_CONSTRAINED, sampler, n_draws, progress = false)

        # Linked parameters `phi` (Gamma) and `sigma` (Exponential) must lie in (0, Inf)
        @test all(d -> d.params[VarName{:phi}()] > 0.0, draws)
        @test all(d -> d.params[VarName{:sigma}()] > 0.0, draws)
        @test all(d -> d.params[VarName{:phi}()] == d.params[VarName{:sigma}()], draws)
    end

    @testset "Custom chain_type, discard_initial, and thinning" begin
        d = LogDensityProblems.dimension(MELDED_POE)
        sampler = AdvancedMH.RWMH(MvNormal(zeros(d), 0.25 * I))

        chain = AbstractMCMC.sample(
            rng,
            MELDED_POE,
            sampler,
            n_draws;
            chain_type = MCMCChains.Chains,
            discard_initial = 10,
            thinning = 2,
            progress = false,
        )

        @test chain isa MCMCChains.Chains
        @test :phi in names(chain, :parameters)
        @test :mu_local in names(chain, :parameters)
        @test :sigma in names(chain, :parameters)
        @test range(chain) == 11:2:109
    end
end