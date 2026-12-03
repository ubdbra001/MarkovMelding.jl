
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
