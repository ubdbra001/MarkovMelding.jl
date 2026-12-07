using LogDensityProblems
using Bijectors
using AdvancedMH
using AbstractMCMC
using Random
using LinearAlgebra
using MCMCChains

# 1. Unconstrained (-Inf, Inf) 2-model meld
#    M_NORM_1(phi ~ Normal) + M_MULTI_PARAM(theta ~ Normal, mu_local ~ Normal, sigma ~ Exponential)
#    Global theta (dim = 3): [phi/theta, mu_local, sigma]
const MELDED_POE = meld([M_NORM_1, M_MULTI_PARAM], [:phi, :theta], ProductOfExperts())

# 2. Unconstrained (-Inf, Inf) 3-model melds
#    M_NORM_1(phi ~ Normal) + M_NORM_2(theta ~ Normal, ...) + M_MULTI_PARAM(theta ~ Normal, mu_local ~ Normal, sigma ~ Exponential)
#    Global theta (dim = 4): [phi/theta, ...local params...]
const MELDED_DICT_1   = meld([M_NORM_1, M_NORM_2, M_MULTI_PARAM], [:phi, :theta, :theta], Dictatorial(1))
const MELDED_DICT_2   = meld([M_NORM_1, M_NORM_2, M_MULTI_PARAM], [:phi, :theta, :theta], Dictatorial(2))
const MELDED_LOG_POOL = meld([M_NORM_1, M_NORM_2, M_MULTI_PARAM], [:phi, :theta, :theta], LogPooling([0.2, 0.3, 0.5]))

# 3. Constrained (0, Inf) 2-model melds with non-first link placement
#    M_GAMMA(phi ~ Gamma(2, 1)) + M_MULTI_PARAM(theta ~ Normal, mu_local ~ Normal, sigma ~ Exponential(1.0))
#    Global theta (dim = 3): [log(phi/sigma), theta, mu_local]
const MELDED_CONSTRAINED_POE      = meld([M_GAMMA, M_MULTI_PARAM], [:phi, :sigma], ProductOfExperts())
const MELDED_CONSTRAINED_LOG_POOL = meld([M_GAMMA, M_MULTI_PARAM], [:phi, :sigma], LogPooling([0.3, 0.7]))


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

        @testset "MeldedModel convenience overload - $type" for (type, melded) in [
            ("Constrained", MELDED_POE),
            ("Unconstrained", MELDED_CONSTRAINED_POE)
        ]
            theta = collect(1.0:Float64(melded.param_map.dimension))
            expected = MM.extract_submodel_params(melded.param_map, theta)

            actual = MM.extract_submodel_params(melded, theta)
            @test actual == expected
            @test typeof(actual) === typeof(expected)
        end

        @testset "Param extraction bounds tests" begin
            short_theta = ones(MELDED_POE.param_map.dimension - 1)
            @test_throws BoundsError MM.extract_submodel_params(MELDED_POE, short_theta)
            @test_throws BoundsError MM.extract_submodel_params(MELDED_POE, Float64[])
        end
    end

    @testset "Adjust prior logdensity tests" begin
        constrained = (
            priors = (Gamma(2.0, 1.0), Exponential(1.0), Beta(2.0, 5.0)),
            phi = 0.6
        )

        unconstrained = (
            priors = (Normal(0.0, 1.0), Logistic(2.0, 1.0), Normal(0.0, 2.0)),
            phi = 0.75
        )

        discrete = (
            priors = (Poisson(3.0), Binomial(10, 0.4)),
            phi = 4
        )

        @testset "ProductOfExperts - $name" for (name, priors, phi) in [
                ("unconstrained", unconstrained...),
                ("constrained", constrained...),
                ("empty", (), 0.0),
                ("outside prior support", constrained.priors, -1.0)
            ]
            
            poe = ProductOfExperts()
            @test MM.adjust_prior_logdensity(poe, priors, phi) === 0.0
        end

        @testset "Dictatorial" begin
            
            expected_1 = -(
                Distributions.logpdf(unconstrained.priors[2], unconstrained.phi) +
                Distributions.logpdf(unconstrained.priors[3], unconstrained.phi)
            )

            expected_2 = -(
                Distributions.logpdf(unconstrained.priors[1], unconstrained.phi) +
                Distributions.logpdf(unconstrained.priors[3], unconstrained.phi)
            )

            expected_3 = -(
                Distributions.logpdf(unconstrained.priors[1], unconstrained.phi) +
                Distributions.logpdf(unconstrained.priors[2], unconstrained.phi)
            )

            # Unconstrained Priors
            @testset "Unconstrained Priors - Dictator $dict_idx" for (dict_idx, expected) in [
                (1, expected_1),
                (2, expected_2),
                (3, expected_3),

            ]
                @test (@inferred MM.adjust_prior_logdensity(
                    Dictatorial(dict_idx), unconstrained.priors, unconstrained.phi
                )) ≈ expected

            end

            @testset "Constrained priors" begin               
                expected_con = -(
                    Distributions.logpdf(constrained.priors[2], constrained.phi) +
                    Distributions.logpdf(constrained.priors[3], constrained.phi)
                )
                @test (@inferred MM.adjust_prior_logdensity(
                    Dictatorial(1), constrained.priors, constrained.phi
                )) ≈ expected_con
            end
        end

        @testset "LogPooling" begin
            @testset "Unconstrained priors - $type weights" for (type, weights) in [
                ("normalised", [0.2, 0.3, 0.5])
                ("unnormalised", [0.4, 0.6, 1.2])

            ]
                pooling = if type == "normalised"
                    LogPooling(weights)
                else
                    @test_logs (:warn, r"sum"i) LogPooling(weights)
                end

                expected_norm = sum(
                    (w - 1.0) * Distributions.logpdf(p, unconstrained.phi)
                    for (w, p) in zip(weights, unconstrained.priors)
                )
                @test (@inferred MM.adjust_prior_logdensity(
                    pooling, unconstrained.priors, unconstrained.phi
                )) ≈ expected_norm
            end

            @testset "Constrained priors" begin
                weights = [0.2, 0.5, 0.3]
                expected_con = sum(
                    (w - 1.0) * Distributions.logpdf(p, constrained.phi)
                    for (w, p) in zip(weights, constrained.priors)
                )
                @test MM.adjust_prior_logdensity(
                    LogPooling(weights), constrained.priors, constrained.phi
                ) ≈ expected_con
            end

            @testset "Discrete priors" begin
                w_disc = [0.25, 0.75]
                expected_disc = sum(
                    (w - 1.0) * Distributions.logpdf(p, discrete.phi)
                    for (w, p) in zip(w_disc, discrete.priors)
                )
                @test (@inferred MM.adjust_prior_logdensity(
                    LogPooling(w_disc), discrete.priors, discrete.phi
                )) ≈ expected_disc
            end

            @testset "Out-of-support guard" begin
                # w == 1.0 skips logpdf(-1.0) == -Inf to avoid 0.0 * -Inf = NaN
                pooling = @test_logs (:warn, r"do not sum to 1\.0") LogPooling([1.0, 0.5, 1.0])
                adj_out = MM.adjust_prior_logdensity(pooling, constrained.priors, -1.0)
                @test !isnan(adj_out)
                @test adj_out == Inf
            end
        end
        
        @testset "Cross-pooling identities" begin

            @testset "Single-prior tuple always yields 0.0 adjustment - $type" for (type, pooling) in [
                ("ProductOfExperts", ProductOfExperts()),
                ("Dictatorial", Dictatorial(1)),
                ("LogPooling", LogPooling([1.0])),
            ]
                single_prior = (Normal(0.0, 1.0),)
                @test MM.adjust_prior_logdensity(pooling, single_prior, unconstrained.phi) == 0.0
            end

            @testset "All-ones LogPooling matches ProductOfExperts" begin
                # In support
                lp_ones_unc = @test_logs (:warn, r"do not sum to 1\.0") LogPooling(
                    ones(length(unconstrained.priors))
                )
                @test MM.adjust_prior_logdensity(
                    lp_ones_unc, unconstrained.priors, unconstrained.phi
                ) == MM.adjust_prior_logdensity(ProductOfExperts(), unconstrained.priors, unconstrained.phi)
                
                # Out of support
                lp_ones_con = @test_logs (:warn, r"do not sum to 1\.0") LogPooling(
                    ones(length(constrained.priors))
                )
                @test MM.adjust_prior_logdensity(
                    lp_ones_con, constrained.priors, -1.0
                ) == MM.adjust_prior_logdensity(ProductOfExperts(), constrained.priors, -1.0)
            end

            @testset "One-hot weighted LogPooling matches Dictatorial($k)" for k in eachindex(unconstrained.priors)
                one_hot = [i == k ? 1.0 : 0.0 for i in eachindex(unconstrained.priors)]
                @test MM.adjust_prior_logdensity(
                    LogPooling(one_hot), unconstrained.priors, unconstrained.phi
                ) ≈ MM.adjust_prior_logdensity(Dictatorial(k), unconstrained.priors, unconstrained.phi)
            end
        end
    end
end

@testset "LogDensityProblems interface & logdensity" begin

    @testset "Interface traits" begin
        for melded in (
            MELDED_POE,
            MELDED_DICT_1,
            MELDED_DICT_2,
            MELDED_CONSTRAINED_POE,
            MELDED_LOG_POOL,
            MELDED_CONSTRAINED_LOG_POOL,
        )
            @test LogDensityProblems.dimension(melded) == melded.param_map.dimension
            @test LogDensityProblems.capabilities(typeof(melded)) ==
                  LogDensityProblems.LogDensityOrder{0}()
        end
    end

    @testset "Product of Experts" begin
        
        @testset "Unconstrained (zero log-Jacobian)" begin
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

        @testset "Constrained (non-zero log-Jacobian & non-first link)" begin
            # Tests that -(M - 1) * logjac is subtracted AND that sigma at index 3 of M_MULTI_PARAM
            # receives the transformed link value properly inside submodel logdensity
            theta = [0.2, 0.8, -0.5]
            phi_val, logjac = Bijectors.with_logabsdet_jacobian(
                MELDED_CONSTRAINED_POE.link.inv_b, theta[1]
            )
            @test logjac != 0.0
    
            s1, s2 = MM.extract_submodel_params(MELDED_CONSTRAINED_POE, theta)
            expected_lp =
                LogDensityProblems.logdensity(MELDED_CONSTRAINED_POE.submodels[1], s1) +
                LogDensityProblems.logdensity(MELDED_CONSTRAINED_POE.submodels[2], s2) -
                logjac
    
            actual_lp = LogDensityProblems.logdensity(MELDED_CONSTRAINED_POE, theta)
            @test actual_lp ≈ expected_lp
        end
    end

    @testset "Dictatorial" begin
        theta = [0.6, -0.4, 0.2, 1.1]

        @testset "Non-dictator prior cancellation (Dictatorial($dict_idx))" for (dict_idx, melded) in [
            (1, MELDED_DICT_1),
            (2, MELDED_DICT_2),
        ]
            phi_val, logjac = Bijectors.with_logabsdet_jacobian(
                melded.link.inv_b, theta[1]
            )
            sub_thetas = MM.extract_submodel_params(melded, theta)
            priors = melded.link.priors

            submodel_lp = sum(LogDensityProblems.logdensity.(melded.submodels, sub_thetas))
            base_lp = submodel_lp - 2 * logjac
            
            dropped_priors_lp = sum(
                Distributions.logpdf(priors[i], phi_val)
                for i in eachindex(priors) if i != dict_idx
            )

            expected_dict = base_lp - dropped_priors_lp
            @test LogDensityProblems.logdensity(melded, theta) ≈ expected_dict
        end

        @testset "Switching dictator shifts logdensity by log-prior difference" begin
            phi_val, _ = Bijectors.with_logabsdet_jacobian(
                MELDED_DICT_1.link.inv_b, theta[1]
            )
            
            diff =
                LogDensityProblems.logdensity(MELDED_DICT_1, theta) -
                LogDensityProblems.logdensity(MELDED_DICT_2, theta)
            expected_diff =
                Distributions.logpdf(MELDED_DICT_1.link.priors[1], phi_val) -
                Distributions.logpdf(MELDED_DICT_1.link.priors[2], phi_val)
            @test diff ≈ expected_diff
        end

    end

    @testset "LogPooling" begin
        @testset "Unconstrained (normalized & unnormalized)" begin
            theta = [0.6, -0.4, 0.2, 1.1]
            phi_val, logjac = Bijectors.with_logabsdet_jacobian(
                MELDED_LOG_POOL.link.inv_b, theta[1]
            )
            sub_thetas = MM.extract_submodel_params(MELDED_LOG_POOL, theta)
            base_lp =
                sum(LogDensityProblems.logdensity.(MELDED_LOG_POOL.submodels, sub_thetas)) -
                2 * logjac

            expected_lp = base_lp + sum(
                (w - 1.0) * Distributions.logpdf(p, phi_val)
                for (w, p) in zip(MELDED_LOG_POOL.pooling.weights, MELDED_LOG_POOL.link.priors)
            )
            @test LogDensityProblems.logdensity(MELDED_LOG_POOL, theta) ≈ expected_lp
        end

        @testset "Constrained (non-zero log-Jacobian & non-first link)" begin
            theta = [0.2, 0.8, -0.5]
            phi_val, logjac = Bijectors.with_logabsdet_jacobian(
                MELDED_CONSTRAINED_LOG_POOL.link.inv_b, theta[1]
            )
            @test logjac != 0.0

            s1, s2 = MM.extract_submodel_params(MELDED_CONSTRAINED_LOG_POOL, theta)
            expected_lp =
                LogDensityProblems.logdensity(MELDED_CONSTRAINED_LOG_POOL.submodels[1], s1) +
                LogDensityProblems.logdensity(MELDED_CONSTRAINED_LOG_POOL.submodels[2], s2) -
                logjac +
                sum(
                    (w - 1.0) * Distributions.logpdf(p, phi_val)
                    for (w, p) in zip(
                        MELDED_CONSTRAINED_LOG_POOL.pooling.weights,
                        MELDED_CONSTRAINED_LOG_POOL.link.priors,
                    )
                )
            @test LogDensityProblems.logdensity(MELDED_CONSTRAINED_LOG_POOL, theta) ≈ expected_lp
        end

        @testset "Out-of-support boundary (w == 1.0 avoids NaN)" begin
            pooling = @test_logs (:warn, r"do not sum to 1\.0") LogPooling([1.0, 0.5])
            melded_boundary = meld([M_GAMMA, M_MULTI_PARAM], [:phi, :sigma], pooling)
            lp = LogDensityProblems.logdensity(melded_boundary, [-1000.0, 0.8, -0.5])
            @test lp == -Inf
            @test !isnan(lp)
        end
    end

    @testset "Cross-pooling identities" begin
        @testset "All-ones LogPooling matches ProductOfExperts" begin
            pooling = @test_logs (:warn, r"do not sum to 1\.0") LogPooling(ones(2))

            # Unconstrained link (zero log-Jacobian)
            theta_unc = [0.4, -1.2, 0.3]
            melded_log_poe = meld([M_NORM_1, M_MULTI_PARAM], [:phi, :theta], pooling)
            @test LogDensityProblems.logdensity(melded_log_poe, theta_unc) ≈
                  LogDensityProblems.logdensity(MELDED_POE, theta_unc)

            # Constrained link (non-zero log-Jacobian & non-first link)
            theta_con = [0.2, 0.8, -0.5]
            melded_log_con = meld([M_GAMMA, M_MULTI_PARAM], [:phi, :sigma], pooling)
            @test LogDensityProblems.logdensity(melded_log_con, theta_con) ≈
                  LogDensityProblems.logdensity(MELDED_CONSTRAINED_POE, theta_con)
        end

        @testset "One-hot LogPooling matches Dictatorial($k)" for (k, melded_dict) in [
            (1, MELDED_DICT_1),
            (2, MELDED_DICT_2)
        ]
            theta = [0.6, -0.4, 0.2, 1.1]
            one_hot = [i == k ? 1.0 : 0.0 for i in 1:3]
            melded_log_dict = meld(
                [M_NORM_1, M_NORM_2, M_MULTI_PARAM],
                [:phi, :theta, :theta],
                LogPooling(one_hot),
            )
            @test LogDensityProblems.logdensity(melded_log_dict, theta) ≈
                LogDensityProblems.logdensity(melded_dict, theta)
        end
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
        d = LogDensityProblems.dimension(MELDED_CONSTRAINED_POE)
        sampler = AdvancedMH.RWMH(MvNormal(zeros(d), 0.25 * I))

        draws = AbstractMCMC.sample(rng, MELDED_CONSTRAINED_POE, sampler, n_draws, progress = false)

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

    @testset "Analytical recovery (Conjugate Normal-Normal)" begin
        priors = (
            (mu0 = -1.5, sigma0 = 0.5),
            (mu0 =  2.5, sigma0 = 2.0),
        )
        prior_precs = [1.0 / p.sigma0^2 for p in priors]
        link_vars = fill(:phi, length(priors))

        n_samples = 3000
        discard_initial = 500

        function sample_phi(rng, melded, proposal_var)
            sampler = AdvancedMH.RWMH(MvNormal(zeros(1), proposal_var * I))
            draws = AbstractMCMC.sample(
                rng, melded, sampler, n_samples; discard_initial, progress = false
            )
            return [d.params[VarName{:phi}()] for d in draws]
        end

        @testset "With data (Posterior recovery)" begin
            submodel_def = @bugs begin
                phi ~ Normal(mu0, sigma0)
                for i in 1:N
                    y[i] ~ Normal(phi, 1.0)
                end
            end

            phi_true = 1.5
            n_obs = 20
            atol = 0.04   # ≈ 6.5 × MCSE for n_obs = 20, n_samples = 3000

            dgp_rng = MersenneTwister(301)
            datasets = [rand(dgp_rng, Normal(phi_true, 1.0), n_obs) for _ in priors]
            data_sum = sum(sum, datasets)
            lik_prec = length(priors) * n_obs

            submodels = [
                compile(submodel_def, (; p.mu0, p.sigma0, N = n_obs, y))
                for (p, y) in zip(priors, datasets)
            ]

            @testset "Product of Experts" begin
                post_var = 1.0 / (sum(prior_precs) + lik_prec)
                post_std = sqrt(post_var)
                post_mean = post_var * (
                    sum(p.mu0 * tau for (p, tau) in zip(priors, prior_precs)) + data_sum
                )

                melded = meld(submodels, link_vars, ProductOfExperts())
                phi_samples = sample_phi(MersenneTwister(401), melded, 0.1)

                @test isapprox(mean(phi_samples), post_mean; atol)
                @test isapprox(std(phi_samples), post_std; atol)
                @test isapprox(mean(phi_samples), phi_true; atol = 3 * post_std)
            end

            @testset "Dictatorial prior $dict_idx: mu = $(p.mu0), sigma = $(p.sigma0)" for (dict_idx, p) in enumerate(priors)
                prior_prec = prior_precs[dict_idx]
                post_var = 1.0 / (prior_prec + lik_prec)
                post_std = sqrt(post_var)
                post_mean = post_var * (p.mu0 * prior_prec + data_sum)

                melded = meld(submodels, link_vars, Dictatorial(dict_idx))
                phi_samples = sample_phi(MersenneTwister(410 + dict_idx), melded, 0.1)

                @test isapprox(mean(phi_samples), post_mean; atol)
                @test isapprox(std(phi_samples), post_std; atol)
                @test isapprox(mean(phi_samples), phi_true; atol = 3 * post_std)
            end
        end

        @testset "Without data (Pooled prior recovery)" begin
            prior_def = @bugs begin
                phi ~ Normal(mu0, sigma0)
            end

            submodels = [
                compile(prior_def, (; p.mu0, p.sigma0))
                for p in priors
            ]

            @testset "Product of Experts" begin
                pool_var = 1.0 / sum(prior_precs)
                pool_std = sqrt(pool_var)
                pool_mean = pool_var * sum(p.mu0 * tau for (p, tau) in zip(priors, prior_precs))
                atol = 0.25 * pool_std   # ≈ 6.5 × MCSE for n_samples = 3000

                melded = meld(submodels, link_vars, ProductOfExperts())
                phi_samples = sample_phi(MersenneTwister(501), melded, pool_std)

                @test isapprox(mean(phi_samples), pool_mean; atol)
                @test isapprox(std(phi_samples), pool_std; atol)
            end

            @testset "Dictatorial prior $dict_idx: mu = $(p.mu0), sigma = $(p.sigma0)" for (dict_idx, p) in enumerate(priors)
                pool_mean = p.mu0
                pool_std = p.sigma0
                atol = 0.25 * pool_std

                melded = meld(submodels, link_vars, Dictatorial(dict_idx))
                phi_samples = sample_phi(MersenneTwister(510 + dict_idx), melded, pool_std)

                @test isapprox(mean(phi_samples), pool_mean; atol)
                @test isapprox(std(phi_samples), pool_std; atol)
            end
        end
    end
end