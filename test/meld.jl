using Distributions
using JuliaBUGS: BUGSModel
using AbstractPPL: VarName

@testset "Link Prior Validation" begin

    @testset "Valid priors" begin
        @test MM.validate_link_priors([Normal(0, 1), Normal(2, 5)]) === nothing
        @test MM.validate_link_priors([Gamma(2, 1), Exponential(1.0)]) === nothing
        @test MM.validate_link_priors([Poisson(1), Poisson(3)]) === nothing
        @test MM.validate_link_priors([Normal(0, 1)]) === nothing
    end

    @testset "Invalid priors: ($d1, $d2)" for (d1, d2) in [
        (Normal(0, 1), Poisson(3)),  # Continuous vs. Discrete mismatch
        (Normal(0, 1), Gamma(2, 1)),  # Constrained vs. Unconstrained support mismatch
        (Beta(1, 1), Gamma(2, 1)),  # Constrained vs. Unconstrained support mismatch
        (Beta(1, 1), Uniform(0, 2)),  # Continuous Bounds mismatch 
        (Bernoulli(0.5), Poisson(3)) # Discrete bounds mismatch
    ] 
        @test_throws ArgumentError MM.validate_link_priors([d1, d2])
    end

    @testset "Type stability" begin
        varnames = map(s -> VarName{s}(), [:phi_1, :phi_2])
        link = @inferred MM.SharedLink(varnames, [Gamma(2, 1), Gamma(1, 2)], exp)
        @test link.inv_b === exp
    end
end

@testset "Extracting Priors" begin
    @testset "Extract priors" begin
        @test MM.extract_prior(M_NORM_1, VarName{:phi}()) == Normal(0,1)

        varnames = map(s -> VarName{s}(), [:phi, :theta])
        @test MM.extract_prior.([M_NORM_1, M_NORM_2], varnames) == [Normal(0,1), Logistic(2,1)]
    end

    @testset "Prior not found" begin
        @test_throws KeyError MM.extract_prior(M_NORM_1, VarName{:zeta}())
    end
end

@testset "Link parameters validation" begin

   @testset "Valid link parameters provided" begin
        @test MM.validate_link_parameter(M_NORM_1, VarName{:phi}()) === nothing
    end

    @testset "Invalid link parameters provided" begin
        @test_throws "ArgumentError: Link parameter `nonexistent` not found in submodel." MM.validate_link_parameter(M_NORM_1, VarName{:nonexistent}())

        @test_throws "ArgumentError: Deterministic link parameters are not currently supported" MM.validate_link_parameter(M_INVALID_NODES, VarName{:phi_det}())

        @test_throws "ArgumentError: Link parameter `phi_obs` cannot be observed data." MM.validate_link_parameter(M_INVALID_NODES, VarName{:phi_obs}())

        @test_throws "ArgumentError: Link parameter `phi_hier` cannot have parent nodes in the submodel graph." MM.validate_link_parameter(M_INVALID_NODES, VarName{:phi_hier}())
    end
end


@testset "Melding Validation" begin
    @testset "No submodels" begin
        @test_throws ArgumentError meld(BUGSModel[], Symbol[], ProductOfExperts())
    end

    @testset "Submodel-Link length mismatch" begin
        @test_throws ArgumentError meld([M_NORM_1, M_NORM_2], [:phi], ProductOfExperts())
    end

    @testset "Valid melding with PoE" begin
        mm = meld([M_NORM_1, M_NORM_2], [:phi, :theta], ProductOfExperts())
        @test mm isa MeldedModel
        @test length(mm.submodels) == 2
        @test mm.link.names == [VarName{:phi}(), VarName{:theta}()]
        @test mm.param_map.dimension == 1
    end

    @testset "Valid melding with Dictatorial" begin
        mm = meld([M_NORM_1, M_NORM_2], [:phi, :theta], Dictatorial(1))
        @test mm isa MeldedModel
        @test mm.pooling == Dictatorial(1)
    end
    
    @testset "Valid melding with multi param model" begin
        mm = meld([M_NORM_1, M_MULTI_PARAM], [:phi, :theta], ProductOfExperts())
        @test mm isa MeldedModel
        @test length(mm.submodels) == 2
        @test mm.param_map.dimension == 3

        @testset "Correct parameter mapping - submodel $idx" for (idx, map) in [
            (1, [1]),
            (2, [2, 3, 1])
        ]
            @test mm.param_map.indices[idx] == map
        end
    end

    @testset "Mismatched supports rejected" begin
        @test_throws ArgumentError meld([M_NORM_1, M_GAMMA], [:phi, :phi], ProductOfExperts())
    end

    @testset "Invalid link node rejected - $bad_link" for (bad_link) in [:phi_hier, :phi_det, :phi_obs, :missing_var]
        @test_throws ArgumentError meld([M_NORM_1, M_INVALID_NODES], [:phi, bad_link], ProductOfExperts())
    end

end
