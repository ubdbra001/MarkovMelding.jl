using Distributions
using AbstractPPL: VarName


@testset "Dictatorial Bounds" begin
    @testset "Lower Bounds - Dictator: $d" for (d) in [-1, 0]
        @test_throws ArgumentError Dictatorial(d)
    end
    @testset "Upper Bounds" begin
        @test_throws ArgumentError MM.validate_pooling(Dictatorial(3), 2)
    end

    @test MM.validate_pooling(Dictatorial(1), 2) === nothing
    @test MM.validate_pooling(Dictatorial(2), 2) === nothing
end

