using Test
using JuliaBUGS
using Distributions
using AbstractPPL: VarName

using MarkovMelding
import MarkovMelding as MM

include("fixtures.jl")

@testset "MarkovMelding.jl" begin

    @testset "Types tests" begin
        include("types.jl")
    end

    @testset "Validation and Melding tests" begin
        include("meld.jl")
    end
  
    @testset "Inference tests" begin
        include("inference.jl")
    end

end
