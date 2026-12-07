@testset "Dictatorial Pooling" begin
    @testset "Lower Bounds - Dictator: $d" for (d) in [-1, 0]
        @test_throws ArgumentError Dictatorial(d)
    end

    @testset "Upper Bounds" begin
        @test_throws ArgumentError MM.validate_pooling(Dictatorial(3), 2)
    end
    
    @testset "Valid construction - Dictator: $d)" for (d) in [1, 2] 
        @test MM.validate_pooling(Dictatorial(d), 2) === nothing
    end
end

@testset "Logarithmic Pooling" begin
    @testset "No weights provided" begin
        @test_throws ArgumentError LogPooling(Int[])
    end

    @testset "Invalid weights - weight=$weight" for (weight) in [-1, NaN, -Inf, Inf] 
        @test_throws ArgumentError LogPooling([weight])
        @test_throws ArgumentError LogPooling([1, weight])
    end

    @testset "Weights all 0" begin
        @test_throws ArgumentError LogPooling([0, 0])
    end
    
    @testset "Valid construction - weights = $(round.(weights; digits=3))" for (weights) in (
        [1/3, 1/3, 1/3],
        [1, 0],
        Float32[0.25, 0.75]
    )
        pool = @test_nowarn LogPooling(weights)
        @test pool.weights isa Vector{Float64}
        @test pool.weights ≈ weights
    end

    @testset "Warn if not normalised - weights = $weights" for (weights) in (
        [0.2, 0.5],
        [1, 1]
    )
        pool = @test_logs (:warn, r"sum"i) LogPooling(weights)
        @test pool.weights isa Vector{Float64}
        @test pool.weights ≈ weights
    end

    @testset "Validate Log pooling" begin
        @test_throws ArgumentError MM.validate_pooling(LogPooling([1/2, 1/2]), 3)
        @test_throws ArgumentError MM.validate_pooling(LogPooling([1/2, 1/2]), 1)
        @test MM.validate_pooling(LogPooling([1/2, 1/2]), 2) === nothing
        @test MM.validate_pooling(LogPooling([1]), 1) === nothing
    end
end
