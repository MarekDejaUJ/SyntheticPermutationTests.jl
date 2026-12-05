module SyntheticPermutationTests

using LinearAlgebra, Random, Statistics, Distributions, SHA

include("seed.jl")
include("weights.jl")
include("inference.jl")
include("procedure.jl")
include("subgroups.jl")
include("planning.jl")

export SPCEConfig, SPCEPrep, SPCEScores, spce, spce_prepare, spce_scores, spce_test,
       spce_subgroups, spce_power, calibrated_combined

end
