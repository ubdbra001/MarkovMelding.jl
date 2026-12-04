using Documenter

makedocs(
    sitename = "MarkovMelding.jl",
    pages = [
        "Home" => "index.md",
    ],
)

deploydocs(
    repo = "github.com/ubdbra001/MarkovMelding.jl.git",
    push_preview = true,
)