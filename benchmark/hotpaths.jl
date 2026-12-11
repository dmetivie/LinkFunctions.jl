# Run with: julia --project=benchmark benchmark\hotpaths.jl
# First instantiate the benchmark environment with Pkg.instantiate().
import Pkg
Pkg.activate(@__DIR__)

using BenchmarkTools
using LinkFunctions
using Printf

# These are the original formulas, retained solely as a before-fix baseline.
old_bounded_inverse(link, η) = (link.a + link.b*exp(η))/(1 + exp(η))
old_bounded_first(link, η) = exp(η)*(link.b - link.a)/(1 + exp(η))^2
old_bounded_second(link, η) = exp(η)*(exp(η) - 1)*(link.a - link.b)/(1 + exp(η))^3
old_logit_first(η) = exp(η)/(1 + exp(η))^2
old_logit_second(η) = -exp(η)*(exp(η) - 1)/(exp(η) + 1)^3
old_cloglog_inverse(η) = 1 - exp(-exp(η))
old_cloglog_first(η) = exp(η - exp(η))
old_cloglog_second(η) = -exp(η - exp(η))*(exp(η) - 1)

function compare_hotpath(name, before, after)
    println("\n=== ", name, " ===")
    println("  Values (before, after):")
    for η in (-40.0, -2.0, -1e-16, 0.7, 40.0, 710.0, 1000.0)
        @printf("    η = %9.2g: %16.8g  %16.8g\n", η, before(η), after(η))
    end
    println("  Minimum scalar timing (before, after):")
    for η in (-2.0, 0.1, 0.7, 40.0)
        input = Ref(η)
        old = minimum(@benchmark $before($input[]) seconds=0.2)
        new = minimum(@benchmark $after($input[]) seconds=0.2)
        @printf("    η = %5.1f: %8.3f ns (%d allocs), %8.3f ns (%d allocs)\n",
                η, old.time, old.allocs, new.time, new.allocs)
    end
end

function main()
    bounded = BoundedLink(-2.0, 3.0)
    logit = LogitLink()
    cloglog = CloglogLink()
    cases = (
        ("Bounded inverse", x -> old_bounded_inverse(bounded, x), x -> linkinv(bounded, x)),
        ("Bounded first inverse derivative", x -> old_bounded_first(bounded, x), x -> theta_eta(bounded, x)),
        ("Bounded second inverse derivative", x -> old_bounded_second(bounded, x), x -> theta2_eta2(bounded, x)),
        ("Logit first inverse derivative", old_logit_first, x -> theta_eta(logit, x)),
        ("Logit second inverse derivative", old_logit_second, x -> theta2_eta2(logit, x)),
        ("Cloglog inverse", old_cloglog_inverse, x -> linkinv(cloglog, x)),
        ("Cloglog first inverse derivative", old_cloglog_first, x -> theta_eta(cloglog, x)),
        ("Cloglog second inverse derivative", old_cloglog_second, x -> theta2_eta2(cloglog, x)),
    )
    println("Before-fix formulas vs current LinkFunctions; construction excluded.")
    println("Timings include numerical-stability checks and exclude compilation.")
    for (name, before, after) in cases
        compare_hotpath(name, before, after)
    end
end

main()
