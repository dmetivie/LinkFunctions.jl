# Run with: julia --project=benchmark benchmark\comparisons.jl
# First instantiate the benchmark environment with Pkg.instantiate().
import Pkg
Pkg.activate(@__DIR__)

using BenchmarkTools
using Bijectors
using ForwardDiff
using LinkFunctions
using Printf

# Bijectors supplies the transformations; ForwardDiff differentiates their inverses.
second_derivative(f, x) = ForwardDiff.derivative(t -> ForwardDiff.derivative(f, t), x)

function compare_values(label, f, g, inputs)
    println("\n  ", label)
    @printf("  %10s  %20s  %20s  %12s\n", "input", "LinkFunctions", "Bijectors", "abs. diff.")
    for x in inputs
        left, right = f(x), g(x)
        @printf("  %10.4f  %20.12g  %20.12g  %12.3g\n", x, left, right, abs(left - right))
    end
end

function compare_timings(label, f, g, x)
    # Ref prevents constant-folding the scalar input into the timed calculation.
    input = Ref(x)
    left = minimum(@benchmark $f($input[]) seconds=0.2)
    right = minimum(@benchmark $g($input[]) seconds=0.2)
    println("  ", label, " (input = ", x, ")")
    @printf("    LinkFunctions: %.3f ns, %d bytes, %d allocations\n", left.time, left.memory, left.allocs)
    @printf("    Bijectors:     %.3f ns, %d bytes, %d allocations\n", right.time, right.memory, right.allocs)
end

function compare_case(name, link, bijector, theta_values, eta_values)
    inverse_bijector = Bijectors.inverse(bijector)
    forward_link = x -> linkfun(link, x)
    inverse_link = x -> linkinv(link, x)
    inverse_derivative = x -> theta_eta(link, x)
    inverse_second_derivative = x -> theta2_eta2(link, x)
    bijector_derivative = x -> ForwardDiff.derivative(inverse_bijector, x)
    bijector_second_derivative = x -> second_derivative(inverse_bijector, x)

    println("\n=== ", name, " ===")
    compare_values("forward: theta -> eta", forward_link, bijector, theta_values)
    compare_values("inverse: eta -> theta", inverse_link, inverse_bijector, eta_values)
    compare_values("first inverse derivative: dtheta/deta", inverse_derivative, bijector_derivative, eta_values)
    compare_values("second inverse derivative: d2theta/deta2", inverse_second_derivative, bijector_second_derivative, eta_values)

    println("\n  Minimum timing and allocations (scalar input):")
    compare_timings("forward", forward_link, bijector, theta_values[2])
    compare_timings("inverse", inverse_link, inverse_bijector, eta_values[2])
    compare_timings("first inverse derivative (analytic vs ForwardDiff)", inverse_derivative, bijector_derivative, eta_values[2])
    compare_timings("second inverse derivative (analytic vs ForwardDiff)", inverse_second_derivative, bijector_second_derivative, eta_values[2])
end

function main()
    eta_values = [-2.0, 0.7, 2.0]
    cases = (
        ("LogitLink / Beta", LogitLink(), Bijectors.bijector(Bijectors.Beta()), [0.1, 0.3, 0.9]),
        ("LogLink / LogNormal", LogLink(), Bijectors.bijector(Bijectors.LogNormal()), [0.1, 2.0, 10.0]),
        ("BoundedLink / Uniform", BoundedLink(-2.0, 3.0), Bijectors.bijector(Bijectors.Uniform(-2.0, 3.0)), [-1.5, 0.3, 2.5]),
        ("LowerBoundedLink / truncated Normal", LowerBoundedLink(2.0), Bijectors.bijector(Bijectors.truncated(Bijectors.Normal(), 2.0, Inf)), [2.1, 3.0, 5.0]),
        ("UpperBoundedLink / truncated Normal", UpperBoundedLink(5.0), Bijectors.bijector(Bijectors.truncated(Bijectors.Normal(), -Inf, 5.0)), [-1.0, 3.0, 4.9]),
    )

    println("Scalar comparisons; Bijectors inverse derivatives use ForwardDiff.")
    println("Inputs are interior values; timings exclude bijector construction.")
    for (name, link, bijector, theta_values) in cases
        compare_case(name, link, bijector, theta_values, eta_values)
    end
end

main()
