using OptimalControl
using NLPModelsIpopt
using MadNLP
using Plots
using QuadGK
# ------------------ Parameters ------------------
kM   = 1.2
kR   = 1.7
K    = 0.003
Xbar = 1.0

# ------------------ OCP (min-time with mixed initial-terminal constraints) ------------------
ocp = @def begin
    tf ∈ R, variable                       # free terminal time
    t ∈ [0, tf], time                      # time domain [0, tf]
    x = (P, M, X, Rr) ∈ R^4, state         # state variables
    u = (uX, uR) ∈ R^2, control            # controls

    # Control bounds
    0 ≤ uX(t) ≤ 1
    0 ≤ uR(t) ≤ 1
    uX(t) + uR(t) ≤ 1

    # Dynamics
    ẋ(t) == [
        (kM*M(t) - kR * (P(t)/(M(t)+X(t)+Rr(t))) * Rr(t) / (K + (P(t)/(M(t)+X(t)+Rr(t))))),                # P'
        ((1 - uX(t) - uR(t)) * kR * (P(t)/(M(t)+X(t)+Rr(t))) * Rr(t) / (K + (P(t)/(M(t)+X(t)+Rr(t))))),    # M'
        (uX(t) * kR * (P(t)/(M(t)+X(t)+Rr(t))) * Rr(t) / (K + (P(t)/(M(t)+X(t)+Rr(t))))),                  # X'
        (uR(t) * kR * (P(t)/(M(t)+X(t)+Rr(t))) * Rr(t) / (K + (P(t)/(M(t)+X(t)+Rr(t)))))                   # R'
    ]

    # State bounds (for numerical stability)
    P(t) ≥ 0
    M(t) ≥ 0
    X(t) ≥ 0
    Rr(t) ≥ 0

    # Mass constraint
    X(t) + M(t) + Rr(t) ≤ 10

    # Terminal constraint
    X(tf) ≥ Xbar
    X(0) ≥ Xbar/2

    # Mixed initial-terminal constraints
    P(0) - P(tf)/2 == 0
    M(0) - M(tf)/2 == 0
    X(0) - X(tf)/2 == 0
    Rr(0) - Rr(tf)/2 == 0

    # Objective: minimize terminal time
    tf → min
end

# ------------------ Solve with mesh refinement ------------------
sol1 = solve(ocp; grid_size=50, display=false)
sol2 = solve(ocp; grid_size=100, init=sol1, display=false)
sol3 = solve(ocp; grid_size=200, init=sol2, display=false)
sol4 = solve(ocp; grid_size=300, init=sol3, display=false)
sol  = solve(ocp; grid_size=400, init=sol4, display=true)

# ------------------ Extract solution ------------------
x  = state(sol)
u  = control(sol)
Tg = time_grid(sol)

Tvals  = collect(Tg)
Pvals  = [x(t)[1] for t in Tvals]
Mvals  = [x(t)[2] for t in Tvals]
Xvals  = [x(t)[3] for t in Tvals]
Rvals  = [x(t)[4] for t in Tvals]
uXvals = [u(t)[1] for t in Tvals]
uRvals = [u(t)[2] for t in Tvals]

Tstar  = Tvals[end]                # optimal final time
Bmean, _ = quadgk(t -> (x(t)[2] + x(t)[3] + x(t)[4]), 0, Tstar)
Bmean /= Tstar

@info "T* = $Tstar    X(tf) = $(Xvals[end])  Mean biovolume = $Bmean "
# ------------------ Visualization ------------------
default(legend=false, lw=1.6, grid=false, framestyle=:box)

plt = plot(layout = @layout([a b; c d; e f]), size=(1000,900))

plot!(plt[1], Tvals, Pvals, xlabel="t", ylabel="P(t)")
plot!(plt[2], Tvals, Mvals, xlabel="t", ylabel="M(t)")
plot!(plt[3], Tvals, Xvals, xlabel="t", ylabel="X(t)")
plot!(plt[4], Tvals, Rvals, xlabel="t", ylabel="R(t)")
plot!(plt[5], Tvals, uXvals, xlabel="t", ylabel="uX(t)")
plot!(plt[6], Tvals, uRvals, xlabel="t", ylabel="uR(t)")

display(plt)
savefig(plt, "min_time_tf.png")