using OptimalControl
using NLPModelsIpopt
using Plots
using MadNLP
using LaTeXStrings

kR = 2.1
kP = 1.6
K = 140
I = 200
kg = 0.00001
g = kg * (I^2)
tf = 15
function vP(p)
    return kP * p * I / (K + p * I)
end

plot(vP, 0, 1)

ocp = @def begin
    t ∈ [0, tf], time
    x = (c, p) ∈ R^2, state
    u ∈ R, control

    c(0) == 0.1
    p(0) == 0.8

    0 ≤ u(t) ≤ 1

    c(t) ≥ 0
    p(t) ≥ 0
    c(t) + p(t) ≤ 1

    ẋ(t) == [vP(p(t)) * (1 - c(t)) - kR * c(t) * (1 - c(t) - p(t)) + g * c(t) * p(t),
        u(t) * kR * c(t) * (1 - c(t) - p(t)) - p(t) * vP(p(t)) - g * p(t) * (1 - p(t))
    ]

    ∫(vP(p(t)) - g * p(t)) → max
end



sol1 = solve(ocp, :direct, :adnlp, :madnlp, grid_size=50, display=false)
sol2 = solve(ocp, :direct, :adnlp, :madnlp, init=sol1, grid_size=100, display=false)
sol3 = solve(ocp, :direct, :adnlp, :madnlp, init=sol2, grid_size=200, display=false)
sol4 = solve(ocp, :direct, :adnlp, :ipopt, init=sol3, grid_size=300, display=false)
sol5 = solve(ocp, :direct, :adnlp, :ipopt, init=sol4, grid_size=400, display=false)
sol6 = solve(ocp, :direct, :adnlp, :ipopt, init=sol5, grid_size=500, display=false)
sol7 = solve(ocp, :direct, :adnlp, :ipopt, init=sol6, grid_size=600, display=false)
sol8 = solve(ocp, :direct, :adnlp, :ipopt, init=sol7, grid_size=700, display=false)
sol = solve(ocp, :direct, :adnlp, :ipopt, init=sol8, grid_size=800, display=true)

plot(sol)
plt = plot(sol)            # 生成图像对象
savefig(plt, "code_julia11.png")

λ = costate(sol)           # 协变量函数 λ(t)
x = state(sol)             # 状态变量函数 x(t) = [c(t), p(t)]
u = control(sol)           # 控制变量函数 u(t)
T = time_grid(sol)         # 时间网格

# 存储 λ2≈0 时的数据
ts = Float64[]
exprdiff_vals = Float64[]

for i in eachindex(T)
    t = T[i]
    λ_val = λ(t)
    x_val = x(t)
    u_val = u(t)

    # 解包变量
    c = x_val[1]
    p = x_val[2]
    λ1 = λ_val[1]
    λ2 = λ_val[2]

    # 常数项
    A = kP * I
    B = K + p * I
    γ = g

    # 计算 dvP/dp 和 d²vP/dp²
    dvP = A * K / B^2
    d2vP = -2 * A * K * I / B^3

    # ========= expr1 =========
    term1_expr1 = -c * γ - c * kR
    term2_expr1 = (c - 1) * (c + p - 1) * d2vP
    term3_expr1 = (c - 1) * dvP
    inner_expr1 = term1_expr1 + term2_expr1 + term3_expr1
    prefactor_expr1 = c^2 * kR^2 * (c + p - 1)
    expr1 = λ1 * prefactor_expr1 * inner_expr1

    # ========= expr2 =========
    term1_expr2 = -γ
    term2_expr2 = (c + p - 1) * d2vP
    term3_expr2 = dvP
    inner_expr2 = term1_expr2 + term2_expr2 + term3_expr2
    prefactor_expr2 = c^2 * kR^2 * (c + p - 1)
    expr2 = prefactor_expr2 * inner_expr2

    # ========= 差值 =========
    expr_diff = expr1 - expr2

    # ========= 只在 λ2≈0 时存数据 =========
    if abs(λ2) < 1e-6
        push!(ts, t)
        push!(exprdiff_vals, expr_diff)
    end
end

# ========= 画图 =========
plot(ts, exprdiff_vals, lw=2, color=:blue,
     xlabel="Time (t)",
     ylabel=L"\ddot{\phi}(t)|_u",
     label="",
     framestyle=:box,
     grid=false,                # 去掉网格
     background_color=:white,   # 背景板颜色
     foreground_color=:black)   # 坐标轴和框的颜色

savefig("exprdiff_curve.png")
