using OptimalControl
using NLPModelsIpopt
using Plots
using MadNLP
using LaTeXStrings
# ---------------- 参数 ----------------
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

# ---------------- OCP 定义 ----------------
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
              u(t) * kR * c(t) * (1 - c(t) - p(t)) - p(t) * vP(p(t)) - g * p(t) * (1 - p(t))]

    ∫(vP(p(t)) - g * p(t)) → max
end

# ---------------- 求解 ----------------
sol1 = solve(ocp, :direct, :adnlp, :madnlp, grid_size=50, display=false)
sol2 = solve(ocp, :direct, :adnlp, :madnlp, init=sol1, grid_size=100, display=false)
sol3 = solve(ocp, :direct, :adnlp, :madnlp, init=sol2, grid_size=200, display=false)
sol4 = solve(ocp, :direct, :adnlp, :ipopt, init=sol3, grid_size=300, display=false)
sol5 = solve(ocp, :direct, :adnlp, :ipopt, init=sol4, grid_size=400, display=false)
sol6 = solve(ocp, :direct, :adnlp, :ipopt, init=sol5, grid_size=500, display=false)
sol7 = solve(ocp, :direct, :adnlp, :ipopt, init=sol6, grid_size=600, display=false)
sol8 = solve(ocp, :direct, :adnlp, :ipopt, init=sol7, grid_size=700, display=false)
sol  = solve(ocp, :direct, :adnlp, :ipopt, init=sol8, grid_size=800, display=true)

# ---------------- 提取解 ----------------
λ = costate(sol)   # 协变量函数
x = state(sol)     # 状态变量函数
u = control(sol)   # 控制变量函数
T = time_grid(sol) # 时间网格

# ---------------- 计算 expr1 - expr2 ----------------
expr_diff_vals = Float64[]
time_vals = Float64[]

for i in eachindex(T)
    t = T[i]
    λ_val = λ(t)
    x_val = x(t)

    # 解包变量
    c = x_val[1]
    p = x_val[2]
    λ1 = λ_val[1]

    # 常数项
    A = kP * I
    B = K + p * I
    γ = g

    # 导数
    dvP = A * K / B^2
    d2vP = -2 * A * K * I / B^3

    # expr1
    term1_expr1 = -c * γ - c * kR
    term2_expr1 = (c - 1) * (c + p - 1) * d2vP
    term3_expr1 = (c - 1) * dvP
    inner_expr1 = term1_expr1 + term2_expr1 + term3_expr1
    prefactor_expr1 = c^2 * kR^2 * (c + p - 1)
    expr1 = λ1 * prefactor_expr1 * inner_expr1

    # expr2
    term1_expr2 = -γ
    term2_expr2 = (c + p - 1) * d2vP
    term3_expr2 = dvP
    inner_expr2 = term1_expr2 + term2_expr2 + term3_expr2
    prefactor_expr2 = c^2 * kR^2 * (c + p - 1)
    expr2 = prefactor_expr2 * inner_expr2

    # 差值
    expr_diff = expr1 - expr2

    # 存储
    push!(time_vals, t)
    push!(expr_diff_vals, expr_diff)

    # 打印
    println("t = $(round(t, digits=2)) │ λ = $(round.(λ_val, digits=4)) │ c = $(round(c, digits=4)) │ p = $(round(p, digits=4)) │ u = $(round(u(t), digits=4))")
    println("    expr1 = $(round(expr1, digits=6))")
    println("    expr2 = $(round(expr2, digits=6))")
    println("    expr1 - expr2 = $(round(expr_diff, digits=6))")
end

# ---------------- 绘图 ----------------
plt2 = plot(time_vals, expr_diff_vals,
     lw=2, color=:blue,
     xlabel="Time (t)",
     ylabel=L"\ddot{\phi}(t)|_u",
     label="",
     framestyle=:box,
     grid=false,
     background_color=:white,
     foreground_color=:black,
     xguidefont=(12, :normal),   # 横轴正常
     yguidefont=(14, :bold))     # 纵轴加粗

savefig(plt2, "expr_diff_plot.png")

