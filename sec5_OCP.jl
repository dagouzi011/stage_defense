# =======================
# OptimalControl.jl 例子：带抑制项的(c, p, u)最优控制
# 依赖：OptimalControl, NLPModelsIpopt, MadNLP, Plots, Measures
# 保存为 run_ocp.jl 后直接 julia run_ocp.jl 运行
# =======================
using OptimalControl
using NLPModelsIpopt
using MadNLP
using Plots
using Measures

# ---------- 参数 ----------
kR = 2.1
kP = 1.6
K  = 140.0
I  = 200.0
kg = 1.0e-5
g  = kg * (I^2)
tf = 15.0

# vP 函数
vP(p) = kP * p * I / (K + p * I)

# 先看 vP:[0,1] 的形状
plot(vP, 0, 1, xlabel="p", ylabel="vP(p)", lw=2, framestyle=:box)
savefig("vP_curve.png")

# ---------- 定义最优控制问题 ----------
ocp = @def begin
    t ∈ [0, tf], time
    x = (c, p) ∈ R^2, state
    u ∈ R, control

    # 初值
    c(0) == 0.4
    p(0) == 0.4

    # 约束
    0 ≤ u(t) ≤ 1
    c(t) ≥ 0
    p(t) ≥ 0
    c(t) + p(t) ≤ 1

    # 动力学
    ẋ(t) == [
        vP(p(t)) * (1 - c(t)) - kR * c(t) * (1 - c(t) - p(t)) + g * c(t) * p(t),
        u(t) * kR * c(t) * (1 - c(t) - p(t)) - p(t) * vP(p(t)) - g * p(t) * (1 - p(t))
    ]

    # 目标： ∫(vP(p) - g p) → 最大
    ∫(vP(p(t)) - g * p(t)) → max
end

# ---------- 递进网格求解 ----------
println("Solving with progressive refinement...")
sol1 = solve(ocp, :direct, :adnlp, :madnlp; disc_method=:gauss_legendre_2, grid_size=50,  display=false)
sol2 = solve(ocp, :direct, :adnlp, :madnlp; disc_method=:gauss_legendre_2, init=sol1, grid_size=100, display=false)
sol3 = solve(ocp, :direct, :adnlp, :madnlp; disc_method=:gauss_legendre_2, init=sol2, grid_size=200, display=false)

# 切换到 Ipopt 做更细网格
sol4 = solve(ocp, :direct, :adnlp, :ipopt;   disc_method=:gauss_legendre_2, init=sol3, grid_size=300, display=false)
sol5 = solve(ocp, :direct, :adnlp, :ipopt;   disc_method=:gauss_legendre_2, init=sol4, grid_size=400, display=false)
sol6 = solve(ocp, :direct, :adnlp, :ipopt;   disc_method=:gauss_legendre_2, init=sol5, grid_size=500, display=false)
sol7 = solve(ocp, :direct, :adnlp, :ipopt;   disc_method=:gauss_legendre_2, init=sol6, grid_size=600, display=false)
sol8 = solve(ocp, :direct, :adnlp, :ipopt;   disc_method=:gauss_legendre_2, init=sol7, grid_size=700, display=false)
sol  = solve(ocp, :direct, :adnlp, :ipopt;   disc_method=:gauss_legendre_2, init=sol8, grid_size=800, display=true)

# 一图看所有状态/控制（默认绘制器）
plt_all = plot(sol; seriescolor=[:blue], linewidth=1)
savefig(plt_all, "solution_overview.png")

# ---------- 提取轨迹 ----------
λ = costate(sol)    # 协变量函数 λ(t) = [λ1, λ2]
x = state(sol)      # 状态函数 x(t) = [c, p]
u = control(sol)    # 控制 u(t)
T = time_grid(sol)  # 时间网格

T_vals  = T
c_vals  = [x(t)[1] for t in T]
p_vals  = [x(t)[2] for t in T]
λ1_vals = [λ(t)[1] for t in T]
λ2_vals = [λ(t)[2] for t in T]
u_vals  = [u(t)    for t in T]

# ---------- 打印时序数据 ----------
println("t, λ, c, p, u (rounded):")
for t in T_vals
    λv = λ(t); xv = x(t); uv = u(t)
    println("t=$(round(t,digits=2)) │ λ=$(round.(λv,digits=4)) │ c=$(round(xv[1],digits=4)) │ p=$(round(xv[2],digits=4)) │ u=$(round(uv,digits=4))")
end

# ---------- 参考水平线（若有稳态）
c_star = 0.450287
p_star = 0.253835

# ---------- 分图绘制 ----------
default(fontfamily="sans")
plt_c = plot(T_vals, c_vals;  color=:blue, lw=1.7, label="",
    xlabel="Time (d)", ylabel="c(t)", framestyle=:box, grid=false,
    tickfont=font(12), guidefont=font(13))
hline!(plt_c, [c_star]; color=:black, linestyle=:dash, lw=1.5, label="")

plt_l1 = plot(T_vals, λ1_vals; color=:blue, lw=1.7, label="",
    xlabel="Time (d)", ylabel="λ₁(t)", framestyle=:box, grid=false,
    tickfont=font(12), guidefont=font(13))

plt_p = plot(T_vals, p_vals;  color=:blue, lw=1.7, label="",
    xlabel="Time (d)", ylabel="p(t)", framestyle=:box, grid=false,
    tickfont=font(12), guidefont=font(13))
hline!(plt_p, [p_star]; color=:black, linestyle=:dash, lw=1.5, label="")

plt_l2 = plot(T_vals, λ2_vals; color=:blue, lw=1.7, label="",
    xlabel="Time (d)", ylabel="λ₂(t)", framestyle=:box, grid=false,
    tickfont=font(12), guidefont=font(13))

plt_u = plot(T_vals, u_vals;  color=:blue, lw=1.7, label="",
    xlabel="Time (d)", ylabel="u(t)", framestyle=:box, grid=false,
    tickfont=font(12), guidefont=font(13))

# 布局：前 2x2 + 底部一行让 u 跨两列
lay = @layout [grid(2,2); e{0.35h}]
combo = plot(plt_c, plt_l1, plt_p, plt_l2, plt_u;
             layout=lay,
             size=(1100, 800),
             vertical_spacing=-0.08,
             left_margin=8mm,
             bottom_margin=8mm)

#savefig(combo, "c_p_l1_l2_u_combo.png")
display(combo)

println("\n已保存图像：")
println(" - vP_curve.png")
println(" - solution_overview.png")
println(" - c_p_l1_l2_u_combo.png")
