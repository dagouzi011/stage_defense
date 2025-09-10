using OptimalControl
using NLPModelsIpopt
using Plots
using MadNLP
using ColorSchemes   # 渐变色

# ------------------ Parameters ------------------
kP = 1.6
K = 140.0
I_max = 300.0       # 最大光照强度（论文设为 300）
α = 0.1
L = 50.0            # 水体深度上限
kR_bar = 1.5
z_bar = 35.0
ϵ = 0.005
n = 1
tf = 1.0         # 优化周期 = 1 天
τ = 0.41            # 夜晚时长
T_day=1
# ------------------ Light / Kinetics ------------------
function I_light_surface(t)
    t_mod = t % T_day
    if 0.0 ≤ t_mod ≤ τ
        return 0.0
    else
        return I_max * (sin((t_mod - τ) / (T_day - τ) * π))^2
    end
end

I_light(z, t) = I_light_surface(t) * exp(-α * z)

vP(p, z, t) = kP * p * I_light(z, t) / (K + p * I_light(z, t))
kR(z)       = kR_bar * z^n / (z_bar^n + z^n)

# ------------------ Define OCP ------------------
ocp = @def begin
    t ∈ [0, tf], time
    x=(c, p, z) ∈ R^3, state
    u=(u1, u2) ∈ R^2, control

    # 周期约束
    c(0) - c(tf) == 0
    p(0) - p(tf) == 0
    # z(0) == z(tf)   # 可选

    # 控制约束
    0 ≤ u1(t) ≤ 1
    -34 ≤ u2(t) ≤ 34

    # 状态约束
    0 ≤ c(t) ≤ 1
    0 ≤ p(t) ≤ 1
    0 ≤ z(t) ≤ L
    c(t) + p(t) ≤ 1

    # 动力学
    ẋ(t) == [
        vP(p(t), z(t), t) * (1 - c(t)) - kR(z(t)) * c(t) * (1 - c(t) - p(t)),
        u1(t) * kR(z(t)) * c(t) * (1 - c(t) - p(t)) - vP(p(t), z(t), t) * p(t),
        u2(t)
    ]

    # 目标函数
    ∫(vP(p(t), z(t), t) - ϵ * u2(t)^2) → max
end

# ------------------ Mesh refinement solve ------------------
sol1 = solve(ocp, :direct, :adnlp, :madnlp; disc_method=:gauss_legendre_2,
             grid_size=50, display=false)
sol2 = solve(ocp, :direct, :adnlp, :madnlp; disc_method=:gauss_legendre_2,
             init=sol1, grid_size=100, display=false)
sol3 = solve(ocp, :direct, :adnlp, :madnlp; disc_method=:gauss_legendre_2,
             init=sol2, grid_size=200, display=false)
sol4 = solve(ocp, :direct, :adnlp, :ipopt; disc_method=:gauss_legendre_2,
             init=sol3, grid_size=300, display=false)
sol5 = solve(ocp, :direct, :adnlp, :ipopt; disc_method=:gauss_legendre_2,
             init=sol4, grid_size=400, display=false)
sol6 = solve(ocp, :direct, :adnlp, :ipopt; disc_method=:gauss_legendre_2,
             init=sol5, grid_size=500, display=false)
sol7 = solve(ocp, :direct, :adnlp, :ipopt; disc_method=:gauss_legendre_2,
             init=sol6, grid_size=600, display=false)
sol8 = solve(ocp, :direct, :adnlp, :ipopt; disc_method=:gauss_legendre_2,
             init=sol7, grid_size=700, display=false)
sol  = solve(ocp, :direct, :adnlp, :ipopt; disc_method=:gauss_legendre_2,
             init=sol8, grid_size=800, display=true)

# ------------------ Extract series ------------------
states   = state(sol)
controls = control(sol)
T_vals   = collect(time_grid(sol))

c_vals  = [states(t)[1] for t in T_vals]
p_vals  = [states(t)[2] for t in T_vals]
z_vals  = [states(t)[3] for t in T_vals]
u1_vals = [controls(t)[1] for t in T_vals]
u2_vals = [controls(t)[2] for t in T_vals]

# ------------------ Plot ------------------
default(
    background_color = :white,
    foreground_color_subplot = :black,
    legend = false,
    grid = false,
    guidefont = (13, "Times"),
    tickfont  = (11, "Times"),
)

layout_custom = @layout [
    a b   # 第1行: c, p
    c     # 第2行: z
    d     # 第3行: u1
    e     # 第4行: u2
]

plt = plot(layout=layout_custom, size=(650, 750))
green_grad = cgrad(:greens)   # 绿色渐变

# ------------------ Plot ------------------
default(
    background_color = :white,
    foreground_color_subplot = :black,
    legend = false,
    grid = false,
    guidefont = (13, "Times"),
    tickfont  = (11, "Times"),
)

layout_custom = @layout [
    a b   # 第1行: c, p
    c     # 第2行: z
    d     # 第3行: u1
    e     # 第4行: u2
]

plt = plot(layout=layout_custom, size=(650, 750))
green_grad = cgrad(:greens)   # 绿色渐变

plot!(plt[1], T_vals, c_vals, xlabel="Time (d)", ylabel="c(t)",
      framestyle=:box, line_z=T_vals, c=green_grad, lw=1.5, xlims=(0,1))
plot!(plt[2], T_vals, p_vals, xlabel="Time (d)", ylabel="p(t)",
      framestyle=:box, line_z=T_vals, c=green_grad, lw=1.5, xlims=(0,1))
plot!(plt[3], T_vals, z_vals, xlabel="Time (d)", ylabel="z(t)",
      framestyle=:box, line_z=T_vals, c=green_grad, lw=1.5, xlims=(0,1))
plot!(plt[4], T_vals, u1_vals, xlabel="Time (d)", ylabel="u(t)",
      framestyle=:box, line_z=T_vals, c=green_grad, lw=1.5, xlims=(0,1))
plot!(plt[5], T_vals, u2_vals, xlabel="Time (d)", ylabel="v(t)",
      framestyle=:box, line_z=T_vals, c=green_grad, lw=1.5, xlims=(0,1))
# 灰色背景 (夜晚区间)
for i in 1:5
    vspan!(plt[i], [0, τ], color=:lightgray, alpha=0.3)
end

display(plt)
savefig(plt, "daynight_oneday.png")