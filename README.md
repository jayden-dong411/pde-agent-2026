# pde-agent：会学习进化的偏微分方程求解与稀疏同化 agent

![pde-agent 全版本演进路线图（v0.1.0 → v3.10.0）](docs/roadmap.png)

> 这张总览图画于 v3.6.0。v3.10.0 起的路线已在 2026-12-22 改过，以[路线图](#路线图)一节为准。

从最基础的偏微分方程与常微分方程开始，agent 自己选方法、自己验证结果（盲测零假成功）、记住每次的经验；遇到不会的方程时请大模型（Claude 或 DeepSeek）写新的求解器，新求解器考试通过才收进技能库。

在此基础上，项目当前主线聚焦于 **无高保真全场真值的多保真稀疏数据同化（Sparsely-Supervised Multi-Fidelity Data Assimilation）**：全程不看高保真全场真值，只靠独立运行的低保真粗解、稀疏带噪传感器读数和控制方程，重构高分辨率时空场；在不看真值的前提下判断重构是否可信，欠观测时诚实拒答，并主动推荐下一个最值得补测的传感器位置。

## 核心问题：无高保真全场真值的多保真稀疏数据同化

### 问题来源：现实工程矛盾 × 2025–2026 前沿范式缺口

**1. 现实工程的三重矛盾**

在流体力学、热传导、气象海洋和工业数字孪生中，想要获得完整、高精度的时空物理场 `u(x, t)`，长期面临三道无法同时满足的现实约束：

1. **高保真仿真（HF / DNS）算不起**：超细网格或直接数值模拟耗时极长，无法在线实时运行，更难以在离线阶段采集海量全场真值去训练黑盒深度学习模型。
2. **低保真仿真（LF）算不准**：粗网格、低阶格式或偏差参数模型可以在秒级给出完整时空先验 `u_LF`，但会抹平细尺度结构，在非线性或混沌系统中还会出现激波速度偏离与相位漂移。
3. **真实传感器（Sparse HF）测不全**：物理探头只能布置极少数稀疏点位且带有测量噪声，存在大面积空间盲区，而且常常只能测量温度、浮力等廉价标量，测不到完整速度场。

**2. 学术前沿脉络与现有范式对比（2025–2026）**

近两年科学机器学习（SciML）在稀疏场重构上进展迅速，但主流范式仍普遍存在两个硬伤——要么**训练期必须依赖昂贵的离线 HF 全场真值库**，要么**欠观测时仍盲目生成“高颜值假图”而不拒答**：

| 范式类别 | 代表工作 | 是否需要离线 HF 全场真值 | 欠观测时能否诚实拒答 | 留下的核心缺口 |
| --- | --- | --- | --- | --- |
| **纯插值 / 压缩感知** | RBF / 样条 / Voronoi | 否 | 否 | 盲区无物理先验，跨变量（如只测温度推速度）失效 |
| **经典降阶重构** | POD / Gappy POD / Q-DEIM | **是**（需离线 HF 快照提基） | 可结合奇异值扩展 | 依赖昂贵 HF 快照库，工况偏移时迅速退化 |
| **全监督生成式重构** | DiffusionPDE、PhySense（NeurIPS 2025 Oral）、[PerFlow](https://www.ijcai.org/proceedings/2026/630)（IJCAI 2026）、[POD-FM](https://doi.org/10.1063/5.0313422)（Physics of Fluids 2026） | **是**（需大量 HF 全场数据训练） | 多数不拒答 | “已有海量 HF 真值为何还要稀疏重构”的现实成本质疑 |
| **无 HF 全场真值的多保真稀疏同化** | [PICSB](https://arxiv.org/html/2603.22319v1)（NeurIPS 2026）+ [Identifiability before Optimization](https://openreview.net/forum?id=du0X1iX2Og)（ICLR 2027 在审）+ **`pde-agent`** | **否**（独立 LF 粗解 + 稀疏 HF 读数 + PDE） | **是（可辨识性先于优化，0 假可信）** | PICSB 论文中用 HF 下采样插值冒充 LF（伪多保真）；`pde-agent` 坚持 **LF 独立数值求解**，并补全三态拒答与主动补测闭环 |

这正是 `pde-agent` 当前主线的问题来源：借鉴 PICSB 的无 HF 全场真值多保真设定、PerFlow 的无散度物理结构约束、POD-FM 的列归一化正则 Gappy POD 基线，以及 *Identifiability before Optimization* 的“先判可辨识、再谈优化”思想，把我们既有的确定性 PDE 求解器与盲测零假成功验证体系，推进到真实稀疏数据同化场景（1D 热/Burgers → 2D Kolmogorov 湍流 → 第三方公开 DNS `The Well / rayleigh_benard`）。

### 问题设定与铁律

设目标高保真物理场 `u_HF` 满足控制方程 `N(u; θ) = 0` 与边界条件 `B(u) = g`。在运行和重构全过程中，**严格隐藏 `u_HF`**，系统只能使用三类信息：

- **独立的低保真全场先验 `u_LF`**：由更粗网格、更低阶格式或偏差参数的独立数值求解器生成（**严禁**拿 HF 真值做下采样或模糊冒充 LF）；
- **稀疏带噪点观测 `y = H(u_HF) + ε`**：观测点数量远小于场自由度；
- **显式物理约束**：控制方程残差、边界条件与守恒律（如不可压流动的 `∇·u = 0`）。

系统输出三项闭环结果，而不是盲目吐出一张“看似光滑”的图：

1. **高保真重构场 `û`**（以及不确定度估计）：在测点贴合读数，在盲区融合 `u_LF` 的宏观先验与控制方程的细尺度结构；
2. **无真值三态可信判定**：仅凭可观测证据（奇异值谱、留出传感器交叉验证、读数拟合、空间覆盖与后验方差）给出 `VERIFIED`（可信）/ `CANDIDATE`（候选）/ `UNVERIFIED`（拒答），目标**假可信率为 0**；
3. **主动决策与补测建议（Active Sensing）**：agent 自主判断是该先加密 LF 模型（用算力换精度），还是信息本身不足、应当停止空转并给出下一个最值得补放传感器的坐标 `x_next`。

这一方向直接复用了 `pde-agent` 的三项既有底座：**本地确定性求解器集群**提供真实 LF 先验、**无真值三态契约与交叉验证**升级为逆问题可辨识性裁判、**自主小实验策略**延伸为“加密 LF 还是请求补测”的预算调度。

### 当前已落地的同化能力（截至 v4.0.0，全部纯 numpy / scipy，CPU 可跑）

| 场景 | 版本 | 方法与机制 | 关键验收结果 |
| --- | --- | --- | --- |
| 1D 热方程稀疏同化与诚实 agent | v2.7 – v3.0 | 独立粗网格偏 `α` LF + 线性 MF-VarDA / LF-Gappy POD；三态判定 + 主动布点 + agent 自主决定加密 LF 还是请求补测 | 6 传感器误差不到纯 LF 一半；偏心 6 点拒答 → 按建议补第 7 点翻绿；`eval --da --agent --gate` **0 假可信** |
| 1D 稀疏读数参数反演 | v2.9 / v3.4.1 / v3.6.1 | 积分掉初值修正，按剖面似然与 Fisher 信息反演热扩散系数 `α`（含夹心修正）；v3.6.0 网页新增剖面似然与 95% 区间交互视图；v3.6.1 支持「我的数据」直接反演与 `hi/lo` 门槛诊断 | 100 次噪声重复下 95% 区间覆盖率 **98%**；近稳态采样 **4/4** 报不可辨识；v3.4.1 起纳入 CI 与发布门禁 |
| 1D 黏性 Burgers 非线性同化 | v2.9 – v3.0 | Gauss–Newton MF-VarDA + 基于数组初值的滚动短窗同化 | 模型存在黏性误差时，滚动窗口全时段误差显著低于单窗同化（11/12） |
| 任意一维时变方程（要有求解器，大模型学会的也行） | v3.10.0 – v3.12.0 | 集合平滑器（ES-MDA）只把求解器当黑盒调用；自动挑求解器和网格；三态判定不看方程，只用留出传感器、集合离散度和求解器的空间 / 时间误差 | 六种方程 240 道新题（v3.12.0 收紧判定后重新验收）：可信 **105**，**0 假可信**（95% 上界 2.8%），召回 51%；**227/240** 同时赢过低保真和插值；不参与定阈值的 Burgers 和波动方程 34 道可信全对 |
| 系数、边界或方程本身不准（一维） | v3.12.0 | 任意系数（最多 3 个）和初值一起反演，给 95% 区间；判可信前逐项问读数“要不要改方程”；候选方程比较；支持 Neumann / Robin 边界 | 写错的方程 240 道指出 224 道（93%）、0 道判可信；8 种方程里 7 种的区间覆盖率在 90%–96%；系数未知的 128 道里 47 道可信、**0 假可信** |
| 任意二维时变方程（周期边界、光滑解，也可以是几个未知量的方程组） | v3.13.0 | 直接读方程文本求解；初值的每个低频 Fourier 模态一起反演（Gauss–Newton），先验强弱由读数自己定；判定规则和一维同一套；判可信前同样检查方程 | 五种方程 200 道新题：198 道同时赢过低保真和插值，可信 **88**，**0 假可信**（95% 上界 3.3%）；写错的方程 176 道指出 169 道（96%）、0 道判可信 |
| 从一段中文描述加一份 CSV 到报告 | v4.0.0 | 大模型填表，程序换算单位、核对量纲、查矛盾，缺信息就先问；然后同化、判定、建议补测，导出报告 | 13 道模拟题各 6 组带噪读数走完全程（题目用标准答案）：可信 **50/78**，**0 假可信**；没有用真实大模型测过 |
| 上下固壁之间的任意不可压流动 | v4.0.0 | 直接读方程文本；集合卡尔曼滤波只测一个量反推速度；网格够不够细由程序自己试 | 调试用的几道 Ra 1e6 模拟题：速度误差是对流专用算法的 0.52–1.08 倍；Ra 1e8 两种算法都算不准、都拒答。**正式验收没有跑** |
| 2D 周期 Kolmogorov 湍流（Re = 1000） | v3.1.0 – v3.1.1 | 自写 numpy FFT 伪谱求解器（128² 隐藏真值、64² 伴随同化模型、32² 偏 Re LF）+ 强约束 4D-Var 滚动窗 + 2D 留出重拟合与覆盖判定 | 7/7 题全赢纯 LF、插值与 LF-Gappy POD；**0 假可信**；4/4 欠观测题被拦；最慢 4.84 秒/帧（v3.1.1 实测） |
| Rayleigh–Bénard 对流（The Well 公开 DNS，只测浮力） | v3.2.0 – v3.6.1 | 自写 2D Boussinesq 求解器跑 LF-EnKF 跨变量反推速度；v3.3.0 按轮加密 64×33 → 128×65；v3.4.0 可选 Smagorinsky 涡粘；v3.5.0 五策略主动补测闭环；v3.6.0–v3.6.1 网页四视图同步回放、异步进度与取消、多轮网格对照、`u`/`|u|` 与 `G(s)` 收益图层、1D/2D 点图补测沙盒及全仓 Bug 修复 | **The Well 24 题真数据**：**21/24 赢纯 LF**（Ra 1e6 中位 0.48 vs 1.23–1.36），**0 假可信**、欠观测 **4/4 被拒**，agent 加密后 Ra 1e6 **首出 2 道可信**（0.036 / 0.064）；v3.5.0 补测闭环几何空洞最优（误差 0.561 → **0.459**，0 假可信） |

快速体验（详见下文“在 Python 里用”与网页版“稀疏同化”标签）：

```bash
pde-agent study readings.csv "用一两句话说明这是什么系统" --report out          # 从描述和 CSV 到报告（要先设置大模型）
pde-agent assimilate --demo d --layout eccentric --seed 1 --agent --add 1   # 1D：LF 加密 → 拒答并建议补测 → 补测后可信
pde-agent assimilate --demo k --equation kolmogorov --sensors 256 --compare # 2D Kolmogorov：4D-Var 对照三个基线并判定
pde-agent assimilate --demo rb --equation rayleigh_benard --compare           # 对流：只测浮力，EnKF 对照三个基线并判定
pde-agent assimilate --demo rb --equation rayleigh_benard --agent             # 对流 agent：不可信时自己把 LF 加密到 128×65
pde-agent eval --da --agent --gate && pde-agent eval --da --kolmogorov --gate && pde-agent eval --da --convection --gate
```

完整的问题定义、数学公式、架构设计与实验方案见 [docs/MULTI_FIDELITY_DA_PLAN.md](docs/MULTI_FIDELITY_DA_PLAN.md)，分版本节奏与验收标准见 [docs/ROADMAP.md](docs/ROADMAP.md)。

## 现在会解什么

| 方程 | 形式（`L(u) = f`） | 内置方法（收敛阶） |
| --- | --- | --- |
| Poisson（1D、2D，Dirichlet 边界） | `-k Δu = f` | `poisson.fd2` 中心差分 + 稀疏直接解（2） |
| 热方程（1D，Dirichlet） | `u_t = α u_xx + f` | `heat.ftcs` 显式（2）、`heat.backward_euler`（1）、`heat.crank_nicolson`（2）、`heat.bdf2`（2，L-稳定，初值有间断时不振荡）；隐式格式的三对角 LU 分解按网格和步长缓存复用（v2.3.0） |
| 对流方程（1D，周期边界） | `u_t + c u_x = f` | `advection.upwind`（1）、`advection.lax_wendroff`（2）、`advection.rk4_central4`（4，方法线）；有间断时另有 `advection.muscl`（2）、`advection.weno5`（3） |
| 无黏 Burgers（1D，周期或 Dirichlet） | `u_t + (u²/2)_x = f` | 有限体积激波捕捉：`burgers_inviscid.rusanov`（1）、`burgers_inviscid.muscl`（2，minmod 限制器）、`burgers_inviscid.weno5`（3）；时间步按每一步的当前波速定（v2.3.0）；激波题先在 n = 32、64 上试算，按实测误差挑最省的格式（v2.4.0） |
| 波动方程（1D，Dirichlet） | `u_tt = c² u_xx + f` | `wave.leapfrog`（2） |
| 2D 周期 Kolmogorov 流（涡量形式，v3.1.0） | `ω_t + u·∇ω = νΔω − drag·ω − k_f cos(k_f y)` | 纯 numpy FFT 伪谱求解（积分因子 RK4 + 2/3 去混叠；同化模型用 IF-SSP-RK3 与精确离散伴随），用于 2D 稀疏同化 |
| 2D Rayleigh–Bénard 对流（Boussinesq，v3.2.0 – v3.4.0） | 涡量–流函数–浮力耦合方程（x 周期、y 无滑移壁） | 纯 numpy 伪谱–差分混合求解（x 方向 Fourier 2/3 去混叠、y 方向两壁加密二阶差分、CN + 变步长 AB2，支持成批集合推进；v3.4.0 可选 Smagorinsky 涡粘），用于只测浮力反推速度的 LF-EnKF 同化 |
| 常微分方程组（初值问题） | `y' = f(t, y)` | 显式：`ode.euler`（1）、`ode.heun`（2）、`ode.rk4`（4）、`ode.verlet`（2，辛方法）、`ode.rk45`（自适应）；隐式：`ode.backward_euler`（1）、`ode.trapezoid`（2）、`ode.bdf2`（2）、`ode.radau`、`ode.bdf`（自适应） |

另外 Poisson（1D、2D）、热方程、对流、波动方程各有一个 **PINN**（物理信息神经网络，v1.7.0）：`poisson.pinn`、`heat.pinn`、`advection.pinn`、`wave.pinn`，纯 numpy 实现，见下面“PINN”。

所有网格方法都用制造解（method of manufactured solutions）测过，实测收敛阶和标称一致。

## PINN（v1.7.0）

单隐层 `tanh` 网络 `u(z) = Σ aᵢ tanh(wᵢ·z + bᵢ) + a₀`，输入是归一化到 [-1, 1] 的 `x`（二维时加 `y`）和时间 `t`。网络的导数有解析式（`tanh' = 1 - tanh²`），所以内部配点上的方程残差 `L(u) - f`、边界值、初值（周期边界时两端的值和导数相等）都对输出层权重 `a` 是线性的。训练就是最小化物理信息损失

```
Σ |L(u) - f|² （内部配点） + λ² ( Σ |u - g|² （边界） + Σ |u - u₀|² （t = 0） )
```

隐藏层权重随机取（按数据里最细的波数定范围），输出层用最小二乘一次解出（physics-informed extreme learning machine）。不需要 PyTorch 之类的自动求导库，也不用随机梯度下降，结果确定（每个 n 的随机种子固定）。时空一起拟合，`t_final` 时刻的解不需要一步步推进。

- **网络大小**：`n` 定网络大小，单输入 4n 个隐藏单元，两个输入（`x, t` 或 `x, y`）8n 个，配点数是单元数的两倍，最多 2048 个单元。
- **工作量**：最小二乘的浮点运算数 ÷ 5（大约一次有限差分节点更新），和网格方法放在同一个尺度上比。
- **误差**：光滑题上误差随网络加大下降得比任何幂次都快（二维 Poisson n = 64 时约 2e-8，n = 128 时约 2e-11），但每次的计算量比网格法大很多，所以普通精度下 agent 不会选它。精度要求高到网格法到不了时（二维 Poisson 要 1e-9，二阶差分要 n ≈ 30000，超过上限 256），agent 换 PINN 解出来：`pde-agent solve examples/poisson_2d_tight.json --tol 1e-9`，误差 1.7e-11。
- **诊断**（v2.3.0）：每次求解记录最小二乘矩阵的条件数和秩、配点上的相对残差、**没参加训练的随机点**上的相对残差、边界和初值的最大偏差、随机种子和边界权重 λ；求解步骤和尝试列表里显示一行，比如“PINN 残差 2.4e-05（新点 2.5e-05），边界 3.9e-06，初值 1.2e-06，条件数 2e+08，秩 257/257”。新点上的残差比训练点大 10 倍以上时提示可能过拟合。
- **弱点**：长时间传播（对流绕 10 圈）时空网络要同时表示每一圈，几乎训练不出来，题目特征里看到“长时间”时按半阶估计，agent 不去试；有间断的题它会振荡，直接不适用。
- **没有精确解时**：每个 n 是一个不同的随机网络，误差不按固定的阶下降，所以只按网格加倍、把相邻两次的差直接当作误差（不做 Richardson 外推），偏保守。
- 经验记忆和别的方法一样记录它的成功、失败和工作量，`pde-agent bench` 会把它和网格方法放在一起比。

## agent 怎么学习进化

1. **自我验证**：有精确解就直接算误差；没有精确解时，用两套嵌套网格的差做 Richardson 估计，并在观测收敛阶低于标称阶时改用观测值（偏保守）。测试里拿更细网格的解做参照，确认真实误差不超过容差的 2 倍。求解方法拿到的题目里没有精确解，精确解只用来算误差。求解前先算网格的分辨率下限：在网格节点上做三次样条插值，插值和函数本身的平均差超过函数最大值的 1%（容差更大时用容差），就说明这个网格看不清数据；起始网格不会比下限更粗，最细的网格也看不清就不求解。
2. **交叉验证**（v1.2.0，没有精确解时）：加密网格的估计只看答案随网格怎么变，看不出“收敛到了错的答案”（系数用错、边界处理错）。所以估计误差达标后，agent 再直接检查答案本身：
   - **残差抽查**：用五次样条插值求空间导数，在 T 前后各多算一次（隔求解器自己的 2 步）求时间导数，把答案代回方程，在网格点之间随机取 400 个点算 `L(u) - f`，相对方程里最大的一项不能超过 `max(20·tol, 1%)`（v2.3.0 起“最大的一项”是各项和源项各自的均方根里最大的那个，解的量级和源项大小都不影响判定）；
   - **积分形式残差和熵条件**（v2.3.0，解可能有间断时：初值有跳跃，或无黏 Burgers 的终止时间过了激波形成时间的 80%）：激波处逐点残差总是 O(1)，换成对光滑测试函数 φ 检查 `d/dt ∫φu = ∫φ'F(u) + ∫φf`（梯形积分跨过间断也成立），再用熵 `η = u²/2` 检查 `d/dt ∫ψη ≤ ∫ψ'q(u) + ∫ψuf`（ψ ≥ 0），从所有弱解里挑出物理的那个：速度不对的激波过不了前者，“膨胀激波”（该是稀疏波的地方留了一道间断）过不了后者。这时非线性守恒律的能量只要求不增加；
   - **守恒漂移**：从方程算子本身判断守恒量（把算子作用在测试函数上），所以学会的新方程也适用。周期边界、散度形式的方程查质量 `∫u`（源项和初速度会记进账里）；没有源项、边界为零或周期时，输运型方程查能量 `½∫u²` 守恒，扩散型（包括黏性 Burgers）查能量不能增加，线性波动方程查 `½∫u_t² + ½∫u·S(u)` 守恒。相对漂移不能超过 `max(10·tol, 1e-6)`。

   - **独立积分对照**（v1.3.0，常微分方程）：用另一类方法（不刚性用 DOP853，刚性用 Radau 或 BDF）以很严的容差再积分一次，终点的相对差不能超过 `max(10·tol, 1e-8)`。

   没通过就再加密一次重查，还不通过就换下一个方法（经验里记作“交叉验证没通过”）。结果在命令行摘要和网页的求解步骤里都能看到。

   **结果契约和三种状态**（v2.0.0）：误差达标后，不管有没有精确解，都要核对答案是不是这道题的答案：网格坐标、返回时间、Dirichlet 边界值（空间二阶的方程）或周期两端一致、初值和初速度（多跑一次到 `t_final × 10⁻⁶`）。每项检查是“通过 / 没通过 / 无法验证”三种之一；残差抽查（ODE 是独立积分对照）和契约各项是必要检查。任何一项没通过就是**失败**；必要检查都通过才是**已验证**；误差达标但必要检查做不成（比如三维问题还没有残差抽查、参考积分出错）是**候选解（未完成验证）**，不会显示成绿色。详见下面“v2.0.0 修复的错误和改进策略”。
2. **按题目特征选方法**：求解前先读题目的特征：网格要多细才看得清数据、数据光不光滑、热方程的刚性（初值里最高频的模态比时间跨度衰减快多少倍）、对流和波动的传播距离。再用每个方法的收敛阶估计要多细的网格，用它的代价模型（时间步数 × 每步计算量）估计要花多少，预计最省的先试。方法的弱点也算进去：Crank–Nicolson 在刚性题上要加密到高频衰减干净，一阶迎风格式在长时间传播时按半阶估计，数据不光滑时高阶方法按一阶估计。命令行和网页会写出“题目特征……按特征估计 … 最省”。
3. **经验记忆**：每次求解都写进 `~/.pde_agent/experience.jsonl`，按问题类别（如 `heat/1d/dirichlet`）统计每个方法的成功率和计算量。刚性、不光滑、长时间传播的题会打上标签，有同标签的记录时只看这些记录。
   - 选方法：成功率低于一半的方法排在后面；其余的按“预计工作量 ÷ 成功率”（预期要花多少才能成功）排。没试过的方法，只要预计代价不超过最省方法的 8 倍，就先试一次（探索）。
   - 用实测修正代价模型（v1.4.0）：每次运行都记下代价模型的估计和实际花的工作量。下次求解时，找同类题里特征最接近的几道（刚性比、传播距离、振荡次数、网格下限、精度都算距离；同一种方程、不同边界或方程组大小的题也算，只是远一些），用它们“实测 ÷ 估计”的比值修正这次的估计。比值往 1 收缩一点，一次运行不会把模型完全推翻。所以模型估计差不多的两个隐式方法（比如刚性 ODE 上的 BDF 和 BDF2），解过几道题以后就知道哪个实际更省。命令行和网页会写出“按 k 道相近题的实测，工作量约为模型估计的 r 倍”。
   - 选网格：根据以前在多大网格上达到多高精度，直接预测这次需要的网格；没有经验时从按特征预测的网格的前一档开始。
4. **技能库**：没有方法能解的问题（新方程、新维度），或者现有方法都达不到精度时，agent 请大模型写一个新的求解器模块。新模块要过两关才能入库：
   - 静态检查：只允许 numpy、scipy、sympy、math 和 `pde_agent.skill_api`，不能读写文件、开进程、用 `eval` 等；
   - 独立进程里的考试：先核对技能声明的方程和题目写的方程一致（技能自报的 `form` 也要和算子一致）；然后在 16、32、64 网格上解已知答案的制造解问题，考题是系统自带的两道，加上大模型出的最多两道，误差要足够小，收敛阶要达到声明的阶。

   - 常微分方程的技能（v1.3.0）考法一样，只是考题换成 ODE：用 32、64、128 步解两道有精确解的标准题（Logistic、简谐振子），再解题目自己的方程组（截到 `[0, 2]`，和严格容差的 Radau 结果比）。所以刚性题上交一个显式方法会被拒绝。ODE 技能的工作量用 `skill_api` 里的 `new_counts` / `ode_work` 计，和内置方法同一把尺子。

   没通过就把考试报告发回给大模型修改，最多 3 轮。入库的技能下次启动自动加载。考试规则变严以后，以前装的技能会在启动时按新规则重考一次，没通过的停用并说明原因；删掉技能 `.json` 里的 `"disabled"` 一项，下次启动会再考一次。
5. **ODE 课程（第 0、1 阶段）**：先练常微分方程。第 0 阶段是不刚性的题（指数衰减、Logistic、振子、Lotka–Volterra、Kepler），练“精度要求越高越该用高阶”；第 1 阶段是刚性题（λ 从 10 到 10⁶ 的线性刚性题、Robertson 化学反应、Van der Pol、热方程的方法线），练“认出刚性就用隐式方法”。求解前 agent 从 Jacobian 的特征值估刚性比，显式方法的稳定步数限制直接算进代价预测，所以刚性题上不会先去试显式方法。每个阶段另有参数没练过的期末考。ODE 方法的工作量按右端求值、Jacobian、LU 分解和线性求解的次数算，显式和隐式公平比较。
6. **PDE 课程表**：从一维 Poisson 开始，依次是热方程、对流、波动、二维 Poisson，再到没有精确解、要自己估计误差的问题。最后是“前沿课程”：反应扩散方程、二维热方程、非线性 Burgers 方程，这些没有内置方法，要 agent 自己学。

7. **自我探索**（v2.5.0）：课程表是人写好的题单；自我探索是 agent 自己找题。13 个方向各有一条开放式的难度阶梯（频率翻倍、刚性 ×10、精度严 10 倍、传播圈数 ×4、激波精度更严，以及反应扩散、对流扩散、Fisher–KPP、黏性 Burgers、二维热方程这些没有内置方法的新方程）。每一级都是有精确解的题，解出来并验证通过才算学会；解得轻松就跳级，失败就退回，几步就摸到能力边界；同一级失败 2 次算卡住，学会新方法后自动再试。接入大模型时，agent 为新方程学方法，并把笔记发给大模型，请它出一道更难的新题（源项由 agent 从精确解算出）。每一级用了什么方法、多细的网格、学了什么技能，都记在方法笔记 `~/.pde_agent/explore.json`，题目本身也进经验记忆，以后遇到同类题直接用。

   ```bash
   pde-agent explore --steps 20         # 自己找题练 20 道
   pde-agent explore --learn            # 允许大模型学新方程的方法，并出新题
   pde-agent explore --show             # 看方法笔记
   ```

   不接大模型跑 30 步：27 步解出，碰到的边界有 Poisson 频率 k = 256、波动频率 k = 128、Burgers 激波 L1 精度 1e-4（网格都到上限）；热方程精度一路爬到 1e-9（PINN 接上了网格法到不了的精度），对流 1024 圈全部学完。网页上的“自我探索”面板：

   ![自我探索](docs/explore.png)

不接大模型，把课程表跑两轮的结果：

```
第 1 轮：成功 12/12，共求解 18 次，工作量 4.72e+04
第 2 轮：成功 12/12，共求解 14 次，工作量 4.77e+04
```

第一轮没有任何经验，靠题目特征直接选了 Lax–Wendroff 和 Crank–Nicolson，不再先试一阶迎风格式（要 4096 个网格）和向后 Euler。v0.11.0 只靠经验时第一轮是求解 26 次、工作量 1.23e+07。第二轮用上经验，网格大小直接预测，求解次数再少四次。

ODE 第 0、1 阶段跑两轮，再考期末：

```
pde-agent curriculum --ode --rounds 2
第 1 轮：成功 14/14，共求解 30 次，工作量 1.91e+05
第 2 轮：成功 14/14，共求解 24 次，工作量 1.12e+05
pde-agent curriculum --exam
第 1 轮：成功 7/7，共求解 8 次，工作量 1.33e+04      （没练过直接考：11 次，2.08e+04）
```

强刚性的题（刚性比 2000 以上）一个显式方法都没试，第一次就用隐式方法解出；中等刚性的题上显式方法只要几百步就稳定，agent 有时会探索它。

偏微分方程第 2–4 阶段（v1.6.0）：抛物型（扩散系数从 0.01 到 10、方波初值）、光滑双曲（短时间、绕 10 圈、严格精度）、有间断和激波的双曲方程（对流方波、无黏 Burgers 的激波和稀疏波）。练两轮，再考 8 道没练过的题，并算**后悔度**（agent 整个求解过程的工作量 ÷ 最省方法在合适网格上跑一次的工作量）：

```
pde-agent curriculum --pde --rounds 2
第 1 轮：成功 13/13，共求解 20 次，工作量 4.48e+06
第 2 轮：成功 13/13，共求解 19 次，工作量 8.86e+06
pde-agent curriculum --pde --exam --regret
第 1 轮：成功 8/8，共求解 14 次，工作量 1.66e+07
后悔度（最后一轮，7 道有精确解的题）：几何平均 1.44，最大 3.88；过关标准：几何平均 ≤ 1.5 且没有一道 > 4
```

有间断和激波的题用 **L1 误差**（最大范数误差在激波处不随网格收敛），并且**不许出现新的极值**：Lax–Wendroff 和四阶中心差分在方波上超出初值范围 11%–30%，算失败，换下一个方法；题目特征里看到间断时，这两个方法直接不试。

## 快速开始

```bash
pip install -e ".[dev]"            # 只用内置方法
pip install -e ".[dev,llm]"        # 加上 Claude（需要 ANTHROPIC_API_KEY）
pip install -e ".[dev,deepseek]"   # 加上 DeepSeek（需要 DEEPSEEK_API_KEY）
pip install -e ".[well]"           # 可选：读取 The Well HDF5 真数据（h5py）

pde-agent app                      # 打开网页版（含求解、自我探索与“稀疏同化”标签）
pde-agent curriculum --rounds 2    # 从基础方程开始练习
pde-agent explore --steps 10       # 自我探索：自己找更难的题练，记进方法笔记
pde-agent stats                    # 看学到的经验
pde-agent bench                    # 在基准题上给各个方法和 agent 的选择打分
pde-agent eval                     # 正向评测：假成功率、三种经验模式、留出测试题（见“评测”）
pde-agent skills                   # 看已知的方程和方法
pde-agent solve examples/heat_rod.json --tol 1e-4
pde-agent curriculum --ode         # 常微分方程：第 0 阶段（不刚性）和第 1 阶段（刚性）
pde-agent curriculum --exam        # 第 0、1 阶段的期末考
pde-agent curriculum --pde         # 偏微分方程第 2–4 阶段：抛物型、光滑双曲、激波
pde-agent curriculum --pde --exam --regret   # 第 2–4 阶段期末考，并算后悔度
pde-agent solve examples/stiff_ode.json   # 刚性的 Van der Pol 振子

# 稀疏数据同化与参数反演（v2.7 – v3.6.0，纯 numpy/scipy）
pde-agent assimilate --demo d --layout eccentric --seed 1 --agent --add 1   # 1D 诚实同化 agent：加密 LF → 建议补测 → 补测翻绿
pde-agent invert --demo inv                                                 # 稀疏读数反演热扩散系数 α 与 95% 区间
pde-agent assimilate --demo b --equation burgers --model-error 0.3 --compare # Burgers 单窗 vs 4 段滚动窗口
pde-agent assimilate --demo k --equation kolmogorov --sensors 256 --compare # 2D Kolmogorov 流：4D-Var 对照三个基线并判定
pde-agent eval --da --agent --gate                                          # 1D 同化 agent 门禁（0 假可信）
pde-agent eval --da --inversion --gate                                      # α 反演门禁（v3.4.1 起多进程约 1 分钟）
pde-agent eval --da --kolmogorov --gate                                     # 2D Kolmogorov 门禁（7/7 全赢基线、0 假可信）
pde-agent assimilate --demo rb --equation rayleigh_benard --compare           # 对流（v3.2.0）：只测浮力反推速度；v3.9.0 起另给大尺度环流、Nu、动能的分尺度判定
pde-agent eval --da --convection --gate                                     # 对流门禁：Ra 1e6 / 1e7 合成数据，0 假可信
pde-agent eval --da --convection --agent                                    # 对流 agent（v3.3.0）：需要时把 LF 加密到 128×65
pde-agent eval --da --convection --sensing                                  # 对流主动补测闭环（v3.5.0）：五种策略对照
pde-agent assimilate --demo a --equation wave --agent --sensors 6 --add 1      # 任意 1D 方程（v3.11.0）：波动方程，先判候选，按建议补一个传感器后可信
pde-agent assimilate kpp.json --obs sensors.csv --unknown D,r                 # 系数不确定（v3.12.0）：和初值一起反演，给 95% 区间
pde-agent assimilate p.json --obs sensors.csv --candidates "u_t = D*u_xx" "u_t + c*u_x = D*u_xx"   # 哪个方程更符合读数（v3.12.0）
pde-agent assimilate --demo gs --equation gray_scott --agent                  # 任意 2D 方程（v3.13.0）：Gray–Scott，只测 v，反推 u 并判定
pde-agent eval --da --calibration                                          # 可信判定校准（v3.7.0）：假可信率上界、可信召回率、风险–覆盖曲线
pde-agent assimilate --demo d --layout eccentric --seed 1 --agent --sensor-budget 2   # 按预算调度（v3.8.0）：加密还是补测，按每份预算的收益挑

# 下面这些需要大模型（见“接入大模型”）
pde-agent ask "在 [0,1] 上解 u_t = 0.01 u_xx，初值 sin(pi x)，两端为 0，算到 t = 1"
pde-agent curriculum --frontier --learn   # 让 agent 自己学会反应扩散、二维热方程、Burgers
pde-agent explore --learn --steps 10      # 自我探索新方程，并请大模型出一道新题
```

## 网页版

```bash
pde-agent app        # 打开 http://127.0.0.1:8765/
```

在浏览器里选一道课程题或自己填写题目，点“求解”就能看到解的图像、误差和 agent 试过的方法；也可以切到“用文字描述”，让大模型理解题目后再解（需要先设置好大模型，见“接入大模型”）。页面中间的“数学问答”可以问各种数学问题（用设置好的大模型回答，对话保存在浏览器里）；说“数值求解……”并给出方程和条件，大模型会把题目交给求解器，结果显示在上面的“求解”面板，之后还可以接着说“把精度提高到 1e-5 再解一次”（v1.5.0）。右边会先画出题目给的函数（精确解、初值或源项），改题目时跟着变。切到“常微分方程（组）”可以解 ODE：每行写一个方程（如 `y1' = y2`），填初值、终止时间、系数和可选的精确解；结果画出各分量的 y(t) 曲线（曲线用 scipy LSODA 画，圆点是 agent 的答案），下面列出终点的数值。课程里的 ODE 题也能直接选。“用一句话描述”也能写 ODE，例如“单摆 θ'' + sin θ = 0，θ(0) = 1，求 t = 10 时的角度”，大模型会把它化成一阶方程组。“方程类型”可以直接输入新名字，新方程要在“方程”一栏写出来（例如 `u_t = D*u_xx - r*u + f`），勾选“让大模型学一个新方法”后就能在网页上学。页面下方是自我探索（v2.5.0：选做几道题、要不要让大模型学新方法和出新题，点“开始探索”，表格是方法笔记）、经验记忆和已知方法。网页只在本机能打开，按 Ctrl+C 退出。

**“数据到结论”面板（v4.0.0）**：用一两句话写清楚这是什么系统、多大、边界怎样、传感器误差多大，再选一个 CSV 文件，点“开始”。大模型把描述变成方程、边界和单位；拿不准的地方会先问你，回答后接着算。结果是一份报告：结论（可信 / 候选 / 不可信）、场的图、它把描述理解成了什么、做了哪些单位换算、下一个传感器放哪、每一项检查。报告是单独一个网页文件，可以下载、离线打开、打印成 PDF，整个场也能下载成 `.npz`。需要先在“设置”里填好 API key。

**“稀疏同化”标签（v3.0.0 – v3.13.0）**：顶部导航切到“稀疏同化”即可交互体验无真值多保真同化。支持内置算例（1D 热方程、1D 黏性 Burgers、热方程 α 反演、2D Kolmogorov 流、Rayleigh–Bénard 对流，v3.11.0 起还有对流、波动、对流扩散、Fisher–KPP）或直接贴入任意一维时变方程的题目 JSON 与传感器 CSV 文本。v3.12.0 起可以填不确定的系数和候选方程；方程和读数对不上时，页面会列出最符合读数的改法。v3.13.0 起有 4 个通用二维算例（对流扩散、Fisher–KPP、Allen–Cahn、Gray–Scott），也可以贴自己的二维方程：每个未知量画低保真、同化结果和不确定度的热图。v4.0.0 起可以给预算：最多让 agent 自动补测几个传感器（内置算例）、最多算多久，它每一轮挑每份预算收益最大的做法。同化接口使用独立锁（v3.1.1），运行 2D 同化时不阻塞其他页面操作。

v3.6.0 起页面把同化当成一个过程来展示，而不只给结论：

- **agent 决策时间线**（读数 → 每一轮 → 判定 → 下一步 → 揭晓真值，每步可点开看原因）和**诊断表**（每个检查的当前值 / 门槛 / 是否通过 + 一句白话结论和下一步）。
- **对流四视图同步回放**：① 稀疏观测、② 物理预报 x^f、③ 观测修正 K(y − Hx^f)、④ 同化结果 x^a，共用时间轴（播放、单步、调速、拖动），点 EnKF 公式里的一项会高亮对应的图；④ 可以换成集合离散度（标明“不是真实误差”）或离最近传感器的距离，鼠标悬停读数。
- **曲线**：误差（揭晓后）、新息一致性、读数前后的集合离散度，正式判定所用的最后 25% 帧有底色；点曲线，图跳到那一刻。
- **盲测 → 揭晓真值**：揭晓后加上真值、误差图和误差曲线，并给 agent 事前的判定打分（判对了 / 假可信 / 偏保守 / 拒答正确）。
- **补测沙盒**：按 agent 建议补测，或在对流的 ① 图上直接点空地放传感器，重算后对比补测前后。
- 1D 有 x–t 时空图和某一时刻的 u(x) 曲线（±2σ 带）；Kolmogorov 是涡量四图；α 反演画剖面似然曲线和放大图，标出 95% 似然区间和 Fisher 区间。

![对流同化过程](docs/assim-convection.png)

![揭晓真值与曲线](docs/assim-reveal.png)

![α 反演的似然曲线](docs/assim-inversion.png)

**求解在单独的进程里跑（v2.2.0）**：点“求解”后，按钮下面会列出 agent 正在做的步骤（在哪个网格上解、误差估计多少、在验证什么）和已用时间，随时可以点“取消”。一次求解超过时间上限（默认 600 秒，`pde-agent app --timeout 秒数` 可改）会被强制停止，连同它启动的技能进程一起结束；求解期间网页的其他功能照常可用，刷新页面也能接着看进度。结果旁边写着时间花在哪里：特征分析、求解（其中没成功的方法）、验证、学习新方法。

页面是磨砂玻璃的外观（v2.0.1，v3.9.1 重做）：半透明白色面板叠在缓慢漂移的柔色光斑和 sin(πx)·sin(πy) 等值线上，误差用大号深色卡片突出；宽屏时左边的题目面板固定不动，“求解”按钮一直看得到；顶栏标出当前看到哪一节。跟随系统的浅色 / 深色、减弱动态效果和降低透明度设置，手机宽度也能用；全部样式写在页面里，不联网也能正常显示。

**在网页里选大模型、填 API key**：点右上角的“大模型”按钮，选 Claude 或 DeepSeek 和模型，粘贴 API key，点“保存”。以后每次打开网页（命令行也一样）都会自动用这里保存的选择和 key，不用再设置环境变量。key 保存在本机的 `~/.pde_agent/settings.json`（跟随 `--home` / `PDE_AGENT_HOME`），只有你的账户能读，页面上只显示开头和结尾几位；在同一个窗口里可以删除。

![网页版](docs/app.png)

## 基准评测

`pde-agent bench` 在 7 道有精确解的基准题上给方法打分，用来比较求解方法、检查 agent 选得好不好：

| 基准题 | 考什么 |
| --- | --- |
| `heat-decay` | 热方程，单个模态指数衰减 |
| `heat-stiff` | 热方程，高频模态瞬间衰减（刚性）：Crank–Nicolson 在粗网格上振荡，要加密到高频衰减干净 |
| `advection-smooth` | 对流，光滑波平移一个周期 |
| `advection-long` | 对流，传播 5 个周期，考验数值耗散和色散 |
| `wave-two-modes` | 波动方程，两个驻波模态叠加 |
| `poisson-2d` | 二维 Poisson |
| `burgers-cole-hopf` | 黏性 Burgers 方程，Cole–Hopf 精确解；没有内置方法，学会的技能可以在这里比 |

每个能解这道题的方法从分辨率下限（见“自我验证”）开始逐次加密，直到误差达到精度要求（默认 1e-3）。**方法的得分是达到精度那次求解的耗时**（重复 3 次取最快），也就是“如果事先知道该用多大网格”时的代价，最快的标 ★。然后用一个没有任何经验的 agent 解同一道题（不读也不写经验记忆，会加载学会的技能），看它最后用了哪个方法、整个过程（包括试错）花了最快方法的几倍时间。

```bash
pde-agent bench                                  # 全部基准题
pde-agent bench --problem heat-stiff --tol 1e-4  # 只跑一道题，换个精度
pde-agent bench --no-agent --json bench.json     # 只给方法打分，详细结果存成 JSON
pde-agent bench --ode                            # 改用 ODE 第 0、1 阶段的 16 道题
```

耗时是墙钟时间，换台机器会变，但同一台机器上方法之间的比较是可靠的。

## 评测

`pde-agent bench` 告诉 agent 精确解，所以抓不到实际使用中最要紧的错误：**假成功**，也就是 agent 说“达到精度”，真实误差却超了。`pde-agent eval` 专门测这个，还比较经验记忆有没有用（v2.1.0 重写，见下面“v2.1.0 修正的评测”）：

- **训练集 / 测试集分开**：训练集是课程表里带精确解的题（PDE 基础课和第 2–3 阶段 18 道、ODE 10 道）。测试集 27 道，每道标明它怎么和训练集错开：
  - **参数留出**（13 道）：练过的题族，没练过的参数；
  - **正则性留出**（9 道）：比训练集里任何题都不光滑（方波、激波、稀疏波、窄尖峰、边界层），训练集里没有一道带间断的题；
  - **分布外**（5 道）：更高频、更刚性。
- **去掉重复题**：每道题算一个数学指纹（去掉名字、描述和精确解，按求解器拿到的数据取值），和训练题相同的测试题不用。
- **藏起精确解**：测试题交给 agent 时去掉精确解（初值和边界数据照常给），agent 只能自己估计误差；解完再用藏起来的精确解打分。
- **三种经验模式**：**无经验**（每题读空经验、不写入）、**冻结**（只读训练集的经验，题目顺序不影响结果）、**在线**（从训练经验出发，边测边学）。评测时逐题核对：无经验组开始时经验必须是 0 条，冻结组的经验指纹不能变。都在临时目录、只用内置方法，不会动你自己的经验和技能。
- **假成功率** = 自称成功但真实误差超过精度的题数 ÷ 自称成功的题数；**保守失败** = 自称失败但其实达标。
- **经验收益**：和无经验比，只算两组都真正达标的题（便宜但错的答案不算省）。

```bash
pde-agent eval                    # PDE + ODE，约 1.5 分钟
pde-agent eval --only ode         # 只评测 ODE
pde-agent eval --seed 1           # 打乱测试顺序（只影响“在线”组）
pde-agent eval --gate             # 有假成功就返回 1（CI 每个 PR 都跑，发布前也跑）
pde-agent eval --json eval.json   # 逐题结果，带版本、运行环境、种子和测试顺序
pde-agent eval --parse            # 再加上中文自然语言解析评测（调用设置好的大模型）
pde-agent eval --parse-only --llm deepseek
```

v2.1.0 的结果（按列表顺序和 `--seed 1` 各跑一遍，无经验、冻结两组逐题一致）：

| 组 | 自报成功 | 真正达标 | 假成功 | 保守失败 | 求解次数 | 工作量 |
| --- | --- | --- | --- | --- | --- | --- |
| 无经验 | 23/27 | 23/27 | 0 | 4 | 130 | 1.10e9 |
| 冻结 | 23/27 | 23/27 | 0 | 4 | 133 | 1.28e9 |
| 在线 | 23/27 | 23/27 | 0 | 4 | 128 | 1.12e9 |

**没有假成功**。4 道保守失败是三道激波题和窄尖峰对流：答案其实达标，但残差检查在激波处过不了（激波专用验证在 v2.3.0）。

v2.3.0 的结果（激波题改用积分形式残差和熵条件验证后）：

| 组 | 自报成功 | 真正达标 | 假成功 | 保守失败 | 求解次数 | 工作量 |
| --- | --- | --- | --- | --- | --- | --- |
| 无经验 | 26/27 | 26/27 | 0 | 1 | 103 | 9.28e8 |
| 冻结 | 26/27 | 26/27 | 0 | 1 | 106 | 1.11e9 |
| 在线 | 26/27 | 26/27 | 0 | 1 | 101 | 9.57e8 |

三道激波题现在都是已验证，仍然**没有假成功**。剩下的一道保守失败是窄尖峰对流（`test/advection-spike`）：Lax–Wendroff 到网格上限 n = 4096 时估计误差 1.05e-3，略高于 1e-3（真实误差 3.0e-4），估计偏保守。**经验收益**：v2.3.0 时冻结组工作量曾是无经验的 1.57 倍（刚性 ODE 上省一半，长时间对流被训练题带偏）；**v3.4.1 修复探索排序后，PDE 冻结组工作量已降至无经验的 1.04 倍（在线组 1.05 倍）**，假成功仍为 0。

**中文自然语言解析**：`src/pde_agent/parse_fixtures.py` 里有 21 句中文题目描述和它们的正确理解（Poisson、热、对流、波动，二维，非零边界，给出精确解，Burgers 和反应扩散两个新方程，5 句 ODE）。评分看的是意思不是写法：方程类型、区域、终止时间、边界类型、系数要对，源项、初值、初速度、精确解在区域内取点比较，Dirichlet 边界值只比边界上的值；新方程要起新的类型名，并且算子和源项一起在测试函数上比较（改错反应项、丢掉非线性项都查得出来）；ODE 比较右端项、初值、终止时间和精确解，未知量可以换顺序。评分器自己也有测试：把正确答案的每个数学字段逐个改错（114 处），必须全部判错。云端没有 API key，这部分的测试用的是模拟大模型；用你自己的 key 跑 `pde-agent eval --parse` 就是真实成绩。

### 稀疏同化与参数反演评测门禁（v2.8.0 – v3.9.0）

v2.8.0 起新增了一套带隐藏真值的同化评测集（运行期同化入口严禁访问真值），CI 与发布流程全部纳入门禁：

```bash
pde-agent eval --da --gate              # 1D 热方程同化：假可信率、欠观测拒答、主动补测效率
pde-agent eval --da --agent --gate      # agent 自动调度（加密 LF vs 请求补测）与预算上限
pde-agent eval --da --inversion --gate  # 100 次噪声重复下 α 95% 区间覆盖率与近稳态拒答
pde-agent eval --da --burgers --gate    # 模型有误差时，滚动窗口优于单窗同化
pde-agent eval --da --kolmogorov --gate # 2D Kolmogorov 流（Re=1000）：7 题全赢基线、0 假可信
pde-agent eval --da --convection --gate # Rayleigh–Bénard（只测浮力）：合成 Ra 1e6 / 1e7，0 假可信、欠观测全拒
pde-agent eval --da --convection --data ~/pde_data/the_well/rayleigh_benard/data   # The Well 真数据（本机，需 .[well]）
pde-agent eval --da --convection --agent [--data …]   # v3.3.0：agent 需要时把 LF 加密到 128×65（慢，不进 CI）；--lf-n 128 固定网格
pde-agent eval --da --convection --closure smagorinsky --ra 1e8   # v3.4.0：高 Ra 时按真实 Ra 跑并加涡粘（默认 cap = 降 Ra）
pde-agent eval --da --convection --sensing                       # v3.5.0：补测闭环，五种补测策略对照（约 20 分钟）
pde-agent eval --da --calibration [--family heat kolmogorov convection]   # v3.7.0：随机校准集上的判定校准（heat 进 CI，全量约 17 分钟）
pde-agent eval --da --calibration --family generic --gate                 # v3.11.0：任意 1D 方程的通用判定（六种方程 240 题，4 核约 13 分钟；CI 跑每种 5 题）
pde-agent eval --da --equations --gate                                    # v3.12.0：系数区间覆盖率、写错的方程（688 题，4 核约 16 分钟；CI 跑短版）
pde-agent eval --da --plane --gate                                        # v3.13.0：任意 2D 方程，误差、判定、写错的方程（376 题，4 核约 44 分钟；CI 跑短版）
pde-agent eval --study                                                    # v4.0.0：20 段中文描述，用真实大模型建模（要 key；--reference 用标准答案代替）
pde-agent eval --study --flow --gate [--data …]                           # v4.0.0：对流从一句话和 CSV 走到判定，和专用算法比
pde-agent eval --da --schedule --gate                                     # v3.8.0：按预算调度 vs 固定规则 vs 只补测（1D 72 题，进 CI）
pde-agent eval --da --schedule --convection                               # v3.8.0：对流加密和补测各买到多少（8 题，约 35 分钟）
pde-agent eval --da --convection --scales                                 # v3.9.0：高 Ra 消融 + 分尺度判定校准（75 题，约 81 分钟）
```

全量门禁实测结果（截至 v4.0.0）：

| 门禁命令 | 最新实测结果 |
| --- | --- |
| `pde-agent eval --gate` | **26/27**，假成功 **0**（v3.4.1 后 PDE 冻结经验工作量 **1.04×** 无经验） |
| `pde-agent eval --da --gate` | 假可信 **0/9**，欠观测被拒 **12/12**，推荐传感器胜随机 **13/15** |
| `pde-agent eval --da --agent --gate` | 假可信 **0/9**，最多 **3 轮**（自动加密 LF 21/24） |
| `pde-agent eval --da --burgers --gate` | 模型有误差时滚动窗口赢 **11/12** |
| `pde-agent eval --da --inversion --gate` | 95% 区间覆盖率 **98%**，近稳态判不可辨识 **4/4**（v3.4.1 起多进程约 1 分钟，已进 CI 与发布门禁） |
| `pde-agent eval --da --kolmogorov --gate` | **7/7** 全赢纯 LF / 插值 / LF-Gappy POD，假可信 **0/1**，欠观测拦下 **4/4**，最慢 **4.84 秒/帧**（中位涡量 0.495 vs LF 0.824 / 插值 0.890 / POD 0.979；中位速度 0.275 vs LF 0.540） |
| `pde-agent eval --da --convection --gate`（v3.2.0，合成数据，加 `--ra 1e6 1e7 1e8`） | 速度误差 **10/10** 赢纯 LF，假可信 **0/1**，欠观测拦下 **3/3**；中位速度误差 Ra 1e6 **0.44**（LF 1.56）、1e7 0.76（LF 1.04）、1e8 0.78（LF 1.37）；高 Ra 拒答 **100%**；最慢 1.93 秒/帧 |
| `pde-agent eval --da --convection --agent`（v3.3.0，合成 Ra 1e6，256×129 真值，不进 CI） | 均匀 126 传感器：64×33 误差 0.282（候选）→ 加密到 128×65 后 **0.058（可信）**；均匀 64 传感器：0.469（拒答）→ **0.230（候选）**；4 道有空洞或欠观测的题不加密、直接请求补测；**6/6** 全赢三个基线，假可信 **0/1**；云端 4 核总耗时 971 秒，最慢 15.8 秒/帧 |
| `pde-agent eval --da --convection --sensing`（v3.5.0，合成 Ra 1e6，12 布局 × 补 4 点，不进 CI） | 五种策略对照：几何空洞最优（平均误差 0.561 → **0.459**，中位 **0.408**，7/12 最佳），速度方差次之（0.470），随机基本无效（0.552）；补测后 **0 假可信** |
| `pde-agent eval --da --calibration`（v3.7.0，随机校准集，和评测题不重复；heat 部分进 CI） | 1D 热方程 400 题：假可信 **0/133**（95% 上界 **2.2%**），可信召回 40%，99.2% 的题真值 ≤ 2 × 估计；2D Kolmogorov 24 题：0 可信，修掉“有空洞也给候选”后候选 **6/6** 合格；对流 32 题：可信 2（0 假，题太少定不了比例）、候选 5/5 合格，误差估计偏保守（真值最多超估计 3%）。判定时间窗：1D 整个时空场、Kolmogorov 最后一个 4D-Var 窗口、对流最后 25% 的帧，现在每个判定都写明 |
| `pde-agent eval --da --calibration --family generic --gate`（六种 1D 方程 240 题；CI 跑每种 5 题） | v3.12.0：可信 **105**，假可信 **0**（95% 上界 **2.8%**），召回 51%；**227/240** 赢过低保真和插值（Fisher–KPP 只有 31/40）。v3.11.0 的旧规则：一批题 124 道可信、0 道假；再换一批 120 道可信、**1 道假**，所以 v3.12.0 收紧了规则 |
| `pde-agent eval --da --equations --gate`（v3.12.0，688 题；CI 跑短版） | 95% 区间覆盖率：合计 409/440 = 93.0%，8 种方程里 7 种在 90%–96%，Robin 边界 34/40（换种子加跑 400 道是 94.3%）；写错的方程指出 **224/240**，判可信 **0**；系数未知时可信 47/128，假可信 **0** |
| `pde-agent eval --da --plane --gate`（v3.13.0，五种 2D 方程 376 题；CI 跑短版） | 方程写对的 200 题：**198** 题同时赢过低保真和插值，可信 **88**，假可信 **0**（95% 上界 3.3%），召回 56%；写错的 176 题指出 **169**，判可信 **0**；另有 1 题网格分辨不了、没算完，所以整套跑这条门禁会报没通过 |
| `pde-agent eval --study --reference --simulated 6 --gate`（v4.0.0，20 段中文描述的标准答案；CI 跑每题 1 组） | 该建模的 15 段都建对、该问的 5 段都问到；13 道题各 6 组模拟读数走完全程：可信 **50/78**，假可信 **0**。去掉 `--reference` 才会用真实大模型，需要 key |
| `pde-agent eval --study --flow --reference --gate`（v4.0.0，对流从一句话到判定，不进 CI） | **没有跑**（v4.0.0 按要求跳过）；4 核约 1 小时。加 `--data` 用 The Well 的数据 |
| `pde-agent eval --da --schedule --gate`（v3.8.0，1D 72 题，每题最多补 3 个传感器，进 CI） | 按预算调度：可信 **49**、假可信 **0**、用传感器 **43** 个（每个可信 0.88 个）；固定规则（先加密到收敛再补测）：可信 49、用传感器 102 个；只补测：可信 25、用传感器 166 个。代价：调度把补了也到不了可信的传感器省下来，72 题里 67 题真值在容差内（固定规则 72 题），没到的都判为候选或拒答 |
| `pde-agent eval --da --schedule --convection`（v3.8.0，合成 Ra 1e6 8 题，不进 CI） | 加密 64×33 → 128×65：误差估计 ×0.28（覆盖全域，真值 ×0.12，4 题里 3 题变可信）/ ×0.73（有空洞，真值 ×0.59），耗时约 12 倍；补 1 个几何空洞传感器 ×1.01 / ×1.10，补 2 个 ×0.92 / ×0.93；0 假可信。对流上算力远比 1–2 个传感器划算 |
| `pde-agent eval --da --convection --scales`（v3.9.0，合成 Ra 1e6 / 1e7 / 1e8，75 题，不进 CI；分尺度假可信进对流 CI 门禁） | LF 按真实 Ra 跑的 33 题：整个速度场可信 4、大尺度环流可信 **6**、Nu 可信 **11**，**0 假可信**；动能最多判候选（集合分析压低速度幅度）；LF 降了 Ra 或加了涡粘的 42 题一律拒答（不加这条规则时 Nu、动能各有 1 道假可信）。消融：Ra 1e6 瓶颈是 LF 网格（128×65 速度误差 0.5 → 0.08–0.19）；Ra 1e7 在 128×65 上按真实 Ra 跑速度仍 0.83–0.87；Ra 1e8 所有配置速度 ≥ 0.74；传感器 64 → 128 在哪个 Ra 都不是瓶颈 |

**The Well 真数据（v3.2.1，在 Mac 上用原生 arm64 Python 跑，总耗时 180 秒）**：`pde-agent eval --da --convection --data ~/pde_data/the_well/rayleigh_benard/data`。用的是 test 目录下的文件，每个 Ra 取 5 条轨迹，各放 128 和 64 个均匀传感器，另加 2 道欠观测题，共 12 道。

| Ra | 题数 | EnKF 速度误差（中位） | 纯 LF | LF-Gappy POD | 可信 | 拒答（非可信） | 其中不可信 | 假可信 | 没算完 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1e6 | 12 | **0.480** | 1.364 | 1.089 | 0% | 100% | 75% | **0** | 0 |
| 1e8 | 12 | **0.986** | 1.230 | 1.094 | 0% | 100% | 100% | **0** | 1 |

- **速度**：EnKF 赢纯 LF 21/24；三个基线全赢只有 8/24，没全赢的题主要输在浮力：有几道题直接插值浮力反而更准。
- **判定**：假可信 0，欠观测 4/4 被拒，最慢每帧 1.50 秒。
- **没算完的一道**：Ra 1e8、16 个传感器的那道，低保真整体发散，按拒答计。这就是 v3.2.1 修的那道卡住的题。
- **为什么没有一题判可信**：真数据是 512×128 的谱方法 DNS，羽流和边界层很细，64×33 的 LF 画不出来。Ra 1e6 上真实速度误差多数超过判可信要求的 0.25，Ra 1e8 的 LF 还要降 Ra 运行，所以全部拒答（Ra 1e6 有 3 道判候选），是如实拒答。

**v3.3.0 agent 模式（同一批真数据，`--agent`，总耗时 1089 秒）**：agent 在传感器覆盖全域但不可信时把 LF 加密到 128×65，再交回自己判定最好的一轮。

| Ra | 题数 | EnKF 速度误差（中位） | 纯 LF | LF-Gappy POD | 可信 | 候选 | 假可信 | 没算完 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1e6 | 12 | **0.480** | 1.232 | 1.261 | **2 道** | 2 道 | **0** | 0 |
| 1e8 | 12 | **0.986** | 1.230 | 1.094 | 0 | 0 | **0** | 1 |

- **第一次在真数据上判出可信**：Ra 1e6、126 个均匀传感器的两条轨迹，真实速度误差 0.036 和 0.064（估计 0.070、0.207）。
- 加密不是每题都有用：10 道全覆盖题里 5 道交回 128×65 的答案，5 道细网格按判定更差，交回 64×33。
- Ra 1e8 的 128×65 也只能按 Ra 2.4e7 跑，固定用 128×65 时中位误差 1.17，比 64×33 的 0.99 差，还有 4 道发散，所以 agent 在 Ra 1e8 不加密。
- 每帧最慢 12.4 秒，约是 64×33 的 10 倍，所以 CI 门禁仍用 64×33。

**v3.4.0 Ra 1e8 的尝试（云端合成数据）**：给低保真加 Smagorinsky 涡粘后，它能按真实 Ra 1e8 稳定运行。但在每一组对比里误差都比降 Ra 大，比如 64×33、128 个传感器时是 0.92 对 0.79，128×65 时是 0.92 对 0.76。传感器加到 512 个、收紧局地化后，最好也只到 0.52，离判可信要求的 0.25 很远，新息一致性约 4，说明低保真模型本身跟不上。所以默认仍是降 Ra，涡粘作为 `closure` 选项保留。Ra 1e8 要判出可信，大概需要 256×129 以上的低保真。

**v3.5.0 对流补测闭环（云端合成数据，Ra 1e6）**：12 种稀疏布局（均匀 16 个、偏心 64 个、遮挡 64 个、均匀 32 个，各 3 个种子），每种策略补 4 个浮力传感器，从隐藏真值读数后重算，判定帧速度误差取两个滤波种子的平均：

| 策略 | 平均误差 | 中位误差 | 赢不补测 | 赢随机 | 最好 |
| --- | --- | --- | --- | --- | --- |
| 不补测 | 0.561 | 0.575 | – | 6/12 | 1 |
| 随机 | 0.552 | 0.540 | 6/12 | – | 0 |
| 几何空洞 | **0.459** | **0.408** | 9/12 | 8/12 | **7** |
| 速度集合方差 | 0.470 | 0.455 | **10/12** | **10/12** | 3 |
| 预期速度不确定度下降 G(s) | 0.500 | 0.479 | 7/12 | 9/12 | 1 |

G(s) 是按集合协方差算的“补一个浮力传感器能消掉多少速度不确定度”，理论上最直接，但它没能预测哪些点真正有用：几何空洞的点 G 更低，效果却更好（这些点落在离板 5% 处，正好在热边界层边缘，羽流从那里出发）。所以 agent 默认按几何空洞建议，G 留作选项（`options["sensing"]`）。补 4 个传感器后没有一道题翻成可信，也没有假可信。

## 多人共享经验

几个人可以共用一个“经验中心”：每个人的 agent 解完题都会把记录传上去，同时下载别人的记录。这样大家挑方法、猜网格大小用的是所有人的经验。

**1. 管理员：在一台大家都能访问的服务器上运行经验中心**（需要 Python 3.10+，不用装大模型 SDK）

```bash
pip install "pde-agent @ git+https://github.com/jayden-dong411/pde-agent-2026"
pde-agent hub add-member 小明        # 每个成员一个令牌，只显示一次，发给他本人
pde-agent hub add-member 小红
pde-agent hub serve --host 0.0.0.0 --port 8800
```

数据在 `~/.pde_agent_hub`（`--data` 或 `PDE_AGENT_HUB` 可以改）。`pde-agent hub members` 可以查看成员和各自上传的数量，`pde-agent hub remove-member 小明` 会让他的令牌立即失效。

令牌会随每个请求发出，所以对外开放时请在前面加 HTTPS。最省事的是用 [Caddy](https://caddyserver.com)，把域名解析到服务器后，Caddyfile 只需要两行：

```
pde.example.com {
    reverse_proxy 127.0.0.1:8800
}
```

这时经验中心用 `--host 127.0.0.1` 启动即可，大家的地址就是 `https://pde.example.com`。

**2. 成员：在网页里连上**

打开 `pde-agent app`，点“经验记忆”旁边的“共享经验”，填上地址和令牌，点“保存并同步”。以后打开网页时和每次求解后都会自动同步。命令行可以用 `pde-agent sync --url https://pde.example.com --token pdeh_…`，第一次成功后地址和令牌会被记住，之后直接 `pde-agent sync`。

**会共享什么**：题目类别和表达式、试过的方法、网格、误差和计算量。**不会共享**：API key、大模型学会的新方法的代码（别人的代码不会在你的电脑上运行；只认识你自己也有的方法）、数学问答。经验中心会检查每条记录的格式，不合格的直接拒收。别人的记录存在本机的 `shared_experience.jsonl`，断开经验中心以后仍然会用。

## 从描述和 CSV 到报告（v4.0.0）

```bash
pde-agent study readings.csv "一块 40 cm × 20 cm 的铝板，左边一直保持 100 °C，右边 20 °C，上下两边包着隔热棉，\
铝的热扩散系数 0.97 cm²/s，一开始整块板 20 °C。误差 0.5 °C，坐标是毫米、时间是分钟。" --report out
```

- **CSV**：第一行是表头。可以一行一个读数（位置、时间、数值），也可以一列一个传感器（描述里说清楚每一列装在哪）。
- **大模型只负责读懂描述**，把方程、系数、边界、单位和每一列的含义填进一张表。单位换算、量纲核对、传感器在不在区域里、读数的大小和边界对不对得上，都由程序检查；表填错了会退回去让它改。
- **拿不准就问**：没说边界、时间单位不清楚、给了两个互相矛盾的数值，都会先问，不会猜。在终端里直接回答，或者写进描述、加 `--answer "问题=答案"` 再运行。
- **没有求解器也能算**：一维、二维（周期或带壁面）和上下壁面之间的不可压流动，直接按方程文字求解；这些都装不下的一维方程，才请大模型现写一个求解器，通过考试才用。
- `--plan-only` 只看它把描述理解成什么题目，不计算；`--seconds` 限制计算时间。
- 退出码：0 可信，2 候选，1 不可信或没算成，3 有问题要先回答。

自己写题目 JSON 也能用这一版的新边界：二维方程写 `"boundary": "box"` 和 `"walls": {"x": ["value 100", "value 20"], "y": ["flux 0", "flux 0"]}`（每个方向先写坐标小的一边；`flux` 是沿坐标轴正方向的导数，0 就是绝热；没写的方向按周期算）；流动写 `"boundary": "channel"`，`walls` 按未知量写下板和上板。

## 在 Python 里用



```python
from pde_agent import PDEAgent, PDEProblem

agent = PDEAgent()  # 经验和技能存在 ~/.pde_agent，可以用 PDE_AGENT_HOME 改
problem = PDEProblem(
    kind="heat", domain=[(0, 1)], t_final=0.5,
    coefficients={"alpha": 0.1}, initial="sin(pi*x)",
)
report = agent.solve(problem, tol=1e-4)
print(report.summary())   # 方法、网格、误差、求解次数
u = report.result.u       # 终止时刻的解，网格是 report.result.grid
```

常微分方程组用 `ODEProblem`，未知量写成 `y1, y2, …`：

```python
from pde_agent import ODEProblem

vdp = ODEProblem(rhs=["y2", "mu*(1 - y1**2)*y2 - y1"], initial=["2", "0"], t_final=100,
                 coefficients={"mu": 1000})
report = agent.solve(vdp, tol=1e-3)
print(report.choice())    # 题目特征：刚性……按特征估计 ode.bdf 最省
print(report.result.u)    # t_final 时刻的 [y1, y2]
```

同化底座（v2.6.0）：要中间时刻的快照、限制时间步、从数组初值重启：

```python
import numpy as np

problem = PDEProblem(kind="heat", domain=[(0, 1)], t_final=1.0, coefficients={"alpha": 0.1},
                     initial="sin(pi*x)")
report = agent.solve(problem, tol=1e-4, options={"save_times": [0.25, 0.5], "dt_max": 0.01})
report.result.snapshot_times   # [0.25, 0.5]
report.result.snapshots        # 每个时刻一个数组，网格和 report.result.grid 相同

# 初值可以是网格节点上的数组（默认等距铺满区域；也可以用 initial_x 给节点坐标），按分段线性插值到求解网格
restart = PDEProblem(kind="heat", domain=[(0, 1)], t_final=0.5, coefficients={"alpha": 0.1},
                     initial=report.result.snapshots[-1])
```

稀疏数据同化（v2.7.0，一维热方程）：低保真粗解 + 稀疏带噪传感器 + 方程，重构细网格上的时空场：

```bash
pde-agent assimilate --demo demo --compare          # 生成一组演示题（真值隐藏），四种方法对照，并用真值打分
pde-agent assimilate demo/problem.json --obs demo/sensors.csv --out field.npz
```

```python
from pde_agent import observation
from pde_agent.assimilate import assimilate

obs = observation.load("sensors.csv")      # 表头 x,t,value[,sigma]
result = assimilate(problem, obs, "mfvar", lf_coefficients={"alpha": 0.075})
result.u          # u[时间层, 位置]，网格是 result.times × result.x
```

`problem` 给出方程、系数、边界值和一个初值的猜测（低保真模型从它出发）；真正的初值不需要知道，由传感器和方程定出来。

任意一维时变方程（v3.10.0，v3.11.0 起有通用三态判定）：没有专用算法的方程自动用通用集合平滑，只要技能库或内置方法里有能解它的求解器；没有时加 `--learn` 让大模型先写一个：

```bash
pde-agent assimilate --demo a --equation advection --compare          # 周期对流，3 个传感器：集合平滑对照插值和纯低保真
pde-agent assimilate kpp.json --obs sensors.csv --agent --learn       # 新方程：先学会求解器，再同化（需要大模型 key）
```

```python
report = PDEAgent().assimilate(problem, obs)   # problem.kind 可以是任何有求解器的一维时变方程
report.result.u, report.std()                  # 重构场和集合标准差
report.text()                                  # 通用判定（v3.11.0）：误差估计、留出传感器、读数拟合、求解器的空间 / 时间误差
```

系数不确定、怀疑方程写错、两端不是固定值（v3.12.0，一维时变方程）：

```python
from pde_agent.equation_check import compare_equations

report = PDEAgent().assimilate(problem, obs, unknown=["D", "r"])   # 题目里的 D、r 只当猜测值
report.estimate.text()    # 每个系数的估计值、95% 区间，或“不可辨识”
report.equation.state     # ok / wrong（方程和读数对不上）/ blind（读数分辨不了）/ unchecked
report.equation.reasons   # wrong 时：最符合读数的改法和改后的数值

print(compare_equations(problem, obs, ["u_t = D*u_xx", "u_t + c*u_x = D*u_xx"]).text())
```

任意二维方程（v3.13.0，周期边界、光滑解；可以是几个未知量的小方程组，只测其中一个）：

```python
problem = PDEProblem(
    kind="my_pattern", domain=[(0, 1), (0, 1)], t_final=6.0, boundary="periodic", components=("u", "v"),
    coefficients={"A": 0.002, "B": 0.001, "F": 0.04, "k": 0.06},
    equation="u_t = A*(u_xx + u_yy) - u*v^2 + F*(1 - u); v_t = B*(v_xx + v_yy) + u*v^2 - (F + k)*v",
    initial="0.6 + 0.1*sin(2*pi*x); 0.25 + 0.1*cos(2*pi*y)")   # 背景初值：每个未知量一个公式，或数组 [未知量][y][x]
obs = ObservationSet(coords, values, times, sigma, variables=("v",))   # coords: [读数, (x, y)]
report = PDEAgent().assimilate(problem, obs)
report.result.u           # [时间, 未知量, y, x]
```

判可信之前会自动检查方程：读数要求改方程就拒答，方程写错了也看不出来就最多判候选。边界写 `"boundary": "neumann"`（`boundary_value` 是朝外的法向导数）或 `"boundary": "robin", "robin": [k左, k右]`（`u_n + k·u = boundary_value`）。

可信判定和补测建议（v2.8.0）：

```python
from pde_agent.identifiability import assess

result, verdict, post = assess(problem, obs, tol=0.1, lf_coefficients={"alpha": 0.075})
print(verdict.text())   # VERIFIED / CANDIDATE / UNVERIFIED，以及理由和证据
```

```bash
pde-agent assimilate --demo d --layout eccentric --seed 1 --add 1   # 偏心布点被拒 → 按建议补第 7 个 → 可信
pde-agent eval --da --gate                                          # 同化评测：假可信率、欠观测拒答、补测建议
```

交给 agent（v3.0.0）：它自己判断该加密低保真模型还是该请求补测，有轮数预算；网页导航栏的“稀疏同化”标签可以画图、模拟补测：

```bash
pde-agent assimilate --demo d --layout eccentric --seed 1 --agent --add 1   # LF 加密 → 信息不足，建议补测 → 补测后可信
pde-agent eval --da --agent --gate                                           # agent 调度下的同化评测：0 假可信、不超预算
```

```python
report = PDEAgent().assimilate(problem, obs, tol=0.1, budget=3)
report.state, report.action      # verified / candidate / unverified；done / request_sensor / model_mismatch / out_of_budget
report.recommendation            # 需要补测时：下一个传感器的位置和补测后的预测误差
report.result.u, report.std()    # 重构场和后验标准差
```

按预算调度（v3.8.0）：给 agent 计算秒数和还能补的传感器个数，它每轮把“加密 LF”和“补一个传感器”都估一遍（预计把误差估计降到多少、花多少秒和几个传感器），挑每份预算收益最大的一步；默认目标是“可信”，补了也到不了可信的传感器不花：

```bash
pde-agent assimilate --demo d --layout eccentric --seed 1 --agent --sensor-budget 2   # 估出补 x = 0.88 比加密划算 → 补 1 个 → 可信
pde-agent assimilate --demo d --agent --seconds 30 --sensor-budget 3 --goal error     # 目标改成误差最低：传感器用到底
pde-agent eval --da --schedule --gate                                                 # 72 题三种策略对照（进 CI，约 2 分钟）
pde-agent eval --da --schedule --convection                                           # 对流：加密和补测各买到多少（约 35 分钟）
```

```python
from pde_agent.da_budget import Budget
report = PDEAgent().assimilate_on_budget(problem, obs, tol=0.1, budget=Budget(seconds=60, sensors=3), measure=read_sensor)
report.state, report.action, report.spent   # 判定、下一步、实际花掉的秒数和传感器
report.rounds[0].options                     # 每轮估过的选项：预计误差、花费、每份预算的收益
```

二维 Kolmogorov 流（v3.1.0）：128² 真值藏起来，同化器只用自己的 64² 模型、32² 偏 Re 的低保真和稀疏涡量传感器；网页“稀疏同化”标签选“2D Kolmogorov 流”可以看热图：

```bash
pde-agent assimilate --demo k --equation kolmogorov --sensors 256 --compare   # 4D-Var vs LF / 插值 / Gappy POD，再判定
pde-agent eval --da --kolmogorov --gate                                        # 7 道 2D 题：全赢基线、0 假可信、欠观测全被拒
```

```python
from pde_agent.kolmogorov_da import assimilate_kolmogorov
r = assimilate_kolmogorov(problem, obs, "mfvar", {"Re": 666.7}, verify=True)
r.w, r.info["verdict"]      # 每帧涡量场 w[帧, y, x]；末窗三态判定、留出估计误差、补测建议 (x, y)
```

Rayleigh–Bénard 对流（v3.2.0 – v3.3.0）：只给稀疏带噪浮力读数，LF-EnKF 跨变量反推速度场；`v3.3.0` 起 agent 覆盖全域但不可信时按轮把 LF 加密到 128×65，并交回判定最优的一轮：

```bash
pde-agent assimilate --demo rb --equation rayleigh_benard --compare   # 只测浮力，EnKF 对照纯 LF / 插值 / Gappy POD
pde-agent assimilate --demo rb --equation rayleigh_benard --agent     # agent 按需加密 LF（64×33 → 128×65）
pde-agent eval --da --convection --data ~/pde_data/the_well/rayleigh_benard/data --agent   # The Well 真数据
```

```python
from pde_agent.convection_da import assimilate_convection
r = assimilate_convection(rb_problem, obs, "mf_enkf", {"lf_n": 128}, verify=True)
r.b, r.u, r.v, r.info["verdict"]   # 每帧浮力与速度场 (nx, ny)；末段三态判定与补测建议 (x, y)
# 或交给 agent 自动决定是否加密 LF：
report = PDEAgent().assimilate(rb_problem, obs, budget=3)
```

参数反演、Burgers 和滚动窗口（v2.9.0）：

```bash
pde-agent invert --demo inv                    # 从稀疏读数反演热扩散系数 α：估计值、95% 似然区间、Fisher 区间
pde-agent invert --demo inv --steady           # 只在近稳态时段取读数：报告“近稳态采样，α 不可辨识”
pde-agent assimilate --demo b --equation burgers --model-error 0.3 --compare   # Burgers：单窗口 vs 滚动 4 段
pde-agent eval --da --inversion                # 100 次噪声重复下 α 区间的覆盖率
pde-agent eval --da --burgers --gate           # 模型有误差时，滚动窗口要比单窗口误差低
```

```python
from pde_agent.inversion import invert_alpha
from pde_agent.burgers_da import assimilate_burgers, rolling

inv = invert_alpha(problem, obs)       # problem.coefficients["alpha"] 只是猜测值
inv.alpha, inv.interval, inv.state     # 估计、95% 区间、identified / weak / unidentifiable
result = rolling(burgers_problem, obs, windows=4, lf_coefficients={"nu": 0.06})
```

接上大模型：

```python
from pde_agent.llm import ClaudeBrain, DeepSeekBrain

agent = PDEAgent(brain=DeepSeekBrain())   # 或 ClaudeBrain()
report = agent.ask("求解反应扩散方程 u_t = 0.5 u_xx - 2u ……")
```

## 代码结构

```
src/pde_agent/
  problem.py      问题描述（JSON 可存），表达式安全解析
  ode.py          常微分方程组题型，Jacobian，刚性比估计
  equations.py    已知方程的符号算子 L(u)，制造解，方程文字的解析和比对
  solvers/        内置数值方法（统一的网格和结果格式；ode.py 是 ODE 方法，conservation.py 是激波捕捉，pinn.py 是 PINN）
  verify.py       误差、收敛阶、Richardson 估计，网格分辨率下限
  crosscheck.py   验证的三种状态；没有精确解时的交叉验证：残差抽查，积分形式残差和熵条件（有间断时），质量和能量漂移，ODE 独立积分
  contract.py     结果契约：网格坐标、返回时间、边界值、初值和初速度
  memory.py       经验记忆：方法排序、网格预测
  skills.py       技能库：静态检查、考试、安装和加载（代码哈希，改了就重考）
  sandbox.py      技能进程：最少的环境变量（没有 API key）、CPU / 内存 / 写文件限制、超时、安全的结果格式
  jobs.py         网页的求解任务：子进程、进度、硬超时、取消
  agent.py        主循环：选方法、求解、验证、加密、记忆、学习
  llm.py          大模型（Claude、DeepSeek）：理解自然语言问题、编写和修复新求解器
  features.py     题目特征和按特征估计方法代价（再用相近题的实测修正）
  curriculum.py   课程表
  explore.py      自我探索：难度阶梯、跳级找边界、方法笔记、大模型出新题
  benchmark.py    基准题和评分
  evaluation.py   评测：假成功率、留出测试题、去重、三种经验模式、经验收益、CI 门槛
  parse_fixtures.py  中文题目描述和正确理解（解析评测用）
  app.py          网页版的本地服务
  settings.py     网页里保存的大模型选择、API key 和经验中心
  hub.py          经验中心服务（多人共享经验）
  cloud.py        和经验中心同步
  observation.py  稀疏传感器读数、观测算子、按传感器切分
  assimilate.py   热方程的多保真同化（低保真、插值、Gappy POD、多保真变分同化）
  identifiability.py  同化结果的三态判定（后验、奇异值谱、留一传感器）
  active_sensing.py   下一个传感器放哪
  inversion.py    从稀疏读数反演热扩散系数 α，似然区间和 Fisher 区间
  burgers_da.py   黏性 Burgers 的多保真变分同化（Gauss–Newton）和滚动窗口
  ensemble_da.py  任意一维时变方程的通用同化：集合平滑器，只调用求解器；挑求解器和网格
  generic_verdict.py  不看方程的三态判定：留出传感器、集合离散度、求解器误差；阈值在这里
  generic_exam.py 通用判定的六类考题（四类定阈值，两类只考试）
  lines.py        直接读方程文本的一维求解器（v3.12.0）
  parameters.py   任意系数和初值一起反演，95% 区间（v3.12.0）
  equation_check.py  判可信前检查方程写没写错，候选方程比较（v3.12.0）
  equation_exam.py   系数反演和写错的方程的考题（v3.12.0）
  planes.py       直接读方程文本的二维求解器（周期或带壁面，谱配点 + ETDRK4，v3.13.0、v4.0.0）
  plane_da.py     任意二维方程的同化、判定证据、方程检查和补测建议（v3.13.0）
  plane_exam.py   二维考题：五种方程、十一类写错（v3.13.0）
  units.py        单位：解析、换算、量纲核对（v4.0.0）
  study.py        从描述和 CSV 到题目：大模型填表，代码换算单位、核对量纲、拿不准就问（v4.0.0）
  study_fixtures.py  20 段中文描述和标准答案；按方程生成的模拟读数（v4.0.0）
  report.py       一份能离线打开的网页报告（v4.0.0）
  flows.py        直接读方程文本的上下壁面之间不可压流动求解器（v4.0.0）
  flow_da.py      任意这类流动的同化和判定（v4.0.0）
  flow_exam.py    流动的验收：只给一句话和 CSV，打分时才打开全场（v4.0.0）
  da_budget.py    计算时间和传感器的预算调度（v3.8.0，v4.0.0 起所有方程）
  exam_skills/    考题用的三个求解器（对流扩散、Fisher–KPP、Burgers），通过了技能考试
  trajectories.py 从许多初值成批求解，并给出中间时刻的场（技能不支持快照时分段接着算）
  da_agent.py     诚实同化 agent：加密 LF 还是请求补测，预算，同化经验
  kolmogorov.py   二维周期 Kolmogorov 流：numpy FFT 伪谱求解器、同化模型（IF-RK3）和它的精确伴随
  kolmogorov_da.py  二维稀疏同化：4D-Var（L-BFGS）滚动窗口、LF / 插值 / Gappy POD 基线、留出重拟合 + 覆盖的三态判定
  boussinesq.py   二维 Boussinesq 对流（Rayleigh–Bénard）求解器：x Fourier、y 非均匀二阶差分、CN + 变步长 AB2，可成批跑集合
  the_well.py     读 The Well 的 rayleigh_benard HDF5（可选依赖 h5py）：参数、帧、自动识别 Chebyshev y 节点；写同格式的合成小文件
  convection_da.py  对流稀疏同化：只测浮力，LF 集合卡尔曼滤波反推速度；LF / 插值 / Gappy POD 基线；留出折 + 集合离散 + 一致性的三态判定；每帧预报 / 修正 / 离散度 trace
  convection_sensing.py  对流主动补测闭环（v3.5.0）：五种补测策略（几何空洞、速度方差、G(s) 与 EnSRF 虚拟同化顺序选点等）
  da_exam.py      同化考题：隐藏真值（热方程精确级数、Burgers 的 Cole–Hopf 精确解、128² Kolmogorov 流、The Well 或合成对流文件）
  da_eval.py      同化评测：假可信、补测建议、α 覆盖率、滚动窗口、对流的 Ra 校准曲线
  templates/      技能模块示例（反应扩散方程）、网页
```

## 接入大模型

只有“理解自然语言”和“写新求解器”用到大模型。数值求解、验证、选方法都在本地，不联网也能用。现在支持 Claude 和 DeepSeek，用 `--llm` 选：

```bash
export DEEPSEEK_API_KEY=...   # 在 https://platform.deepseek.com/api_keys 创建
pde-agent --llm deepseek ask "在 [0,1] 上解 u_t = 0.01 u_xx，初值 sin(pi x)，两端为 0，算到 t = 1"
pde-agent --llm deepseek --model deepseek-v4-pro curriculum --frontier --learn   # 换成更强的 pro 模型
```

也可以不用环境变量，直接在网页的设置窗口里选模型、填 key（见“网页版”）。网页上以设置窗口里保存的为准；命令行出题或学习时，写了 `--llm` / `--model` 就用写的，没写就用网页里保存的，都没有时自动选择（不写 `--llm` 时，只设置了 `DEEPSEEK_API_KEY` 就用 DeepSeek，否则用 Claude）。key 先用网页里保存的，没有保存才用环境变量。

DeepSeek 解析题目时使用 low 思考强度和 16,384 tokens 预算；写求解器时使用 high 和 131,072 tokens。思考过程也占生成预算。遇到长度截断时，最多自动重试一次，提高预算并改用 low，从完整对话重新生成。JSON 格式修复仍最多尝试 3 次，所以一次调用最多发起 4 次生成请求。

网页和命令行把 DeepSeek 请求统计写入经验目录中的 `deepseek_requests.jsonl`（默认 `~/.pde_agent/deepseek_requests.jsonl`，也跟随 `--home` / `PDE_AGENT_HOME`）。记录包含预算、用量、结束原因、耗时和请求 ID，不含 Key、题目、代码或思考正文。旧程序需要重启后才能使用这些改动。

| | Claude | DeepSeek |
| --- | --- | --- |
| 安装 | `pip install -e ".[llm]"` | `pip install -e ".[deepseek]"` |
| API key | 网页设置窗口，或环境变量 `ANTHROPIC_API_KEY` | 网页设置窗口，或环境变量 `DEEPSEEK_API_KEY` |
| 默认模型 | `claude-opus-5-5` | `deepseek-flash`，需要更强的可以用 `--model deepseek-v4-pro` |
| 回复格式 | 结构化输出，JSON 一定符合格式 | JSON 输出模式，本地再按格式检查，不合格就让它重写，最多 3 次 |
| 其他 | 开启服务端 fallback：模型拒绝请求时，API 在同一次调用里换模型重试（不需要可以在 `llm.py` 里去掉） | 开启思考模式 |

不管哪个模型写的求解器，都要通过同样的静态检查和制造解考试才能入库；技能旁边的 `.json` 文件记录了是哪个模型写的。

## v3.1.1 代码审计修复

2026-12-16 对 `v3.1.0` 全仓库 32 条审计项逐条复现核对：**26 条成立、5 条部分成立、1 条不成立**，全部回归测试在 `tests/test_v3_1_1_audit_fixes.py`（54 个测试），逐条核对记录见 [docs/BUGFIXES-v3.1.1.md](docs/BUGFIXES-v3.1.1.md)。主要修复包括：

- **数值与同化正确性**：修复 Kolmogorov 2/3 去混叠漏放 Nyquist 模态、单传感器 `split_loso` 崩溃与 `judge()` 遇 `NaN` 放行、`invert_alpha` 锐利似然下 95% 区间倒挂与近稳态 `exp` 溢出、一阶双曲零 Dirichlet 出流误判能量守恒、LF 改系数连带改源项/边界、Burgers 滚动窗口跨跳变算残差、对流数组初值分辨率下限与特征不一致。
- **稳定性与调度**：限制试算定价最大网格防 OOM、Kolmogorov 末窗无读数改为判 `UNVERIFIED` 并请求补测、二维显式 `tol` 与 `--method` 不再被覆盖、交叉验证开销不再污染胜出方法校准、沙箱跨进程保留 `snapshots` 与数组选项。
- **Web 与安全边界**：网页同化 CSV 框改用纯文本解析（防止读取本机路径）、技能静态检查封堵 `from typing import sys` 等绕过并补全黑名单、网页同化改用独立锁不阻塞其他页面、JSON 中的 `NaN/inf` 统一序列化为 `null`。

## v2.3.0 激波和数值改进

2026-11-11 审阅里的激波验证和几处数值问题，回归测试在 `tests/test_shocks.py`。

| 问题 | 以前 | 现在 |
| --- | --- | --- |
| 激波题按逐点残差和能量守恒验证 | 激波处残差总是 O(1)，非线性守恒律过了激波能量本来就会减少，正确答案被判失败（v2.1.0 评测里 3 道激波题保守失败） | 解可能有间断时改查积分形式残差 `d/dt∫φu = ∫φ'F(u) + ∫φf` 和熵条件（`η = u²/2`），能量只要求不增；速度错的激波、膨胀激波都查得出来 |
| 光滑初值的 Burgers 过了激波形成时间，事先看不出来 | 按光滑题估计收敛阶，高阶格式被高估 | 题目特征算激波形成时间 `t_b = 1 / max(-u0')`（初值有跳跃时为 0），终止时间超过 `0.8 t_b` 时标“激波”，L1 收敛阶按一阶估计，验证走弱解那一套 |
| 非线性方程的时间步按初值的最大波速一次定死 | 解变快时 CFL 可能超过 1，变慢时步子太小 | 每一步按当前解的最大波速（和入流边界值）重新算步长，最后一步正好落在终止时间；`info` 里记最大步长 |
| 残差的分母是各点上最大一项的均方根 | 源项很大或很小时会左右判定 | 分母取方程各项和源项各自均方根里最大的那个 |
| 热方程隐式格式每次求解都重新分解矩阵 | 稀疏 LU，每个 n、每次交叉验证重算 | LAPACK 三对角 LU（`gttrf`/`gttrs`）按（网格、步长）缓存 32 个，交叉验证和加密时复用；与时间无关的源项只算一次。n = 4096 时 Crank–Nicolson 从 0.39 秒到 0.28 秒，向后 Euler 从 0.72 秒到 0.50 秒，结果相同 |
| PINN 只报误差 | 训练得好不好、是否病态、是否过拟合都看不到 | 记录条件数、秩、训练点和新点上的相对残差、边界和初值偏差、种子和 λ，在求解步骤里显示 |

已知限制：积分形式检查的积分在间断处有 O(h) 的误差，所以门槛仍是 `max(20·tol, 1%)`，粗网格、宽松精度时只能查出明显错的激波速度；只覆盖一维、通量已知的方程（对流和无黏 Burgers）。PINN 的多随机种子比较和硬边界构造还没做。激波题上各格式都按一阶估计，agent 常选每步最便宜的 Rusanov，虽然 MUSCL 和 WENO5 同样网格上误差小约 10 倍（留给以后改代价模型）。

## v2.2.0 网页任务进程与技能隔离

2026-11-11 审阅里的“任务可靠性层”和“技能资格”问题（§7、§8.1），回归测试在 `tests/test_jobs.py` 和 `tests/test_sandbox.py`。

| 问题 | 以前 | 现在 |
| --- | --- | --- |
| 网页求解在服务器线程里同步跑，还持锁 | 一道慢题卡住整个网页，不能取消、看不到进度，时间预算只在两次求解之间检查 | 每次求解是一个任务，在单独的进程里跑；页面轮询进度，可以取消；超过时间上限整组进程被杀掉；其他请求照常响应 |
| 考试通过的技能加载进主进程运行 | 死循环、内存爆掉、`print` 都会影响主程序；技能代码能看到和主程序一样的环境变量 | 技能的考试和每次求解都在受限子进程里：只给 PATH、语言和包路径（**没有 API key**），CPU 秒数、内存（Linux）和写文件大小有上限，墙钟超时；结果用 JSON + float64 传回，主程序不执行、不反序列化技能给的任何东西；技能伪造的输出用随机口令识别 |
| 同一考试版本下改了技能代码不会重考 | 改过的代码直接用 | 清单记录代码的 SHA-256；代码变了就先重考，没过就停用并写明“代码在考试后改过” |
| 学到的技能只有名字、阶数等基本信息进选择器 | 自适应、耗散、稳定性、代价、适用范围都用不上；没有代价模型时“未试过”的技能总被优先探索 | `SOLVER` 可以声明 `traits`、`stability`、`cost`、`accepts`（考试时检查格式）；没声明代价时用保守的显式模型；技能只用于考试考过的维数和边界 |
| 新方程的算子在主进程里执行技能的 Python 函数 | — | 主进程用考试核对过的方程文字重新读出算子，技能代码一行都不在主进程跑 |
| 耗时只有求解次数和总工作量 | 看不出时间花在求解、验证还是失败的方法上 | 每次求解报告 `costs`：总耗时 = 特征 + 求解（其中失败的方法）+ 验证 + 学习 + 其他；工作量分求解、失败、验证。网页结果栏和命令行都显示，经验记录里也存一份 |

这些限制挡的是意外（死循环、内存、乱打印、泄露 key），仍然不是对抗恶意代码的安全沙箱（见“安全提示”）。

## v2.1.0 修正的评测

v2.1.0 修好了 v1.1.0 评测里让结论不可信的地方（2026-11-11 审阅里复现过），然后用修好的评测重新测了经验收益。回归测试在 `tests/test_evaluation.py`。

| 错误 | 以前 | 现在 |
| --- | --- | --- |
| `remember=False` 只是不写文件，内存里照样记经验，“无经验”组越测经验越多 | 第二道测试题开始时“无经验”组已有 1 条经验 | 经验库有“只读”开关；`remember=False` 什么都不读、不记；评测时每题核对无经验组是 0 条、冻结组指纹不变 |
| 新方程的解析评分不比较方程本身 | 反应项 `u*(1-u)` 改成 `-99*u` 仍判“对” | 算子和源项一起在测试函数上比较 `L(w) − f` |
| 没有 ODE 自然语言题 | — | 5 句 ODE 题，比较右端项、初值、终止时间、精确解，未知量可换顺序 |
| 测试题和训练题数学上重复 | `test/advection-smooth` = `train/advection-1d` | 按数学指纹去重；测试题分参数留出、正则性留出、分布外三组 |
| 评测拦不住任何东西 | 有假成功也返回 0 | `eval --gate` 有假成功返回 1，CI 每个 PR 跑一遍，发布前也跑 |
| 经验收益 | 报 0.88 倍工作量（对照组被污染、有重复题） | 冻结 1.57 倍、在线 1.04 倍：刚性 ODE 上有用，其他地方被带偏，留给以后的“无量纲特征和经验迁移” |

接下来按计划是 v2.2.0 网页任务进程与技能隔离、v2.3.0 激波和数值改进（都已完成，见上面两节），然后 v2.4.0 小项与仓库清理（见下面 v2.0.0 一节里的改进策略）。

## v2.0.0 修复的错误和改进策略

v2.0.0 修正了“成功”的判定。2026-11-11 的两份外部审阅复现了几种假成功，这一版逐条修好，复现都写成了回归测试（`tests/test_v2_success.py`）。因为“成功”的含义变了，版本号升到 2.0.0。

| 错误 | 严重程度 | 改进策略 |
| --- | --- | --- |
| 求解器返回“正确解 + 1”（`-u_xx = 1`，`u(0) = u(1) = 0`），方程内部满足、两端是 1，残差 1e-13，报成功 | 严重 | 新增结果契约（`contract.py`）：核对网格坐标、返回时间、Dirichlet 边界值或周期两端、初值和初速度，作为必要检查；“正确解 + 1”现在因边界不通过被拒绝 |
| ODE 参考积分抛异常或没算完时，检查列表为空，`all([])` 为真，报“交叉验证通过” | 严重 | 每项检查分“通过 / 没通过 / 无法验证”并标明是否必要；空检查、必要检查出错都算“无法验证”，答案只能是候选解 |
| 方程文本和 kind 不一致（`kind=poisson`、k = 1，却写 `-2*u_xx=f`）时，悄悄按 k = 1 求解 | 严重 | 已知 kind 又给了文本时，在随机测试函数上比较两者，不一致直接报错；等价写法照常通过 |
| 自适应 ODE 方法在 4、8 倍加密时误差被除以 3、7，估计偏小 | 中 | 自适应方法和网络方法的误差一律取两次结果之差，和加密倍数无关 |
| 网页和命令行只有“达到 / 没达到精度”，没做成的验证也显示绿色 | 中 | 结果分“已验证 / 候选解（未完成验证） / 失败”，网页三种颜色，失败写明原因；命令行退出码 0 / 2 / 1 |

已知限制：一阶双曲方程（对流、无黏 Burgers）不检查入流边界；三维问题只能得到候选解；初值检查只能发现明显错误（相对差上限 2%）。

**之后的改进策略**（一次一版，按这个顺序）：

1. **v2.1.0 修正评测**：经验分“无经验 / 冻结 / 在线学习”三种模式（无经验组只读空经验、不写入）；解析评分比较实际算子，改错反应项或源项要能查出来，补 ODE 的自然语言题；去掉数学上重复的题，按参数和正则性留出测试题；`eval` 出现假成功时返回非零并接进 CI；重新测量“经验收益”。
2. **v2.2.0 网页任务进程与技能隔离**：求解放进子进程，有总超时、取消和进度；学到的技能也在子进程里跑，限制内存和 CPU，不带 API key 等环境变量；技能记录代码哈希，代码一改就重考，技能的代价和适用范围接进选方法；分开记录求解、验证、失败尝试和大模型的耗时。
3. **v2.3.0 激波和数值改进**：激波题用熵条件和激波速度验证（不再要求能量守恒），残差改用弱形式或 L1；非线性 CFL 按每一步的当前解更新；残差阈值按源项和解的量级缩放；热方程隐式格式复用 LU 分解，用 Burgers 激波形成时间提前排除不适合的格式；PINN 加诊断（条件数、独立采样点残差、多个随机种子），试硬边界构造。
4. **v2.4.0 小项与仓库清理**：CFL 失败时先降低 CFL 重试一次；CI 加 ruff 和 pip 缓存；删掉根目录的 `.whl`、`.gitignore` 加 `*.whl`；补 LICENSE 和 pyproject 依赖分组。
5. **以后再说**：原生 tool calling；无量纲特征和经验迁移；共享经验的来源与复核；二维和混合边界；四阶紧致格式和谱方法；FNO 等算子学习。

## v1.0.0 修复的错误和改进策略

v1.0.0 修复了通读 v0.13.0 代码时发现的错误。完整说明（包括现象、复现方法、原因和改进策略）见 [docs/BUGFIXES-v1.0.0.md](docs/BUGFIXES-v1.0.0.md)，回归测试在 `tests/test_v1_fixes.py`。

| 错误 | 严重程度 | 改进策略 |
| --- | --- | --- |
| 数据不光滑、没有精确解时，误差估计偏小，报“成功”但答案不准（方波初值的热方程：估计 6.9e-3，真实 0.525） | 严重 | 估计用方法阶和特征阶中较小的；任意加密倍数都能算实测阶；不光滑数据要低于 tol/2 才算达到；有跳跃的数据按网格最高频检查 CN 的阻尼，衰减不掉就不运行 |
| 系数名写错（热方程写 `D` 而不是 `alpha`）被忽略，按默认值算并报成功 | 严重 | 已知方程遇到不认识、也没被表达式用到的系数时直接报错；`k = 0`、`alpha ≤ 0` 也直接报错 |
| 网页表单不发送方程文本，网页上学不了新方程 | 中 | 表单增加“方程”输入框，“方程类型”可以直接输入新名字 |
| 静态检查能被 `from pde_agent.skills import subprocess` 绕过 | 中 | 本项目里只放行 `pde_agent.skill_api`；每次启动加载技能前都重新检查 |
| ODE 自适应方法（BDF 等）的误差估计偏小，最多差 30 倍 | 中 | 自适应方法的估计用两次结果之差，而且要连续两次达标 |
| 共享经验和本机经验同等计数，一个成员就能带偏所有人 | 中 | 别人的记录算半个权重，每人每类题只算最近 20 条，起始网格优先参考本机记录 |
| 同步按条数记进度，清空经验文件后新记录不上传 | 低 | 改为记住最后上传那条记录的 id |
| Poisson `k = 0` 报“数值发散”；给 ODE 学方法时报错信息误导人 | 低 | 改成直接说明原因 |
| Verlet 的工作量少算一半 | 低 | 每步分别只算一半的右端项 |

## Debug 记录

到 v4.0.0 为止，仓库一共做过 **12 次** debug：3 次通读或审计整套代码后逐条复现再修，3 次按外部审阅修正，2 次是 DeepSeek 接入的小修复，1 次是真数据评测卡住的小修复，1 次是补跑上一版没跑的验收，1 次是网页按钮和判定余量的小修复，1 次是做 v4.0.0 时发现的 4 个旧错误。每次修了哪些错误、怎么确认修好，见 [docs/DEBUGLOG.md](docs/DEBUGLOG.md)。

| 版本 | 日期 | 类型 | 修了什么 |
| --- | --- | --- | --- |
| v0.4.1 | 2026-10-13 | 小修复 | 旧版 `brotli` 让 DeepSeek 调用全部失败，改为只接受 gzip |
| v0.4.3 | 2026-10-13 | 小修复 | DeepSeek 回复达到 `max_tokens` 中止：重新分配预算、截断时自动重试、记录请求用量 |
| v1.0.0 | 2026-10-29 | 整体审计 | 通读 v0.13.0：不光滑数据上的假成功、写错系数名被忽略、技能静态检查可绕过、ODE 自适应误差估计偏小等 9 条（[逐条说明](docs/BUGFIXES-v1.0.0.md)） |
| v2.0.0 | 2026-11-11 | 外部审阅 | 违反边界、验证没做成、按错的方程求解都报“成功”：加结果契约，成功拆成已验证 / 候选解 / 失败 |
| v2.1.0 | 2026-11-18 | 外部审阅 | 评测本身不可信：“无经验”组偷偷积累经验、解析评分不看方程、测试题和训练题重复、`eval` 拦不住假成功 |
| v2.5.1 | 2026-12-10 | 整体审计 | PINN 残差系数和边界覆盖、BDF2 启动步、激波试算的时间预算和定价、契约标签、POST 大小上限、技能提示词字段 |
| v3.1.1 | 2026-12-16 | 整体审计 | 外部审计 32 条（26 成立、5 部分成立、1 不成立）：Kolmogorov 去混叠漏 Nyquist、单传感器崩溃和 NaN 放行、网页 CSV 框读本机文件、α 区间倒挂等（[逐条说明](docs/BUGFIXES-v3.1.1.md)） |
| v3.2.1 | 2026-12-17 | 小修复 | The Well 真数据对流评测在 Ra 1e8 欠观测题上卡住：集合步长塌缩没有下限。加步长下限、时间预算，失败的题记为拒答 |
| v3.4.1 | 2026-12-18 | 外部审阅 | astra 复核：涡粘预热缓存键漏了系数、补测推荐到上下板、多轮耗时和基线失败记账、反演评测进门禁、`exam-advection-long` 经验退化（冻结经验工作量 1.57 → 1.04 倍） |
| v3.11.0 | 2026-12-22 | 补验收 | 补跑 v3.10.0 没跑的验收时发现：集合成员数值爆炸会让回归出错；8 个初值模态装不下的误差被漏掉，不确定度最多低估约 25 倍 |
| v3.12.0 | 2026-12-22 | 小修复 | 网页刚打开时点“求解”或“交给 agent 同化”会没反应（按钮的处理函数还没挂上），主分支的浏览器测试因此偶尔变红；通用判定给运气留的余量不够，新题里出现 1 道假可信，收紧到 2.5 倍标准差 |
| v4.0.0 | 2026-12-23 | 开发中发现 | 一维方程里不含未知量的项（均匀加热、环境温度）被悄悄丢掉；二维方程检查冤枉正确的方程（40 道里 7 道），场的数值很大时检查自己发散；`pde-agent --help` 崩溃 |

## 安全提示

大模型写的求解器代码会在本机运行。v2.2.0 起它只在受限的子进程里跑（没有 API key 等环境变量，限制 CPU、内存和写文件，超时就杀掉），加上静态检查，能挡住常见的意外，但仍然不是安全沙箱。入库前请看一下 `~/.pde_agent/skills/` 里的代码，最好在容器或虚拟环境里跑学习流程。

## 版本和更新日志

每个版本都发布在 [GitHub Releases](https://github.com/jayden-dong411/pde-agent-2026/releases)，每一版的改动写在 [CHANGELOG.md](CHANGELOG.md)。

发新版本的步骤：

1. 改 `src/pde_agent/__init__.py` 里的 `__version__`；
2. 在 `CHANGELOG.md` 最上面加一节 `## v版本号 — 日期`，写清这一版改了什么（没写的话 CI 不通过）；
3. 合并到 `main` 后，GitHub Actions 会自动跑测试、打包，并用这一节内容发布 Release。

## 路线图

项目主线为**无高保真全场真值的多保真稀疏数据同化**（详见 [docs/ROADMAP.md](docs/ROADMAP.md) 与 [docs/MULTI_FIDELITY_DA_PLAN.md](docs/MULTI_FIDELITY_DA_PLAN.md)）。截至 `v4.0.0`，已完成全部 1D 闭环、2D Kolmogorov 湍流、The Well Rayleigh–Bénard 对流考场与按轮加密 LF、高 Ra 涡粘与复核修复、对流五策略补测闭环、网页全过程透明化展示、判定校准、算力 / 传感器预算调度、高 Ra 消融和分尺度判定，任意一维时变方程的通用同化和通用判定，周期边界的任意二维方程，系数反演、Neumann / Robin 边界和错误方程的检查，以及从一段描述加一份 CSV 到报告的全流程。第三段路线（`v3.10.0 → v4.0.0`）把同化从四种写死的方程扩展到任意方程，用 The Well 验收。

```mermaid
flowchart TD
    P["v2.5.1 审计补丁（已完成）"]
    subgraph A["1D 闭环：热方程到 Burgers，全部纯 numpy（已完成）"]
        V26["v2.6.0 同化底座 — 快照、dt_max、数组初值"]
        V27["v2.7.0 1D 同化 MVP — 6 传感器误差不到纯 LF 一半"]
        V28["v2.8.0 三态判定与主动布点 — 0 假可信，推荐优于随机"]
        V29["v2.9.0 参数反演与滚动窗口 — α 覆盖率 90%-98%"]
        V30["v3.0.0 诚实同化 agent — 加密 LF vs 请求补测，进 Web"]
        V26 --> V27 --> V28 --> V29 --> V30
    end
    subgraph B["2D 湍流、公开 DNS 考场与过程透明化（已完成）"]
        V31["v3.1.0 - v3.1.1 2D Kolmogorov 湍流 + 审计修复"]
        V32["v3.2.0 - v3.2.1 The Well Rayleigh-Benard（只测浮力反推速度）"]
        V33["v3.3.0 对流 LF 按轮加密到 128x65（真数据首出 2 道可信）"]
        V34["v3.4.0 - v3.4.1 高 Ra 涡粘 + 外部复核（冻结经验 1.57x -> 1.04x）"]
        V35["v3.5.0 对流补测闭环（五策略对照，几何空洞最优）"]
        V36["v3.6.0 网页展示同化全过程（四视图回放、盲测揭晓、诊断表）"]
        V31 --> V32 --> V33 --> V34 --> V35 --> V36
    end
    subgraph C["第二段路线：astra 评审后排期（已完成）"]
        V37["v3.7.0 可信度校准（已完成）— 假可信率上界、召回率、风险-覆盖曲线"]
        V38["v3.8.0 算力与传感器联合预算调度（已完成）— 1D 同样可信少用 58% 传感器"]
        V39["v3.9.0 高 Ra 消融与分尺度判定（已完成）— Nu 可信 11 题、0 假可信"]
        V37 --> V38 --> V39
    end
    subgraph D["第三段路线：任意方程，用 The Well 验收（进行中）"]
        V310["v3.10.0 通用同化（已完成）— 任意 1D 时变方程"]
        V311["v3.11.0 通用判定（已完成）— 240 道新题 124 道可信、0 假可信（95% 上界 2.4%）"]
        V312["v3.12.0 参数、边界和错误的方程（已完成）— 写错的方程指出 93%、0 道判可信"]
        V313["v3.13.0 通用 2D（已完成）"]
        V400["v4.0.0 从数据到结论（功能已完成，验收未跑）"]
        V310 --> V311 --> V312 --> V313 --> V400
    end
    P --> V26
    V30 --> V31
    V36 --> V37
    V39 --> V310
```

### 贯穿所有版本的四条铁律

- **运行时零真值泄露**：同化入口拿不到隐藏真值（和正向求解的 `for_solver()` 一样，在测试中显式断言）。
- **禁止“伪多保真”**：LF 先验必须来自独立数值求解（粗网格、低阶格式或偏差系数），禁止拿 HF 真值下采样或模糊冒充 LF。
- **门禁维持零假成功 / 零假可信**：每版都过 `pde-agent eval --gate`、`--da --agent --gate`、`--da --inversion --gate`、`--da --kolmogorov --gate` 与 `--da --convection --gate`。
- **轻量可复现**：核心全栈纯 numpy / scipy，全离线普通 CPU 上即可运行。

### 接下来（v3.6.0 之后）

- [x] **v3.7.0：可信度校准** — 系统度量覆盖率、假可信率、可信召回率与风险–覆盖曲线；The Well 现有 24 个案例作为回归集；明确写出判定所用的时间窗（当前只看最后 25% 帧）。
- [x] **v3.8.0：计算量与传感器联合预算调度** — 把“加密低保真”与“补放传感器”纳入同一预算框架权衡性价比（`G(s)` 协方差估计没有改进，对流补测收益改用实测比例）。
- [x] **v3.9.0：高 Ra 消融与分尺度判定** — 大尺度环流、Nu、动能各有判定；LF 按真实 Ra 跑时 Nu 可信 11 题、环流 6 题（整个速度场 4 题），0 假可信；LF 有偏差（降 Ra 或涡粘）时一律拒答，Ra 1e8 仍判不了可信。
- [x] **v3.10.0：通用同化** — 集合平滑器只把求解器当黑盒调用，任何能求解的 1D 时变方程都能同化，包括大模型刚学会的；顺带修正长时间平流的成本低估。
- [x] **v3.11.0：通用判定** — 三态判定只看留出传感器、集合离散度和求解器的空间 / 时间误差，不依赖具体方程；240 道新题 124 道可信、0 假可信（95% 上界 2.4%）。
- [x] **v3.12.0：参数、边界和错误的方程** — 任意系数反演并给区间，支持 Neumann / Robin 边界，方程写错能发现；写错的方程 240 道指出 224 道（93%）、0 道判可信；8 种方程里 7 种的区间覆盖率在 90%–96%。
- [x] **v3.13.0：通用 2D** — 没有专用代码的二维方程也能同化、判定和检查方程；五种方程 200 道新题 88 道可信、0 假可信；写错的方程 176 道指出 169 道、0 道判可信。只支持周期边界。
- [ ] **v4.0.0：从数据到结论** — 一句话加一份 CSV，agent 建模、同化、判定并导出报告。功能已完成，但两项验收没有做：真实大模型读 20 段描述，和 The Well 对流数据走完全程（是数值模拟，不是实测）。
- [ ] **v4.0.0 之后的决策点** — 偏工具就打磨易用性，偏论文再做 v4.1.0（多保真集合，再攻高 Ra）。各版验收标准见 [docs/ROADMAP.md](docs/ROADMAP.md)。
- [ ] **后续演进（按需独立发布）**
  - **数学与平台广度**：Chebyshev 伪谱；离线 Oracle 选法对照；CI 缓存与 `ruff` 检查；常驻技能 Worker、原生 Tool Calling 与 OpenAI 兼容接口。
  - **可选 GPU 插件接口**：在 `assimilate.py` 预留插件接口，供有 GPU 时接入条件流匹配 / 物理残差薛定谔桥（如 PICSB）。

### 已完成里程碑

#### 多保真稀疏数据同化主线（v2.5.1 – v3.6.0）

- [x] v2.5.1：审计 bug 补丁（PINN 残差尺度和边界检查、ODE BDF2 启动步、试算守时、技能提示词、请求体上限），删掉误提交的 `.whl`，补 MIT 许可证
- [x] v2.6.0：同化底座：`save_times` 快照、`dt_max` 时间步上限、数组初值；零初速 Burgers 不再一步跨满
- [x] v2.7.0：稀疏观测与一维热方程同化：观测算子、按传感器切分、LF 子空间 Gappy POD 和多保真变分同化，`pde-agent assimilate`
- [x] v2.8.0：可辨识性三态判定（后验方差、奇异值谱、留一传感器、拟合）、主动布点、`pde-agent eval --da` 门禁
- [x] v2.9.0：从稀疏读数反演 α（似然区间、Fisher 区间、近稳态报不可辨识），Burgers 的 Gauss–Newton 同化，滚动短窗口
- [x] v3.0.0：诚实同化 agent（自己决定加密 LF 还是请求补测，有预算），同化经验，网页“稀疏同化”标签
- [x] v3.1.0：二维 Kolmogorov 流（Re 1000）：自写 numpy FFT 求解器，4D-Var 稀疏同化全赢 LF / 插值 / Gappy POD，2D 三态判定，网页热图
- [x] v3.1.1：v3.1.0 代码审计的 bug 补丁（逐条核对 32 条，见 [docs/BUGFIXES-v3.1.1.md](docs/BUGFIXES-v3.1.1.md)）：Kolmogorov 去混叠漏掉 Nyquist 模态、单传感器崩溃和 NaN 放行、试算定价分配超大网格、网页 CSV 框可读本机文件、技能静态检查可绕过、α 区间倒挂等
- [x] v3.2.0：Rayleigh–Bénard 对流（The Well 格式）：多分量问题类型、自写 Boussinesq 求解器、h5py 读取器（自动识别 Chebyshev y）、只测浮力的集合卡尔曼滤波反推速度、三态判定、Ra 校准曲线（云端合成数据）、网页热图
- [x] v3.2.1：真数据评测卡住的小修复（步长下限、时间预算、失败记为拒答），第一次 The Well 真数据曲线
- [x] v3.3.0：对流 agent 按轮加密低保真（64×33 → 128×65，有空洞时请求补测而不加密），`eval --lf-n`，256×129 合成真值，网页列出各轮
- [x] v3.4.0：Smagorinsky 涡粘低保真（`closure` 选项，`eval --closure`），Ra 1e8 的对比和极限写进文档，默认仍降 Ra
- [x] v3.4.1：按外部复核修 5 处（涡粘缓存键、补测不落在板上、评测记账、反演进门禁、经验退化 1.57 → 1.04 倍）
- [x] v3.5.0：对流补测闭环：`convection_sensing`（G(s)、逐个选点）、`eval --da --convection --sensing` 五组对照、网页模拟补测
- [x] v3.6.0：网页“稀疏同化”展示过程：四视图回放、公式高亮、决策时间线、诊断表、曲线、不确定性层、盲测揭晓打分、点图补测、α 似然曲线
- [x] v3.7.0：判定校准：随机校准集上的假可信率上界、可信召回率、风险–覆盖曲线，判定时间窗写明；Kolmogorov 有空洞不再给候选
- [x] v3.8.0：算力和传感器一起按预算调度：每轮估“加密 LF”和“补一个传感器”的收益和花费，挑每份预算收益最大的；`eval --da --schedule`
- [x] v3.9.0：高 Ra 消融和分尺度判定：大尺度环流、Nu、动能各自的估计、误差估计和三态判定；LF 有模型偏差时拒答；`eval --da --convection --scales`

#### 正向求解、验证与自学进化（v0.10.0 – v2.5.0）

- [x] 基础方程、自我验证、经验记忆、技能库、课程表
- [x] 可以选用 Claude 或 DeepSeek
- [x] 网页版，带结果可视化
- [x] 结果可信（v0.10.0）：求解方法看不到精确解，网格分辨率下限
- [x] 技能考试核对方程（v0.11.0）：技能声明的方程要和题目一致，系统自带的考题必考，旧技能按新规则重考
- [x] 评测（v1.1.0）：假成功率，训练题和测试题分开，有经验和没经验的对比，中文解析用例
- [x] 按题目特征选方法和网格（v0.12.0）：分辨率、光滑度、刚性、传播距离，加上每个方法的代价模型
- [x] 从 ODE 到 PDE 的课程第 0、1 阶段（v0.13.0）：非刚性和刚性 ODE，从刚性比选显式还是隐式
- [x] v1.0.0：修复通读 v0.13.0 发现的错误（见 [docs/BUGFIXES-v1.0.0.md](docs/BUGFIXES-v1.0.0.md)）
- [x] 没有精确解时的交叉验证（v1.2.0）：残差抽查，质量和能量漂移
- [x] 网页支持常微分方程（v1.3.0）：表单、作图、一句话描述，大模型学 ODE 技能，ODE 交叉验证
- [x] 代价模型用同类题的历史实测修正（v1.4.0）：相近题的“实测 ÷ 估计”比值，按预期工作量选方法
- [x] 问答能调用求解（v1.5.0）：在数学问答里说题，大模型交给求解器，结果显示在求解面板，可以接着改参数再解
- [x] 课程第 2–4 阶段（v1.6.0）：抛物型、光滑双曲、有激波的双曲方程；新方法 BDF2、RK4 方法线、Rusanov / MUSCL / WENO5；L1 误差和振荡检查；后悔度
- [x] PINN（v1.7.0）：纯 numpy，单隐层 tanh 网络，物理信息损失用最小二乘训练；网格法到不了的精度由它接上
- [x] v2.0.0：修正成功判定：结果契约（边界、初值、时间、坐标），验证三态，方程文本和 kind 必须一致，自适应 ODE 误差取直接差，已验证 / 候选解 / 失败
- [x] v2.0.1：网页换成玻璃拟态外观，突出误差和方程，宽屏时题目面板固定
- [x] v2.1.0：修正评测：无经验 / 冻结 / 在线三种经验模式，按算子评分解析和 ODE 解析题，去重和留出测试题，`eval --gate` 接进 CI，重新测量经验收益
- [x] v2.2.0：网页求解放进子进程（硬超时、取消、进度），技能隔离运行（无 API key、资源限制）和代码哈希重考，技能元数据进选择器，耗时按阶段拆分
- [x] v2.3.0：激波用积分形式残差和熵条件验证，激波形成时间筛查，非线性逐步 CFL，残差阈值按各项量级，热方程复用 LU 分解，PINN 诊断
- [x] v2.4.0：激波题先在两个粗网格上试算，按实测挑格式
- [x] v2.5.0：自我探索：自己找更难的题和新方程来练，跳级找能力边界，方法笔记，大模型出新题

## 许可证

[MIT](LICENSE)
