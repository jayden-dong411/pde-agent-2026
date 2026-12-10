# 无高保真全场真值的「多保真稀疏数据同化」与 `pde-agent` 演进实现方案

> 适用基准：`pde-agent` `v2.5.0`（2026-12）
> 本文档系统梳理三部分内容：① **无高保真全场真值的“多保真稀疏数据同化”前沿问题定义**；② **`pde-agent` 未来演进路线图**；③ **面向现有仓库架构的工程与算法落地实现方案**。

---

## 一、无高保真全场真值的「多保真稀疏数据同化」介绍

### 1.1 问题来源：真实科学计算的三重矛盾

在流体力学、热传导、气象海洋、工业数字孪生等真实物理场景中，想要实时获得完整、高精度的时空物理场 $u(x, t)$，长期面临三道无法同时满足的现实约束：

1. **高保真仿真（HF, High-Fidelity）算不起**
   - 直接数值模拟（DNS）或超细网格求解动辄耗时数小时至数天，无法在线实时求解；
   - 更致命的是，很多真实工程问题**根本无法在离线阶段攒出成千上万条高保真全场轨迹**来训练黑盒深度学习模型。
2. **低保真仿真（LF, Low-Fidelity）算不准**
   - 粗网格、低阶格式或简化物理模型可以在毫秒至秒级给出完整时空先验 $u_{\mathrm{LF}}$；
   - 但粗模型会抹平细尺度结构（如小涡、边界层梯度），在强非线性/混沌系统中还会出现**激波速度偏离**或**羽流相位漂移**。
3. **真实传感器观测（Sparse HF）测不全**
   - 风洞、燃烧室、热场设备或海洋浮标只能布置极少数物理探头（覆盖率往往 $< 1\%\sim 5\%$）；
   - 读数伴随测量噪声，存在大面积空间盲区，而且往往只能测廉价标量（如温度、壁面压力），测不到完整矢量场（如内部速度场）。

因此，2026 年科学机器学习（SciML）与计算物理的一个前沿核心范式随之浮现：**无高保真全场真值的多保真稀疏数据同化（Sparsely-Supervised Multi-Fidelity Data Assimilation）**。

---

### 1.2 严谨数学定义

设目标高保真物理场为 $u_{\mathrm{HF}} \in \mathcal{U}$（可以是标量场 $u(x,t)$，也可以是耦合场 $(b, u_x, u_y, p)$），它在时空域 $\Omega \times [0, T]$ 上满足已知控制偏微分方程与边界条件：

$$
\mathcal{N}(u; \theta) = 0 \quad \text{in } \Omega \times (0, T], \qquad \mathcal{B}(u) = g \quad \text{on } \partial\Omega \times (0, T]
$$

在**方法训练与在线重构全过程中，严格隐藏高保真全场真值 $u_{\mathrm{HF}}$**。系统仅能获得三类信息：

1. **廉价低保真全场先验**：由粗网格或简化求解器生成的全场 $u_{\mathrm{LF}}$；
2. **稀疏高保真点观测**：由观测算子 $H: \mathcal{U} \to \mathbb{R}^m$（$m \ll \dim(\mathcal{U})$）采样得到的带噪读数：
   $$
   y = H(u_{\mathrm{HF}}) + \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, R)
   $$
3. **显式物理先验**：偏微分方程残差 $\mathcal{N}(u)$、守恒律（质量/能量/无散度 $\nabla\cdot\mathbf{u}=0$）与边界约束 $\mathcal{B}(u)=g$。

**核心目标**不仅是从 $(u_{\mathrm{LF}}, y, H, \mathcal{N}, \mathcal{B})$ 重构出高保真估计场 $\hat{u}$，更包括三项闭环输出：

1. **高保真重构场 $\hat{u}$**：在观测点贴合 $y$，在盲区同时融合 $u_{\mathrm{LF}}$ 的宏观动力学与 $\mathcal{N}(\hat{u}) \approx 0$ 的细尺度物理结构；
2. **可辨识性诊断与诚实拒答**：定量评估当前布点 $H$ 是否足以唯一约束目标结构；当测点过少、布点退化或混沌度过高时，**主动拒绝输出“看似光滑实则虚假的伪场”**；
3. **主动实验建议（Active Sensing）**：若判定欠观测，给出**下一个最值得补放传感器的空间坐标 $x_{\text{next}}$**，形成“观测 → 同化 → 诊断 → 补测”的科学闭环。

---

### 1.3 与现有稀疏重构范式的本质对比

| 范式类别 | 代表方法 | 训练/建库期是否需要 HF 全场真值 | 物理约束方式 | 欠观测时能否诚实拒答 | 核心局限 |
| --- | --- | --- | --- | --- | --- |
| **纯插值 / 压缩感知** | RBF / 样条 / Voronoi | 否 | 无 | 否 | 盲区无物理先验，跨变量（如温度推速度）完全失效 |
| **经典降阶重构** | POD / Gappy POD / Q-DEIM | **是**（需离线 HF 快照集提基 $\Phi_r$） | 隐含在训练快照中 | 可结合 $H\Phi_r$ 奇异值扩展 | 依赖昂贵离线高精快照库；测试工况偏离训练子空间时退化 |
| **全监督生成式重构** | DiffusionPDE / PhySense (NeurIPS 2025 Oral) / PerFlow (IJCAI 2026) / POD-FM (2026) | **是**（需大量 HF 全场数据训扩散/流匹配先验） | 采样引导或流形投影 | 多数不拒答（偏向生成“高颜值假图”） | 训练数据采集成本极高；易受“已有海量 HF 数据为何还要稀疏重构”的现实质疑 |
| **无 HF 全场真值的多保真稀疏同化** | **PICSB (NeurIPS 2026)** + **Identifiability before Optimization (OpenReview 2026)** + **`pde-agent` 物理同化闭环** | **否**（仅需便宜 LF 全场 + 稀疏 HF 观测 + PDE） | **硬观测约束 + 显式 PDE 残差 / 守恒投影** | **是（核心亮点：可辨识性优先于优化）** | 对 LF 质量、强混沌相位错位及 PDE 离散残差精度有严格要求 |

---

### 1.4 三大核心技术挑战（必须正面解决，避免踩坑）

1. **避免“伪多保真”（Inverse Crime）**
   - 不能把高保真场做简单下采样或高斯模糊就冒充 $u_{\mathrm{LF}}$——那只是图像超分/补全；
   - 真正的 $u_{\mathrm{LF}}$ 必须来自**独立的低精度数值求解器**（更粗网格、低阶格式、偏差粘度或简化模型），带有真实的色散误差、数值耗散和模型偏差。
2. **强混沌与对流系统的相位错位**
   - 在高雷诺数或高瑞利数（如 Rayleigh–Bénard 对流 $Ra \ge 10^8$）下，粗网格从 $t=0$ 一直算到 $t=T$ 会与真值完全错相；
   - 因此不能只做静态单帧 LF→HF 映射，必须支持**滚动短时间窗口同化**（每隔若干步用稀疏 HF 观测把 LF 状态拉回正确相位）。
3. **无全场真值下的“盲评”与拒答校准**
   - 运行期看不到 $u_{\mathrm{HF}}$，系统必须仅凭**可观测证据**（观测投影矩阵奇异值谱、留出传感器交叉验证误差、PDE 残差、无散度/守恒漂移、多组先验分歧度）来判断可信度，并且保证这套事前指标与事后隐藏真值误差高度一致。

---

### 1.5 为什么这个方向最契合 `pde-agent` 的架构基因？

截至 `v2.5.0`，`pde-agent` 已经沉淀了三项在同类项目中极具辨识度的基因：
- **确定性本地数值求解内核**（24 种内置方法 + 4 个 PINN + 自学技能库） → **天然可以充当低保真（LF）先验生成引擎**；
- **不看真值的三态结果契约与独立复查**（`contract.py`、`crosscheck.py`、`verify.py`，盲测零假成功） → **天然可以升级为无 HF 全场真值时的物理裁判与可辨识性拒答机制**；
- **主动做小实验的策略思维**（粗网格激波试算、自我探索找短板） → **天然可以延伸为主动传感器布点（Active Sensing）与多保真预算调度**。

换句话说，做这个方向不是另起炉灶，而是把 `pde-agent` 从**“正向求解的诚实 Agent”**自然升维成**“逆问题与数据同化的诚实科学 Agent”**。

---

## 二、`pde-agent` 未来演进路线图（基于 `v2.5.0` 现状）

### 2.1 `v2.5.0` 现状与审计暴露的核心短板

`v2.5.0` 已具备正向 PDE/ODE 求解、三关验算（零假成功）、结构化/自然语言双入口、蓝色极简离线 Web UI、沙箱技能自学以及「自我探索」能力。但全仓库代码审计也暴露出几项必须先清理的瓶颈：

1. **时空步长强耦合**：时变求解器时间步绑定空间步 `h`，导致零初速时变源项 Burgers 首步直接跨满 `t_final`，时间误差主导时 Agent 仍盲目加密空间。
2. **仅输出末时刻解**：`SolveResult` 只返回 `t_final` 的一帧，无法直接支持时空快照建库、多时刻参数拟合与滚动窗口数据同化。
3. **经验记忆 1.57× 工作量退化**：`trial["work"]` 混入了多次加密与交叉验证的累计开销，而 `memory.calibration()` 却除以单次预测 `model_work`；同时 `memory.rank()` 在 `explore=True` 时过度让未试方法插队。
4. **若干实锤工程细节**：`solvers/pinn.py` 诊断残差漏乘系数且返回前覆写边界掩盖误差；`solvers/ode.py` 的 `ode.bdf2` 启动步非 L-稳定；`llm.py` 技能 Prompt 漏写 `traits/stability/cost/accepts`；仓库根目录误提交 54 MB 的 `.whl` 文件；技能沙箱每次调用冷启动较慢。

---

### 2.2 四阶段演进路线图

```mermaid
flowchart LR
    V25["v2.5.0 现状<br/>正向求解 + 零假成功 + 自我探索"]
    P0["阶段 0（v2.5.1）<br/>底座双扩展 + 现存 Bug 清零"]
    P1["阶段 1（v2.6）<br/>时空误差诊断 + 经验扭亏 + Oracle 对照"]
    P2["阶段 2（v3.0）<br/>可控 Gappy POD → 无 HF 真值多保真同化 + 参数反演"]
    P3["阶段 3（v3.x）<br/>The Well / JHTDB 大考场 + 混合边界 + 平台深化"]

    V25 --> P0 --> P1 --> P2 --> P3
```

#### 阶段 0：共享底座改造与现存问题清零（`v2.5.1`）
- **底座扩展 ① — 独立时间细分**：所有时变求解器在 `options` 中支持 `dt_max` / `min_steps` / `time_factor`，允许固定空间网格 `n` 单独加密时间步；修复 `solvers/conservation.py` 零初速单步跨满问题。
- **底座扩展 ② — 多时刻时空快照**：`options` 支持可选 `save_times: list[float]`，`SolveResult` 返回对应时刻的时空场快照 `snapshots`（未传时零开销、100% 向后兼容）。
- **代码审计问题清零**：修复 `pinn.py` 残差系数与边界验证盲区、统一 `ode.bdf2` 为两步半步向后 Euler 启动、补齐 `llm.py` 技能元数据说明、清理根目录 `.whl` 并补 `LICENSE` 与 CI 缓存/`ruff`。

#### 阶段 1：从“会判对错”到“会诊断病因”与定量证伪（`v2.6`）
- **诊断式补救闭环**：
  - 当空间两层网格一致但守恒/残差超标时，固定 `n` 将时间步减半（`time_factor *= 2`）做诊断小实验，定位时间误差主导并转入独立时间加密；
  - 逐步扩展：错位探针判空间混叠、`[0, t_final]` 全时段入流扫描防 `new_extrema` 误杀、发散时减半 CFL 重试。
- **经验记忆扭亏为盈**：分离累计开销与最终达标单次开销 `final_work` 专门用于校准；收紧特征匹配半径并引入无量纲数距离；改平滑不确定度探索，让 `memory_frozen` 工作量显著低于无经验基线。
- **离线 Oracle 选法对照实验**：全成本计入特征提取、试算、诊断、重试与验证，量化报告 `v2.6` 相对固定单法、`v2.5` 与事后最优 Oracle 的后悔度与覆盖率。

#### 阶段 2：从可控 Gappy POD 迈向无 HF 真值「多保真稀疏数据同化」（`v3.0`，核心科研与工程跃迁）
- **阶段 2A（可控基线 → 范式升级）**：
  1. 先在 1D 热方程 6 传感器上跑通**改进 Gappy POD + 可辨识性诊断 + 主动布点**最小闭环（验证奇异值谱、留一测点交叉验证与 Q-DEIM/D-最优布点）；
  2. 随后**去掉离线 HF 全场训练库假设**，用 `pde-agent` 正向粗网格求解器提供 $u_{\mathrm{LF}}$，结合稀疏 HF 测点硬约束与显式 PDE 残差/守恒投影，实现**无 HF 全场真值的多保真稀疏同化**，并在 **2D 不可压 Kolmogorov 湍流**上完成验证（对齐 NeurIPS 2026 PICSB / IJCAI 2026 PerFlow）。
- **阶段 2B（工程反演支线）**：
  - 基于同一套稀疏观测抽象，实现 1D 热方程稀疏数据反演热扩散系数 $\alpha$，并输出基于 Fisher 信息 / Profile Likelihood 的**参数置信区间与实验可测性评估**（区分“瞬态有效约束”与“近稳态拟合好但参数不可辨识”）。

#### 阶段 3：权威大尺度流场考场与平台深化（`v3.x`）
- **权威大尺度考场验证**：接入 **`The Well / rayleigh_benard_uniform`**（跨 $Ra=10^6 \to 10^{10}$，只测稀疏浮力/温度反推 $(b, u_x, u_y, p)$，使用滚动短窗同化克服混沌错相）与 **JHTDB** 公开 DNS 湍流库。
- **数学与工程广度扩展**：支持 Neumann / Robin 混合边界；引入 Chebyshev 伪谱 / FFT 与 2D 时变内置求解器；技能沙箱升级为常驻 Worker；Web 助手升级原生 Tool Calling 并支持稀疏观测 CSV/JSON 导入与盲区/推荐布点可视化。

---

### 2.3 里程碑与验收指标总览

| 阶段 | 版本 | 核心交付物 | 关键量化验收指标 |
| --- | --- | --- | --- |
| **阶段 0** | `v2.5.1` | `dt_max`/`time_factor` + `save_times` 快照；审计 Bug 与仓库清理 | 全部单测通过；`pde-agent eval --gate` 维持 0 假成功 |
| **阶段 1** | `v2.6` | 时空误差诊断加密；经验校准修复；离线 Oracle 选法对照 | 零初速 Burgers 正确达标；`memory_frozen` 耗时低于无经验组；相对 Oracle 后悔度下降 |
| **阶段 2A** | `v3.0` | `observation.py` + `assimilate.py` + `identifiability.py` + `active_sensing.py`（1D 热/Burgers → 2D Kolmogorov） | 全程零 HF 全场监督；误差显著优于纯 LF 与插值；**欠观测诚实拒答率高**；按推荐补测后全场误差真实下降 |
| **阶段 2B** | `v3.0` | 稀疏观测参数反演 $\alpha$ + 实验可测性评估报告 | 瞬态采样区间窄且准确；近平衡采样能识别参数弱约束 |
| **阶段 3** | `v3.x` | `The Well / rayleigh_benard` 跨 $Ra$ 验证；混合边界；常驻 Worker；Web 同化面板 | $Ra=10^6 \to 10^{10}$ 误差与拒答校准曲线完整；跨变量温度推速度有效 |

---

## 三、如何实现 `pde-agent` 应用于无高保真全场真值的「多保真稀疏数据同化」

这一部分给出**可直接落进当前代码库 `src/pde_agent/` 的架构与算法设计**。核心原则是：**最大化复用现有求解器、符号算子、验证器与三态契约，不把项目改写成脱离底座的纯黑盒深度学习仓库。**

### 3.1 总体架构：复用与新增模块映射

```mermaid
flowchart TD
    IN["输入：PDEProblem（含控制方程与边界）<br/>+ ObservationSet（稀疏 HF 传感器读数 y, 坐标, 噪声）"]
    LF["现有正向求解器集群（solvers/* + skills）<br/>以粗网格/快格式运行 → 低保真先验 u_LF + 多时刻快照"]
    OBS["新增 observation.py<br/>观测算子 H（任意坐标插值）+ 留一测点切分（LOSO）"]
    ASSIM["新增 assimilate.py<br/>无 HF 真值多保真同化引擎<br/>（物理变分修正 + 无散度/边界投影 + 滚动短窗）"]
    VERIFY["复用 crosscheck.py / verify.py / contract.py<br/>计算无真值 PDE 残差、守恒漂移与边界契约"]
    ID["新增 identifiability.py<br/>可辨识性诊断 + 逆问题三态契约<br/>（VERIFIED / CANDIDATE / UNVERIFIED）"]
    ACT["新增 active_sensing.py<br/>主动布点推荐（σ_min / D-最优 / Q-DEIM / 残差热点）"]
    LOOP["agent.py 闭环调度<br/>加密 LF / 调优正则 / 诚实拒答并输出推荐测点"]

    IN --> LF
    IN --> OBS
    LF --> ASSIM
    OBS --> ASSIM
    ASSIM --> VERIFY
    OBS --> ID
    VERIFY --> ID
    ID -->|已验证 VERIFIED| OUT["输出重构场 û + 不确定度图 + 物理证据"]
    ID -->|欠观测 UNVERIFIED / CANDIDATE| ACT --> LOOP
    LOOP -->|补放传感器或升级 LF 先验| LF
```

---

### 3.2 第一步：现有求解器底座的两项最小侵入改造

在不动现有正向求解调用方式的前提下，修改 `src/pde_agent/solvers/base.py` 及内置时变求解器：

1. **扩展 `SolveResult` 支持多时刻快照**（`src/pde_agent/solvers/base.py`）：
   ```python
   @dataclass
   class SolveResult:
       u: np.ndarray
       grid: tuple[np.ndarray, ...]
       n: int
       method: str = ""
       t: float | None = None
       steps: int = 0
       dt: float | None = None
       work: float = 0.0
       runtime: float = 0.0
       info: dict = field(default_factory=dict)
       # 新增：当 options 传入 save_times 时填充，否则为 None（零额外内存开销）
       snapshot_times: np.ndarray | None = None   # shape: (T_s,)
       snapshots: np.ndarray | None = None        # shape: (T_s, *spatial_shape)
   ```
2. **统一 `options` 支持独立时间步控制与快照采集**：
   - `options.get("dt_max")` / `options.get("time_factor", 1)`：独立于空间步长 `h` 控制时间推进步长；
   - `options.get("save_times")`：在时间推进循环中遇到目标时刻时（通过最后一步精确踩点或线性/Hermite 局部插值）记录快照；
   - 这样 `pde-agent` 的任何内置或自学时变求解器都能直接产出时空低保真先验场 $u_{\mathrm{LF}}(x, t_k)$。

---

### 3.3 第二步：新增四个核心模块的设计细节

#### 模块 1：`src/pde_agent/observation.py`（稀疏观测与观测算子 $H$）

- **数据结构**：
  ```python
  @dataclass
  class ObservationSet:
      coords: np.ndarray            # shape: (M, dim)，传感器空间坐标
      times: np.ndarray | None      # shape: (M,) 或 None（定常问题）
      values: np.ndarray            # shape: (M,) 或 (M, C) 多通道/指定变量
      variables: tuple[str, ...] = ("u",)   # 支持只测部分变量，如 ("b",)
      noise_std: float | np.ndarray = 0.0
      candidate_mask: np.ndarray | None = None  # 允许后续布点的合法区域掩码
  ```
- **核心能力**：
  1. `build_observation_operator(grid, obs)`：构造稀疏矩阵 $H \in \mathbb{R}^{M \times N}$（1D 线性/样条权重，2D 双线性权重），支持非网格节点上的任意散点传感器；
  2. `split_loso(obs)` / `k_fold_sensors(obs, k=5)`：按**传感器位置**（而非随机帧）做留一/K 折切分，保证留出测点验证反映真实空间泛化能力；
  3. `from_csv()` / `from_json()`：支持外部导入真实传感器数据，并内置从参考场按指定布点策略（均匀、随机、边界集中、局部遮挡）抽样加噪的评测工具。

#### 模块 2：`src/pde_agent/assimilate.py`（无 HF 真值多保真同化引擎）

为兼顾**可落地性、运行速度（CPU 秒级可演示）与 2026 前沿算法上限**，同化引擎采用分层可插拔策略，通过统一 `AssimilatorSpec` 注册（复用 `SolverRegistry` 思想）：

1. **层级 L1（对照基线）：改进 Gappy POD（带列归一化与自适应岭正则）**
   - 参考 2026 `POD-FM` 中的改进 Gappy POD：对观测投影矩阵 $A = H\Phi_r$ 做列归一化 $A = \tilde{A} C$，求解：
     $$
     a^* = C^{-1}(\tilde{A}^\top \tilde{A} + \lambda I)^{-1} \tilde{A}^\top (y - H\bar{u}), \qquad \hat{u} = \bar{u} + \Phi_r a^*
     $$
   - **注意**：在“无 HF 全场真值”设定下，基函数 $\Phi_r$ **严禁从 HF 真值提取**，而是只能从**廉价 LF 粗解集合（多参数/多初值快速运行 `pde-agent` 生成）**提取，称为 **LF-Basis Gappy POD**，用来明确展示“仅靠 LF 子空间不加 PDE 修正会留有模型偏差”。

2. **层级 L2（核心主力，零 HF 全场训练库）：多保真物理约束变分同化（MF-VarDA）**
   - 直接在目标高分辨率网格上，把待重构场写作**低保真插值先验 + 高保真物理修正量**：
     $$
     u = \mathcal{I}(u_{\mathrm{LF}}) + \delta u
     $$
   - 通过稀疏线性最小二乘（线性 PDE / Gauss-Newton 步）或 L-BFGS / 伴随优化求解修正量 $\delta u$，目标函数**完全不依赖 HF 全场真值**：
     $$
     \min_{\delta u} \; \underbrace{\frac{1}{2\sigma_y^2}\|H(\mathcal{I}(u_{\mathrm{LF}}) + \delta u) - y\|_2^2}_{\text{稀疏 HF 观测保真}}
     + \underbrace{\frac{\lambda_{\mathrm{LF}}}{2}\|\mathcal{W}\,\delta u\|_2^2}_{\text{信任 LF 宏观先验（含平滑/谱权）}}
     + \underbrace{\frac{\lambda_{\mathrm{PDE}}}{2}\|\mathcal{N}(\mathcal{I}(u_{\mathrm{LF}}) + \delta u)\|_2^2}_{\text{高分辨率显式 PDE 残差}}
     + \underbrace{\frac{\lambda_{\mathrm{BC}}}{2}\|\mathcal{B}(\mathcal{I}(u_{\mathrm{LF}}) + \delta u) - g\|_2^2}_{\text{物理边界约束}}
     $$
   - **关键物理硬投影（借鉴 IJCAI 2026 `PerFlow` 思想）**：
     - 对不可压流体（2D Kolmogorov、Rayleigh–Bénard），在迭代修正与输出阶段显式施加 **Helmholtz–Hodge 无散度投影**（使 $\nabla \cdot \hat{\mathbf{u}} = 0$ 达到机器/离散精度）与硬边界投影，并强制观测点残差受噪声方差 $\sigma_y$ 控制；
     - 对跨变量问题（仅测温度/浮力 $b$ 反推速度 $\mathbf{u}$ 与压力 $p$），正是靠动量-浮力耦合方程残差 $\mathcal{N}(b, \mathbf{u}, p) = 0$ 把 $b$ 的稀疏观测信息传播到未观测变量 $(\mathbf{u}, p)$。

3. **层级 L3（面向强混沌时变流场）：滚动短窗序列同化（Receding-Horizon MF-DA）**
   - 专门解决 `Rayleigh–Bénard` 或高 Re 湍流中粗网格长期演化的**羽流/涡相位漂移**：
   - 将总时间 $[0, T]$ 划分为短窗口 $[t_k, t_{k+1}]$：
     1. 在窗口起点 $t_k$，将上一窗口同化后的高精场下采样/投影为新初值，喂给低保真求解器推进一个短窗得到 $u_{\mathrm{LF}}(t_{k+1})$（短窗内相位尚未彻底跑偏）；
     2. 在 $t_{k+1}$ 处用 L2 物理变分修正 + 稀疏 HF 测点完成该步同化，再进入下一窗。
   - **处理粗采样间隔（如 `The Well` 的 $\Delta t = 0.25$）**：避免单步一阶时间差分算强形式 $\partial_t$ 残差，改用**瞬时空间物理约束（$\nabla\cdot\mathbf{u}=0$、壁面边界、压力泊松相容性）+ 短窗粗解动力学先验 + 多步积分守恒残差**。

4. **层级 L4（可选 GPU 科研进阶接口）：物理残差驱动的条件流匹配 / 薛定谔桥**
   - 当有 GPU 算力且需要亚秒级高频在线推理时，在同一 `AssimilatorSpec` 接口下接入 **PICSB（NeurIPS 2026）** 范式：以 $u_{\mathrm{LF}}$ 为起点分布 $\pi_0$，以硬观测投影 + PDE 残差最小化驱动条件传输，全程仍保持**零 HF 全场真值监督**。

#### 模块 3：`src/pde_agent/identifiability.py`（可辨识性诊断与逆问题三态契约）

这是 `pde-agent` 最具差异化壁垒的模块——把现有 `contract.py` 的正向“零假成功”哲学延伸为逆问题的**“可辨识性先于优化（Identifiability before Optimization）”**。

在完全不接触 $u_{\mathrm{HF}}$ 的前提下，计算四项独立证据：

| 诊断维度 | 具体计算方式（均不依赖隐藏真值） | 揭示的失败模式 |
| --- | --- | --- |
| **1. 子空间可辨识性** | 对 LF 局部/主导基 $\Phi_r$ 计算观测矩阵 $A = H\Phi_r$ 的奇异值谱 $\sigma_1 \ge \dots \ge \sigma_r$、条件数 $\kappa(A) = \sigma_1 / \sigma_r$，确定稳定可恢复的有效模态数 $r^* = \max\{k: \sigma_k / \sigma_1 \ge \tau\}$ | **布点退化/过少**：例如传感器全挤在左侧，$r^* \ll r$，远端模态完全自由漂移 |
| **2. 留出测点交叉验证（LOSO / K-Fold）** | 隐藏部分传感器重新同化，计算未见测点相对误差 $e_{\text{holdout}}$ | **模型偏差或过拟合**：测点拟合很好但盲区崩坏 |
| **3. 显式物理与契约残差** | 直接复用 `crosscheck.py` / `verify.py` / `contract.py` 计算高精网格上的 PDE 残差、$\|\nabla\cdot\hat{\mathbf{u}}\|$、质量/能量守恒漂移与边界误差 | **伪物理重构**：数值上凑合过了测点，但违背控制方程 |
| **4. 空间不确定度与盲区图** | 计算线性化后验协方差对角线 $\operatorname{diag}((H^\top R^{-1} H + \lambda_{\mathrm{LF}} W^\top W + \lambda_{\mathrm{PDE}} J_{\mathcal{N}}^\top J_{\mathcal{N}})^{-1})$（或小集成多粗解分歧方差） | **精确标出不可信区域**：区分“强观测约束区”与“纯先验猜测盲区” |

**逆问题三态契约判定规则**：
- **`VERIFIED`（可信重构）**：四项全部过关（有效模态覆盖目标能量阈值、$e_{\text{holdout}} \le \tau_{\text{obs}}$、物理残差与边界/无散度达标、最大盲区不确定度未超限）；
- **`CANDIDATE`（部分可信 / 局部有盲区）**：观测点与物理残差基本达标，但存在高方差盲区或跨变量约束偏弱——输出重构场的同时**强制附带盲区热力图与补测建议**；
- **`UNVERIFIED`（诚实拒答 / 欠观测）**：条件数爆炸、$r^*$ 不足、$e_{\text{holdout}}$ 超标或物理残差失控——**拒绝背书全场精度，直接触发主动布点建议**。

#### 模块 4：`src/pde_agent/active_sensing.py`（主动传感器布点）

当诊断结果为 `CANDIDATE` 或 `UNVERIFIED`，或用户询问“还能再加 1–3 个传感器应该放哪”时，在合法候选点集 `candidate_mask` 中推荐最优新位置 $x_{\text{next}}$：

- **准则 A（子空间稳健性，对应线性/Gappy 场景）**：最大化最小奇异值 $\sigma_{\min}(H_{+x}\Phi_r)$ 或 D-最优对数行列式 $\log\det((H_{+x}\Phi_r)^\top (H_{+x}\Phi_r) + \lambda I)$，亦可先用 **Q-DEIM（带列主元 QR）** 快速给初始布点集；
- **准则 B（多保真物理残差 + 后验方差融合，对应无真值 MF-VarDA）**：在候选点上选择**后验预测方差最大**或**物理残差与不同 LF 模型分歧最大**的位置（在 `Rayleigh–Bénard` 中会自然选中热边界层与羽流颈部，在激波问题中会自然选中激波锋面）；
- **闭环预期收益报告**：在真正采集新点数据前，先用矩阵理论预测补放该点后条件数 $\kappa$ 与最大后验方差的下降比例，指导用户决策。

---

### 3.4 第三步：Agent 自主调度闭环（扩展 `src/pde_agent/agent.py`）

在 `PDEAgent` 中新增 `assimilate(problem, obs, tol=1e-2, budget=...)` 方法，把 Agent 的“自主做小实验”能力贯通到同化流程中：

1. **预检与预算估计**：读取 `problem` 特征（复用 `features.py`）和 `obs` 稀疏度、布点覆盖率，先做零成本几何与 $H\Phi_{\mathrm{LF}}$ 可辨识性初筛；
2. **生成低保真先验 $u_{\mathrm{LF}}$**：调用 `PDEAgent` 现有选法逻辑，以较松容差/粗网格快速生成 LF 先验（以及用于方差估计的 2 套不同粗网格/不同格式 LF 解）；
3. **执行无真值多保真同化**：运行 `assimilate.py`（优先 MF-VarDA，混沌长时自动切滚动短窗）；
4. **运行逆问题三关诊断**（`identifiability.py`）：
   - 若因 **LF 先验过粗** 导致物理残差与留出测点误差大，且计算预算未耗尽 → **Agent 自主加密 LF 求解器一级**再同化（用计算换精度，不浪费宝贵硬件传感器）；
   - 若加密 LF 后留出误差仍高且 $H\Phi$ 条件数发散 → **判定为信息不足而非算力不足**，停止空转，诚实返回 `UNVERIFIED` 并由 `active_sensing.py` 给出下一批最优测点坐标；
5. **沉淀经验**：记录不同物理特征与稀疏度下的同化策略成功率与耗时，回写 `memory.py`。

---

### 3.5 第四步：三层递进验证方案（杜绝“自己出题自己考”）

遵循**“运行期零 HF 全场输入，评测期用第三方权威公开大数据集做黑箱考卷”**的铁律，按三个阶段推进验证：

| 验证阶段 | 隐藏 HF 真值来源 | 真实 LF 先验构造（禁止高斯模糊假 LF） | 核心验证目标 |
| --- | --- | --- | --- |
| **Stage A · 最小闭环 MVP** | 1D 热方程 & 1D Burgers 极细网格参考解（仅隐藏考评） | 粗网格 / 偏差扩散系数 $\alpha_{\text{LF}} \ne \alpha_{\text{HF}}$ 的独立求解器 | 验证 6 传感器重构、偏心布点诚实拒答、补第 7 测点后全场误差断崖下降；同时跑通 $\alpha$ 参数反演 |
| **Stage B · 对齐 2026 顶会基准** | **2D 不可压 Kolmogorov 湍流**（$128\times 128$ 谱方法 DNS，对齐 NeurIPS 2026 PICSB / IJCAI 2026 PerFlow） | 独立运行 $32\times 32$ 粗网格或偏差雷诺数求解器 | 对比纯 LF、插值、LF-Gappy POD、MF-VarDA（含无散度投影）；作为 `pde-agent` Web 端可秒级交互的主演示 |
| **Stage C · 权威大尺度压轴考场** | **`The Well / rayleigh_benard_uniform`**（按需下载 $Pr=1.0$ 下 $Ra=10^6, 10^8, 10^{10}$ 三个单文件，~20 GB）+ 可选 **JHTDB**（$\Delta t=0.002$ 高时间分辨 DNS） | 官方同款 Dedalus 粗网格 $64\times 32$ 滚动短窗先验；**仅测稀疏浮力/温度 $b$**，隐藏 $(u_x, u_y, p)$ | 验证跨四个数量级 $Ra$ 的重构精度、跨变量物理耦合还原能力，以及 $Ra=10^{10}$ 强湍流下的**拒答校准曲线** |

**评测指标体系（不只报 RMSE）**：
1. **重构精度**：相对 $L_2$ 误差、VRMSE（对齐 `The Well`）、能谱高波数保真度；
2. **物理一致性**：$\|\nabla\cdot\hat{\mathbf{u}}\|_2$、边界误差、守恒量漂移；
3. **诚实拒答指标（`pde-agent` 核心特色）**：在“充分布点 vs 偏心/欠观测布点 vs 高 $Ra$ 失控工况”混合测试集上，统计**假可信率（False Verified Rate，目标趋近 0%）**与**不确定度校准相关性**；
4. **主动布点效率**：补放 $k$ 个 Agent 推荐测点 vs $k$ 个随机/均匀测点后的全场误差下降曲线。

---

### 3.6 第五步：CLI 与 Web UI 轻量接入

- **命令行入口**（`src/pde_agent/cli.py`）：
  - `pde-agent assimilate problem.json --obs sensors.csv --out result.npz`
  - 输出：三态判定（`VERIFIED / CANDIDATE / UNVERIFIED`）、留出测点误差、物理残差摘要、以及推荐的下一组传感器坐标。
- **Web 端轻量集成**（保持现有 `src/pde_agent/templates/app.html` 简洁蓝色玻璃态风格，不堆砌复杂面板）：
  - 在求解模式旁增加轻量切换标签「稀疏同化」，支持上传/贴入传感器 CSV 或一键加载内置 1D/2D 演示算例；
  - 复用现有图表区展示：**低保真先验 vs 同化重构 vs 空间不可信盲区热图**，并用高亮红星标出 Agent 推荐的下一个传感器位置，支持点击红星“模拟补测并重算”的直观闭环演示。

---

## 四、推荐立即执行的最小落地清单（Next Actions）

如果要立刻开工且不把摊子铺太大，建议严格按以下 4 个 PR 顺序推进：

1. **PR 1（底座）**：在 `solvers/base.py` 与 `heat.py` / `conservation.py` / `advection.py` 加入 `dt_max`、`time_factor` 与 `save_times` 快照输出，同步修掉 `pinn.py` / `ode.py` / `memory.py` 校准口径问题并保持 `eval --gate` 零假成功。
2. **PR 2（诊断 + 对照）**：在 `agent.py` 上线时空误差诊断小实验，跑出离线 Oracle 选法对照报告（坐实 `v2.6`）。
3. **PR 3（1D 稀疏同化 MVP）**：新增 `observation.py`、`assimilate.py`（L1 LF-Gappy POD + L2 MF-VarDA）、`identifiability.py`、`active_sensing.py`，在 1D 热方程 6 传感器上跑通“重构 → 偏心拒答 → 推荐第 7 测点 → 补测翻绿”闭环与 $\alpha$ 参数反演。
4. **PR 4（2D 湍流与 `The Well` 压轴验证）**：在 2D Kolmogorov 湍流跑通含 $\nabla\cdot\mathbf{u}=0$ 投影的 MF-VarDA，并接入 `The Well / rayleigh_benard_uniform`（$Ra=10^6, 10^8, 10^{10}$）输出跨瑞利数重构与拒答校准实验报告。
