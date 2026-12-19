# pde-agent 路线图：以无真值多保真稀疏数据同化为主线

> 2026-12-10 修订，基于 v2.5.0。问题定义与算法设计见 [MULTI_FIDELITY_DA_PLAN.md](MULTI_FIDELITY_DA_PLAN.md)；本文只定版本顺序、交付物和验收指标。

## 结论

主线是“无高保真全场真值的多保真稀疏数据同化”。先发一个修 bug 的 v2.5.1 补丁，再从 v2.6.0 到 v3.2.0 走 7 个版本：先用 5 个版本在 1D 上把“同化 → 判断可信度 → 拒答 → 推荐补测”闭环做实，再上 2D Kolmogorov 湍流和 The Well 对流数据。旧路线的阶段 0 只保留同化必需的三项（快照、独立时间步、数组初值），审计 bug 放进 v2.5.1，阶段 1 的其余内容推迟。

```mermaid
flowchart TD
    P["v2.5.1 审计 bug 补丁"]
    subgraph A["1D 闭环：热方程到 Burgers，全部纯 numpy"]
        V26["v2.6.0 同化底座<br/>快照、dt_max、数组初值"]
        V27["v2.7.0 1D 同化 MVP<br/>6 个传感器，误差不超过纯 LF 的一半"]
        V28["v2.8.0 三态判定与主动布点<br/>假可信率 0，推荐补测优于随机补测"]
        V29["v2.9.0 参数反演与滚动窗口<br/>α 的 95% 区间覆盖率 90% 到 98%"]
        V30["v3.0.0 诚实同化 agent<br/>自己决定加密 LF 还是要求补测，进 Web"]
        V26 --> V27 --> V28 --> V29 --> V30
    end
    G{"决策点：1D 闭环达标后再决定是否上 2D"}
    subgraph B["2D 与真实考场"]
        V31["v3.1.0 2D Kolmogorov 湍流<br/>自写 FFT 求解器，优于纯 LF，假可信率 0"]
        V32["v3.2.0 The Well 对流考场<br/>只测浮力反推速度，随 Ra 的校准曲线"]
        V31 --> V32
    end
    P --> V26
    V30 --> G --> V31
```

对照代码后最重要的三点修正：现有 `PDEProblem` 只能用公式给初值、只有一个标量场、没有任何 2D 时变求解器，这三块都要新建；GPU 那一层（L4）和 JHTDB 移出路线；引用的论文里，PICSB 的 Kolmogorov 实验本身就是用 HF 下采样插值当 LF。

## 对照 v2.5.0 代码的核实结果

计划里对现有代码的描述大体准确，但同化需要的三块底座目前都不存在：数组形式的初值、多分量场（向量/耦合场）、2D 时变求解器。

| 计划中的说法 | 代码现状 | 对路线的影响 |
| --- | --- | --- |
| `SolveResult` 只有末时刻一帧 | 属实：字段为 u、grid、n、method、t、steps、dt、work、runtime、info，无快照 | `save_times` 快照是同化的硬前提，保留 |
| 时间步绑定空间步 h | 属实：heat/advection/wave/conservation 都按 `cfl*h` 或 `r*h²` 定步；仓库里没有 `dt_max`、`time_factor` | 同化只需要能指定 dt 和快照时刻；完整的时空误差诊断可推后 |
| 初值、边界可由外部给定 | **不存在**：`PDEProblem` 的 initial/source/boundary 只接受 sympy 字符串表达式，经 `lambdify_field` 求值 | 滚动窗口同化要把上一窗的同化场当下一窗初值，必须新增“数组初值” |
| 可处理 (b, ux, uy, p) 耦合场 | **不存在**：`PDEProblem` 只有一个标量 u | 跨变量同化（测温度推速度）需要新的多分量问题类型，工作量大 |
| 2D Kolmogorov / Rayleigh–Bénard 求解 | **不存在**：2D 只有 `poisson.fd2`（稳态），没有任何 2D 时变求解器 | 2D 湍流要从零写一个伪谱 NS 求解器（numpy FFT 可行） |
| 24 种内置方法 + PINN | 基本属实：heat 4 种、advection 3 种、wave、poisson、conservation、ode、pinn | 1D 热方程 / Burgers 的 LF 先验可直接用现有求解器 |
| 三态契约、交叉验证、弱解验证 | 存在：`contract.py`、`crosscheck.py`、`verify.py` | 可复用为同化后的 PDE 残差与守恒检查 |
| 经验记忆、eval 门禁 | 存在：`memory.py`、`evaluation.py`，326 个测试函数 | 同化需要另建一套 eval（带隐藏真值） |
| 根目录误提交 `.whl` | 属实：playwright 51 MB + greenlet 612 KB | 放进 v2.5.1 |
| 依赖 | `numpy`、`scipy`、`sympy`；无 torch、无 h5py | 读 The Well 的 HDF5 需要可选依赖 h5py |

## 贯穿所有版本的铁律

- 同化入口拿不到隐藏真值。做法和现在的 `for_solver()` 一样，测试里显式断言。
- LF 先验必须来自独立的数值求解（更粗网格、偏差系数或更低阶格式），禁止拿 HF 真值做下采样或模糊冒充 LF。
- 每版都要 `pde-agent eval --gate` 保持 0 假成功（目前 26/27），新增的同化评测同样有门禁。
- 全部只用 numpy / scipy，在 Mac CPU 上能跑。

## 版本路线

### v2.5.1 审计 bug 补丁

目标：在上同化之前清掉旧路线审计出的小问题，不改接口。

- `pinn.py`：诊断残差补乘系数；不再用覆写边界掩盖网络自身的边界误差。
- `ode.bdf2` 启动步改为两个半步向后 Euler（与 `heat.bdf2` 一致）。
- `llm.py` 技能 Prompt 补写 traits / stability / cost / accepts。
- `_pilot` 检查 deadline；contract 异常标签；POST body 上限。
- 删掉根目录的 playwright / greenlet `.whl`，补 `LICENSE`。

验收：每个修复有对应测试；eval 仍 26/27、0 假成功。

### v2.6.0 同化底座

目标：让现有求解器能产出时空 LF 先验，并能从任意数组初值重启。

- `options["save_times"]` → `SolveResult.snapshot_times` / `snapshots`，不传时零开销。
- `options["dt_max"]`：heat、advection、wave、conservation 都尊重这个上限；修掉零初速 Burgers 一步跨满 `t_final` 的问题。
- 数组初值：`PDEProblem` 允许初值是网格上的 numpy 数组（插值到求解网格）。

验收：快照与“单独算到该时刻”的结果一致到 1e-12；`dt_max` 下零初速 Burgers 能达标；eval 仍 26/27、0 假成功。

### v2.7.0 稀疏观测与 1D 同化 MVP

目标：1D 热方程上，用“粗网格 LF + 6 个带噪传感器 + PDE”重构出比 LF 明显更准的场。

- `observation.py`：`ObservationSet`、观测算子 H（1D 线性插值，稀疏矩阵）、按传感器留一 / K 折切分、CSV / JSON 导入。
- 合成考题生成器：HF 真值用细网格或解析解，LF 用粗网格加偏差扩散系数（α_LF ≠ α_HF），按均匀、随机、偏心、遮挡四种布点抽样加噪。
- `assimilate.py`：L1 是 LF 子空间 Gappy POD（基函数只从多组 LF 粗解提取，作对照基线）；L2 是线性 MF-VarDA，热方程下就是一个稀疏线性最小二乘。
- 最小 CLI：`pde-agent assimilate problem.json --obs sensors.csv`。

验收：6 传感器均匀布点时，MF-VarDA 相对 L2 误差不超过纯 LF 的一半，且优于插值和 LF-Gappy POD；单次同化在 CPU 上 2 秒内完成。

### v2.8.0 可辨识性三态与主动布点

目标：看不到真值时也能判断“这次重构可不可信”，不可信就拒答并指出下一个传感器放哪。

- `identifiability.py`：四项证据，即 H·Φ 的奇异值谱和有效模态数 r*、留一传感器误差、PDE 残差与边界（复用 `verify.py` / `contract.py`）、后验方差图。输出 VERIFIED / CANDIDATE / UNVERIFIED。
- `active_sensing.py`：贪心 D 最优、σ_min 最大化、Q-DEIM（`scipy.linalg.qr` 列主元）、后验方差最大点；先预测补点后条件数和方差下降多少。
- 同化评测集 `pde-agent eval --da`：充分布点、偏心布点、点数不足三类混合，真值只在评测阶段使用。

验收：假可信率（判 VERIFIED 但隐藏误差超出容差）为 0；欠观测题至少 80% 判为 UNVERIFIED 或 CANDIDATE；补 1 个推荐测点后误差下降幅度在至少 80% 的题上大于补 1 个随机测点；“偏心 6 点拒答 → 补第 7 点 → 翻成 VERIFIED”演示能复现。

### v2.9.0 参数反演、Burgers 与滚动窗口

目标：把线性 1D 闭环推广到参数未知和非线性问题。

- 稀疏观测反演热扩散系数 α，用 Fisher 信息和 profile likelihood 给置信区间，并能报告“近稳态采样，α 不可辨识”。
- Burgers 的 MF-VarDA：Gauss–Newton（稀疏 Jacobian）或 `scipy.optimize` L-BFGS。
- 滚动短窗同化：每个窗口用上一窗同化结果作数组初值重启 LF 求解器。

验收：100 次噪声重复下 α 的 95% 区间覆盖率在 90% 到 98% 之间；近稳态采样被标为弱可辨识；Burgers 上滚动窗口全时段误差低于单窗同化。

### v3.0.0 诚实同化 agent（1D 全闭环）

目标：agent 自己决定“加密 LF 还是要求补测”，并进入 Web。

- `PDEAgent.assimilate(problem, obs, tol, budget)`：LF 太粗导致残差和留一误差大时自动加密 LF 再同化；加密后仍不可辨识就判信息不足，返回 UNVERIFIED 和推荐测点。
- 经验记忆记录同化策略、稀疏度与结果，用于下次选 LF 网格和正则强度。
- Web 新增“稀疏同化”标签：贴入 CSV 或加载内置算例；图上同时画 LF、同化结果、不确定度带，用标记点出推荐测点，点一下即模拟补测并重算。

验收：v2.8.0 的同化评测在 agent 自动调度下仍是 0 假可信；需要补测的题里，agent 不会无限加密（有预算上限并会停）。

### v3.1.0 2D Kolmogorov 湍流

目标：在第一个 2D 混沌问题上复现完整闭环，作为 Web 的主演示。

- 新求解器：2D 周期涡量方程伪谱求解（numpy FFT、RK4 或 IMEX），用涡量 ω 这个标量建模，现有单标量 `PDEProblem` 不用改成多分量；速度由流函数求出，无散度自动满足。
- HF 真值在本地生成（128² 或 256²），LF 是独立运行的 32² 粗网格或偏差 Re，不允许从 HF 插值。
- 2D 观测算子（双线性）、2D MF-VarDA（Gauss–Newton 或 L-BFGS）、滚动窗口。

验收：Re 取 1000 级别时，同化误差优于纯 LF、插值和 LF-Gappy POD；假可信率为 0；每帧同化在 Mac CPU 上 10 秒以内（数值待实测后定）。

### v3.2.0 The Well Rayleigh–Bénard 考场

目标：用第三方公开 DNS 做黑箱考卷，测“只测浮力反推速度”。

- 多分量问题类型（b、ux、uy、p），这是对 `PDEProblem` 最大的一次改动。
- 自写 2D Boussinesq LF 求解器（x 方向 Fourier，z 方向有限差分），粗网格 64×32；不依赖 Dedalus。
- 可选依赖 `h5py` 读取 HDF5；数据只在本机下载（预留 100 GB），仓库里只放读取脚本和小样本。
- 先做 Ra = 1e6 和 1e8，Ra = 1e10 作为“应当拒答”的压力测试。

验收：Ra = 1e6 上跨变量重构（只测 b）速度场误差优于纯 LF；Ra = 1e10 上不出现假可信；给出误差与拒答率随 Ra 变化的校准曲线。

实际做法（v3.2.0，2026-12-17）：同化用 LF 集合卡尔曼滤波（不是 4D-Var：读数每 0.25 一帧，对流几个时间单位就去相关，集合直接给出浮力–速度的协方差）；问题类型加了 `components` 和 `channel` 边界；64×33 的 LF 在 Ra 1e8 会数值发散，所以 LF 按网格能分辨的有效 Ra（上限 3e6）运行，相当于涡扩散，偏差写进判定；The Well 的 y 是 Chebyshev 节点（文件里写的是均匀），读取时按速度散度自动识别。云端没有数据，CI 用自己求解器生成的同格式合成文件（Ra 1e6、1e7）；真数据的校准曲线在本机跑 `pde-agent eval --da --convection --data ~/pde_data/the_well/rayleigh_benard/data`。Ra 1e10 没有下载，没有测。

真数据结果（v3.2.1，2026-12-17，24 题）：Ra 1e6 的 EnKF 速度误差中位数 0.48，纯 LF 1.36；Ra 1e8 是 0.99 对 1.23。21/24 道赢纯 LF，0 假可信，可信率 0%（拒答率 100%，Ra 1e6 有 3 道判候选）。验收里“速度误差优于纯 LF”和“高 Ra 不出假可信”在真数据上都成立；但 64×33 的 LF 太粗，真数据上一道可信都判不出来。

v3.3.0（2026-12-17）：agent 按轮加密对流 LF。先跑 64×33；传感器覆盖全域但不可信时加密到 128×65（LF 的 Ra 上限随网格变成 2.4e7）；有空洞时请求补测，不加密。合成 Ra 1e6（256×129 真值）上，126 个均匀传感器的速度误差从 0.28（候选）降到 0.06（可信），64 个从 0.47（拒答）降到 0.23（候选），0 假可信。128×65 慢约 4.7 倍，所以 CI 门禁仍用 64×33。The Well 真数据（agent 模式）：Ra 1e6 第一次判出 2 道可信（真实误差 0.036、0.064），中位误差 0.48 不变，0 假可信；Ra 1e8 上 128×65 也要降 Ra 跑，固定加密更差且 4 道发散，所以 agent 只在细网格能按真实 Ra 运行时才加密，并交回自己判定最好的一轮。

v3.4.0（2026-12-17）：目标是 Ra 1e8 判出可信。Smagorinsky 涡粘（C = 0.17）让 64×33 和 128×65 的低保真按真实 Ra 1e8 稳定运行，但同化误差在每组合成对比里都比降 Ra 大（例如 0.92 对 0.79）；512 个传感器、局地化 0.2 时最好 0.52，新息一致性约 4。限制在低保真分辨率，不在稳定性，所以默认仍降 Ra，涡粘作为 `closure` 选项。

## 第二段路线：astra 评审之后（2026-12-18 补充）

v3.4.0 之后外部评审（astra）提了一批问题和方向，按下面的顺序做。可信度校准原定 v3.6.0，jayden 同意先做 app 里的同化过程展示，校准顺延到 v3.7.0，后面的版本依次顺延。

| 版本 | 内容 | 状态 |
| --- | --- | --- |
| v3.4.1 | 评审 bug 补丁：Smagorinsky 系数进预热缓存键；对流补测建议避开上下板、和已有传感器保持间距；多轮耗时和基线失败的计分；反演评测进发布门禁；冻结记忆 1.57× 工作量回归 | 已发布 |
| v3.5.0 | 对流主动补测闭环：建议 → 从隐藏真值补读 → 重算 → 量收益；五种策略对照（不补、随机、几何空洞、速度方差、G(s)），默认按几何空洞 | 已发布 |
| v3.6.0 | app 里展示同化过程：对流四视图同步回放（稀疏观测 / 物理预报 / 观测修正 / 同化结果）和 EnKF 公式高亮；先盲测再揭晓真值并给事前判定打分；可点的 agent 决策时间线；诊断表（值 / 门槛 / 是否通过 / 白话结论）；误差、新息一致性、集合离散度曲线和时间联动；不确定性层（集合离散度、离传感器距离，标明“不是真实误差”）；点图补测并对比前后；每种方程有自己的主视图（1D 时空图、Kolmogorov 涡量、对流浮力 + 速度、反演似然曲线） | 已发布 |
| v3.7.0 | 可信度校准：覆盖率、假可信率、可信召回率、风险–覆盖曲线；The Well 现有 24 个案例只当回归集；写明判定所用的时间窗（目前只看最后 25% 的帧） | 已发布：`eval --da --calibration`，随机校准集 + 分两半对照；校准发现 Kolmogorov 没覆盖全域时候选不可靠，改为拒答；结果见 CHANGELOG v3.7.0 |
| v3.8.0 | 计算量和传感器预算一起调度：加密低保真和补测哪个更划算 | 已发布：`da_budget.py` + `assimilate --agent --seconds/--sensor-budget`，每轮估两种选项的预计误差和花费，按每份预算收益挑；1D 同样 49 道可信少用 58% 传感器，对流加密远比补 1–2 个传感器划算；结果见 CHANGELOG v3.8.0 |
| v3.9.0 | 高 Ra 消融和分尺度判定（大尺度环流、Nu、动能） | 本版：`convection_scales.py` + `eval --da --convection --scales`；LF 按真实 Ra 跑时 Nu 可信 11 题、环流 6 题，0 假可信；LF 有偏差时拒答；Ra 1e8 仍判不了可信（需 ≥ 256×129 的 LF）；结果见 CHANGELOG v3.9.0 |
| v3.10.0 | 空间 / 时间误差诊断，离线 Oracle 选法对照（含 `test/advection-long` 冻结记忆仍约 2.5× 的问题：成本模型对长时间平流低估约 100 倍） | 待做 |

v3.6.0 不做：粒子、流线、频谱，人和 agent 比赛猜位置。页面继续完全离线，不引入外部库。

## 风险与需要核实的点

风险最大的是 v3.2.0：它同时需要多分量问题类型、自写 Boussinesq 求解器和十几 GB 的数据，建议 v3.1.0 跑通后再决定。

| 风险 | 具体情况 | 处理办法 |
| --- | --- | --- |
| 引用的论文 | [PICSB](https://arxiv.org/html/2603.22319v1)（[NeurIPS 2026 海报](https://neurips.cc/virtual/2026/poster/155316)）、[PerFlow](https://www.ijcai.org/proceedings/2026/630)（IJCAI 2026）、[POD-FM](https://doi.org/10.1063/5.0313422)（Physics of Fluids 38, 027113，2026-02-09）已核实；[Identifiability before Optimization](https://openreview.net/forum?id=du0X1iX2Og) 是 ICLR 2027 在审投稿 | 四篇都引用，后者注明在审 |
| PICSB 本身有“伪多保真” | 论文中 Kolmogorov 的 LF 是“HF 涡量下采样后双三次插值”，Darcy 的 LF 是稀疏点最近邻插值，正好是计划 1.4 节禁止的做法 | 不说“对齐 PICSB”，只借用问题设定和指标（相对 L2，约 10% 测点）；我们的 LF 坚持独立求解 |
| PerFlow 需要完整真值训练 | 每个基准用 5000 个完整场训练，属于全监督 | 只借用流函数构造无散度这一个思路 |
| L4 GPU 薛定谔桥 | 需要 PyTorch 和 GPU；云端容器装不了 torch，Mac 也没有 CUDA | 移出路线，只在 `assimilate.py` 里留插件接口 |
| The Well 数据量 | `rayleigh_benard` 全集 370 GB，网格 512×128，200 帧，Δt = 0.25，Ra 1e6 到 1e10，Pr 0.1 到 10，CC-BY-4.0（[数据页](https://huggingface.co/datasets/polymathic-ai/rayleigh_benard)）。单个参数文件大小未实测 | 本机预留 100 GB，到 v3.2.0 才下载；计划里写的 `rayleigh_benard_uniform` 在数据页上找不到，以 `rayleigh_benard` 为准 |
| Dedalus | 依赖 FFTW / MPI，不是纯 numpy | 自写 Boussinesq 粗网格求解器 |
| Δt = 0.25 的粗时间采样 | 无法用帧差算 ∂t 残差 | 改用瞬时约束（无散度、边界、压力泊松）加短窗动力学先验 |
| Ra = 1e10 | 64×32 的 LF 几乎肯定严重失相 | 当“应当拒答”的测试，不设精度目标 |
| JHTDB | 3D 数据，需要 token 和专用客户端 | 移出路线 |
| 2D 非线性同化的速度 | 128² = 16384 个未知量，Gauss–Newton 每步一次稀疏求解，CPU 可行但需要实测 | v3.1.0 先测时间，再定验收数字 |

## 推迟的内容

| 内容 | 原属 | 处理 |
| --- | --- | --- |
| CI 缓存与 ruff | 旧阶段 0 | 推迟 |
| 完整时空误差诊断（`(n, time_factor)` 双重加密）、CFL 减半重试 | 旧阶段 1 | 推迟；v2.6.0 只做 `dt_max` |
| 经验记忆 1.57× 工作量校准修复 | 旧阶段 1 | v3.4.1 已修（1.57× → 1.04×） |
| 离线 Oracle 选法对照 | 旧阶段 1 | 排在 v3.10.0 |
| Neumann / Robin 边界、Chebyshev 伪谱 | 旧阶段 3 | 推迟；v3.1.0 的 FFT 求解器只覆盖周期边界 |
| 常驻技能 Worker、原生 Tool Calling、OpenAI 兼容接口 | 旧阶段 3 | 推迟 |
| L4 GPU 薛定谔桥、JHTDB | 新计划 | 删除，只留接口 |

## 已确认的决定（2026-12-10）

- 版本顺序和编号如上。
- 审计 bug 先做 v2.5.1 补丁。
- 四篇论文都引用。
- v3.2.0 的 LF 求解器自写 Boussinesq，不用 Dedalus。
- The Well 本机预留 100 GB，但现在不安装、不下载。
- 每个版本只在明确要求时开始，并照常发布 GitHub Release 和 CHANGELOG。
