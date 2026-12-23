"""Command line: ``pde-agent curriculum | explore | solve | study | assimilate | ask | learn | bench | eval | stats | skills | app``."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

from . import __version__
from .agent import PDEAgent, default_home
from .curriculum import (
    basic_curriculum, best_work, frontier_lessons, ode_curriculum, ode_exam, pde_exam, pde_stages, regret,
    run_curriculum,
)
from .llm import PROVIDERS, LLMError, default_provider
from .ode import problem_from_dict
from .settings import Settings


def _brain(args):
    if not getattr(args, "learn", False):
        return None
    from .llm import make_brain

    home = Path(args.home) if args.home else default_home()
    saved_key = Settings(home).key(args.llm)  # a key saved on the web page
    return make_brain(args.llm, args.model, log_path=home / "deepseek_requests.jsonl", api_key=saved_key or None)


def _agent(args) -> PDEAgent:
    agent = PDEAgent(home=args.home, brain=_brain(args), explore=not args.no_explore)
    for problem in agent.skill_errors:
        print(f"警告：{problem}", file=sys.stderr)
    return agent


def _fmt(value, spec=".2e") -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "-"
    return format(value, spec)


def cmd_curriculum(args) -> int:
    agent = _agent(args)
    if args.pde:
        lessons = pde_exam() if args.exam else pde_stages()
    elif args.exam:
        lessons = ode_exam()
    elif args.ode:
        lessons = ode_curriculum()
    else:
        lessons = basic_curriculum() + (frontier_lessons() if args.frontier else [])
    if args.level is not None:
        lessons = [lesson for lesson in lessons if lesson.level <= args.level]
    print(f"{'轮':>2} {'课程':<24} {'结果':<4} {'方法':<26} {'n':>5} {'误差':>9} {'求解次数':>6} {'工作量':>10}")
    totals: dict[int, list[float]] = {}
    regrets: list[float] = []
    for round_, lesson, report in run_curriculum(agent, lessons, args.rounds, learn=agent.brain is not None):
        ok = {"verified": "验证", "candidate": "候选", "failed": "失败"}[report.status]
        print(f"{round_:>2} {lesson.name:<24} {ok:<4} {report.method or '-':<26} {report.n or '-':>5} "
              f"{_fmt(report.error):>9} {report.solver_runs:>8} {report.work:>12.3g}")
        if not report.success:
            print(f"   └ {report.message}")
        elif lesson.problem.dim == 0 and report.features is not None:
            print(f"   └ {report.features.describe()}")
        if args.regret and round_ == args.rounds:
            best = best_work(agent.registry, report.problem, lesson.tol)
            # regret judges the choice of method and grid: the verification runs (check_work) are the same
            # whichever method was chosen, so they are left out
            r = regret(report.work - report.check_work, best) if report.success else None
            if r is not None:
                regrets.append(r)
                print(f"   └ 后悔度 {r:.2f}（最省的是 {best[0]}，一次 {best[1]:.3g}）")
        for outcome in report.learned:
            status = f"学会了 {outcome.solver}" if outcome.success else f"学习失败：{outcome.message}"
            print(f"   └ {status}（{outcome.rounds} 轮）")
        t = totals.setdefault(round_, [0, 0, 0.0])
        t[0] += report.success
        t[1] += report.solver_runs
        t[2] += report.work
    for round_, (ok, runs, work) in totals.items():
        print(f"第 {round_} 轮：成功 {ok}/{len(lessons)}，共求解 {runs} 次，工作量 {work:.3g}")
    if regrets:
        mean = math.exp(sum(math.log(r) for r in regrets) / len(regrets))
        print(f"后悔度（最后一轮，{len(regrets)} 道有精确解的题）：几何平均 {mean:.2f}，最大 {max(regrets):.2f}"
              "；过关标准：几何平均 ≤ 1.5 且没有一道 > 4")
    return 0


def cmd_explore(args) -> int:
    from .explore import explore, summary, topics

    agent = _agent(args)
    if args.only:
        keys = {t.key for t in topics()}
        unknown = sorted(set(args.only) - keys)
        if unknown:
            print(f"没有这个方向：{', '.join(unknown)}（可选：{', '.join(sorted(keys))}）", file=sys.stderr)
            return 1
    if not args.show:
        can_learn = agent.brain is not None
        print(f"自我探索 {args.steps} 步" + ("（允许大模型学新方法、出新题）" if can_learn else
                                         "（没有接入大模型：只爬内置方法能解的阶梯；加 --learn 可以学新方程）"))
        steps = 0
        for step in explore(agent, args.steps, propose_new=args.propose, only=args.only, time_limit=args.time):
            steps += 1
            mark = {"verified": "✓", "candidate": "?", "failed": "✗"}[step.status]
            extra = f"，误差 {_fmt(step.error)}，求解 {step.solver_runs} 次，{step.seconds:.1f} 秒" if step.status != "failed" or step.method else ""
            print(f"{mark} {step.line()}{extra}" + ("  ↑ 新的一级" if step.climbed and step.level else ""))
        if not steps:
            print("没有能做的题了：所有方向都学完、卡住或需要大模型。用 --show 查看笔记。")
        print()
    data = summary(agent)
    print(f"方法笔记：已掌握 {data['mastered']}/{data['total']} 级" + (f"（{data['file']}）" if data["file"] else ""))
    status_text = {"open": "可以继续", "done": "全部学完", "stuck": "卡住（能力边界）", "needs_llm": "需要大模型"}
    for row in data["topics"]:
        best = next((lv for lv in reversed(row["levels_detail"]) if lv["method"]), None)
        method = f"{best['label']}：{best['method']}，n = {best['n']}" if best else "-"
        print(f"  {row['title']:<26} {row['mastered']:>2}/{row['levels']:<2} {status_text[row['status']]:<10} {method}")
        if args.show and row["status"] == "stuck":
            print(f"    └ {row['reason']}")
    for entry in data["found"]:
        result = f"{entry['method']}，n = {entry['n']}" if entry["method"] else entry["status"]
        print(f"  新题：{entry['title']}（{entry['equation']}，精度 {entry['tol']:g}）→ {result}")
    return 0


EXIT_CODES = {"verified": 0, "failed": 1, "candidate": 2}  # candidate: answer found, but not fully verified


def cmd_solve(args) -> int:
    data = json.loads(Path(args.problem).read_text(encoding="utf-8"))
    agent = _agent(args)
    try:
        problem = agent.equations.complete(problem_from_dict(data))
    except (TypeError, ValueError) as exc:
        print(f"题目有误：{exc}", file=sys.stderr)
        return 1
    report = agent.solve(problem, args.tol, learn=agent.brain is not None)
    if report.choice():
        print(report.choice())
    print(report.summary())
    print(report.cost_text())
    return EXIT_CODES[report.status]


PLANE_NAMES = {"convection_diffusion_2d": "2D 对流扩散方程", "fisher_kpp_2d": "2D Fisher–KPP 方程",
               "allen_cahn_2d": "2D Allen–Cahn 方程", "gray_scott": "Gray–Scott 方程（两个未知量，只测 v）"}


def cmd_assimilate(args) -> int:
    """Sparse-data assimilation from a problem file and a sensor file (or a generated demo)."""
    import numpy as np

    from . import observation
    from .assimilate import ASSIMILATORS, METHOD_NAMES, assimilate, leave_one_out
    from .problem import PDEProblem

    case = None
    if args.sensors is not None and args.sensors < 1:  # v3.1.1: 0 used to fall back to the default silently
        print("传感器个数至少是 1", file=sys.stderr)
        return 2
    if args.demo:
        from .da_exam import burgers_case, heat_case

        if args.equation == "rayleigh_benard":
            from .da_exam import convection_case

            args.sensors = 64 if args.sensors is None else args.sensors
            if not args.data:
                print("没给 --data：用自己的求解器生成一个 Ra 1e6 的合成文件（The Well 同样的格式，256×129 网格，第一次约两三分钟）……")
            try:
                case = convection_case(args.data, args.trajectory, args.start, args.end, args.sensors, args.layout,
                                       seed=args.seed)
            except (ImportError, OSError, ValueError) as exc:
                print(f"读不了数据：{exc}（读 HDF5 需要 pip install -e \".[well]\"）", file=sys.stderr)
                return 1
        elif args.equation == "kolmogorov":
            from .da_exam import kolmogorov_case

            args.sensors = 144 if args.sensors is None else args.sensors
            print("生成 2D Kolmogorov 演示题：128×128 真值先 spin-up 约 10 秒……")
            case = kolmogorov_case(seed=args.seed, sensors=args.sensors, kind=args.layout,
                                   t_final=args.t_final or 2.0)
        elif args.equation in PLANE_NAMES:
            from .plane_exam import demo_plane

            case = demo_plane(args.equation, args.seed, 36 if args.sensors is None else args.sensors, args.layout)
        elif args.equation == "burgers":
            case = burgers_case(seed=args.seed, sensors=6 if args.sensors is None else args.sensors, kind=args.layout,
                                model_error=args.model_error)
        elif args.equation == "advection":
            from .da_exam import advection_case

            case = advection_case(seed=args.seed, sensors=3 if args.sensors is None else args.sensors, kind=args.layout)
        elif args.equation in ("wave", "convection_diffusion", "fisher_kpp"):
            from .generic_exam import demo_case

            case = demo_case(args.equation, args.seed, 7 if args.sensors is None else args.sensors, args.layout)
        else:
            case = heat_case(seed=args.seed, sensors=6 if args.sensors is None else args.sensors, kind=args.layout)
        folder = Path(args.demo)
        folder.mkdir(parents=True, exist_ok=True)
        spec = {"problem": case.problem.to_dict(), "lf": {"coefficients": case.lf_coefficients}}
        (folder / "problem.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
        (folder / "sensors.csv").write_text(case.obs.to_csv(), encoding="utf-8")
        args.problem, args.obs = str(folder / "problem.json"), str(folder / "sensors.csv")
        names = {"burgers": "黏性 Burgers", "advection": "周期对流方程", "wave": "波动方程",
                 "convection_diffusion": "对流扩散方程", "fisher_kpp": "Fisher–KPP 方程",
                 "kolmogorov": "2D Kolmogorov 流（Re 1000）",
                 "rayleigh_benard": "Rayleigh–Bénard 对流（只测浮力）", **PLANE_NAMES}
        print(f"演示题（{names.get(args.equation, '热方程')}）写到了 {folder}/problem.json 和 "
              f"sensors.csv（{len(case.obs.sensors())} 个传感器，{args.layout} 布点；真值不写入文件，只用来在最后打分）")
    if not args.problem or not args.obs:
        print("需要题目文件和传感器文件：pde-agent assimilate problem.json --obs sensors.csv（或用 --demo 目录 生成一组）",
              file=sys.stderr)
        return 2
    try:
        data = json.loads(Path(args.problem).read_text(encoding="utf-8"))
        spec = data if "problem" in data else {"problem": data}
        problem = PDEProblem.from_dict(spec["problem"])
        lf_spec = spec.get("lf") or {}
        options = dict(spec.get("options") or {})
        if "n" in lf_spec:
            options["lf_n"] = int(lf_spec["n"])
        obs = observation.load(args.obs, args.noise)
    except (OSError, TypeError, ValueError, KeyError) as exc:
        print(f"读不了输入：{exc}", file=sys.stderr)
        return 1
    if args.tol is None and problem.kind not in ("kolmogorov", "rayleigh_benard"):
        args.tol = 0.1  # the 1-D default; the 2-D kinds keep None, which means their own default (0.5)
    if args.unknown or args.candidates:
        if problem.kind in ("kolmogorov", "rayleigh_benard") or problem.dim != 1:
            print("--unknown 和 --candidates 只用于一维时变方程", file=sys.stderr)
            return 2
        args.agent = True  # both are the agent's work
    if args.method == "mf_enkf" and problem.kind != "rayleigh_benard":
        print("mf_enkf（集合滤波）只用于 rayleigh_benard；其他方程用 mfvar", file=sys.stderr)
        return 2
    if args.method == "ensemble" and problem.kind in ("kolmogorov", "rayleigh_benard"):
        print("ensemble（通用集合平滑）只用于一维时变方程", file=sys.stderr)
        return 2
    if args.agent and (args.sensor_budget is not None or args.seconds is not None):
        return _assimilate_budget(args, case, problem, obs, lf_spec, options)
    if args.agent:
        if args.method == "ensemble":
            options["method"] = "ensemble"
        return _assimilate_agent(args, case, problem, obs, lf_spec, options)
    from .da_agent import DEDICATED

    if problem.dim == 2 and problem.kind not in DEDICATED:
        return _assimilate_plane(args, case, problem, obs, lf_spec, options)
    if args.method == "ensemble" or problem.kind not in DEDICATED:
        return _assimilate_ensemble(args, case, problem, obs, lf_spec, options)
    if problem.kind == "burgers":
        return _assimilate_burgers(args, case, problem, obs, lf_spec, options)
    if problem.kind == "kolmogorov":
        return _assimilate_kolmogorov(args, case, problem, obs, lf_spec, options)
    if problem.kind == "rayleigh_benard":
        return _assimilate_convection(args, case, problem, obs, options)
    methods = list(ASSIMILATORS) if args.compare else [args.method]
    sensors = obs.sensors()[:, 0]
    print(f"{len(obs)} 个读数，{sensors.size} 个传感器，位置 " + ", ".join(f"{v:.3g}" for v in sensors))
    header = f"{'方法':<22}{'观测拟合':>10}{'方程残差':>11}{'留一传感器':>12}{'耗时(秒)':>10}"
    if case is not None:
        header += f"{'真值误差(全时空)':>18}{'真值误差(末时刻)':>16}"
    print(header)
    rows, main = [], None
    for method in methods:
        try:
            result = assimilate(problem, obs, method, lf_coefficients=lf_spec.get("coefficients"), options=options)
            loso = leave_one_out(problem, obs, method, lf_coefficients=lf_spec.get("coefficients"),
                                 options=options) if args.loso else None
        except ValueError as exc:
            print(f"同化失败：{exc}", file=sys.stderr)
            return 1
        row = {"method": method, "obs_misfit": result.obs_misfit, "pde_residual": result.pde_residual,
               "loso_relative": None if loso is None else loso["relative"], "runtime": result.runtime,
               "info": result.info}
        line = (f"{METHOD_NAMES[method]:<18}{_fmt(result.obs_misfit, '.3g'):>12}{_fmt(result.pde_residual):>13}"
                f"{_fmt(row['loso_relative'], '.3g'):>12}{result.runtime:>12.2f}")
        if case is not None:
            score = case.score(result)
            row["true_error"] = score
            line += f"{score['space_time']:>16.3g}{score['final']:>18.3g}"
        print(line)
        rows.append(row)
        if method == args.method or main is None:
            main = result
    print("观测拟合：读数残差 ÷ 噪声标准差的均方根（≈1 说明拟合到噪声水平）；方程残差：每步 Crank–Nicolson 残差 ÷ 场的量级；"
          "留一传感器：轮流去掉一个传感器后预测它的读数，误差 ÷ 读数的均方根（不需要真值）")
    if main.method == "mfvar":
        verdict_rows = _verdict_loop(args, case, problem, obs, lf_spec, options)
        if verdict_rows:
            rows.append({"method": "verdict", "rounds": verdict_rows})
    if args.out:
        np.savez(args.out, x=main.x, t=main.times, u=main.u, lf=main.lf)
        print(f"{METHOD_NAMES[main.method]}的结果写到了 {args.out}（x、t、u[时间, 位置]、lf）")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return 0


def _assimilate_budget(args, case, problem, obs, lf_spec, options) -> int:
    """v3.8.0: the agent spends a budget of compute seconds and sensors on refining the LF model or adding sensors,
    whichever is expected to cut the error estimate more per share of budget (``da_budget``)."""
    from .da_budget import Budget, _fmt_where, demo_measure

    dedicated = problem.kind in ("heat", "rayleigh_benard")
    try:
        budget = Budget(args.seconds, args.sensor_budget or 0, args.goal)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    measure = None
    if case is not None:
        measure = demo_measure(case, tell=lambda p: print(f"  （演示：在 {_fmt_where(p)} 从隐藏真值读一组带噪读数）"))
    if case is None and budget.sensors:
        print("  （不是演示题：读不到新传感器，agent 只会按预算排出补测建议）")
    try:
        agent = _agent(args)
        agent.progress = lambda event: print(f"  · {event['text']}")
        if case is not None and not dedicated:
            _lend_exam_skill(agent, case, problem)
        report = agent.assimilate_on_budget(problem, obs, args.tol, budget, measure, lf_spec.get("coefficients"), options)
    except (ValueError, FloatingPointError) as exc:
        print(f"同化失败：{exc}", file=sys.stderr)
        return 1
    print(report.text())
    row = report.to_dict()
    if case is not None:
        answer = case.score(report.result if dedicated else report.result.result)
        key = "velocity_judged" if problem.kind == "rayleigh_benard" else next(iter(answer)) if "space_time" not in answer else "space_time"
        row["true_error"] = answer[key]
        print(f"  （隐藏真值打分：{'判定帧速度' if problem.kind == 'rayleigh_benard' else '全时空'}相对误差 {row['true_error']:.3g}）")
    if args.json:
        Path(args.json).write_text(json.dumps(row, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return 0


def _lend_exam_skill(agent: PDEAgent, case, problem) -> None:
    """A demo whose equation only the exam's skills can solve gets that solver for this command, nothing is installed."""
    from .generic_exam import SKILLS, shared_registry

    if case is None or problem.kind not in SKILLS or agent.registry.for_problem(problem):
        return
    registry, equations = shared_registry()
    if agent.equations.get(problem.kind) is None:
        agent.equations.add(equations.get(problem.kind))
    for spec in registry.for_problem(problem):
        agent.registry.register(spec)


def _compare_candidates(args, agent, problem, obs) -> int:
    """v3.12.0: which of several equations explains the same readings best."""
    from .equation_check import compare_equations

    try:
        comparison = compare_equations(agent.equations.complete(problem), obs, args.candidates)
    except (ValueError, FloatingPointError) as exc:
        print(f"比较失败：{exc}", file=sys.stderr)
        return 1
    print(comparison.text())
    if args.json:
        Path(args.json).write_text(json.dumps(comparison.to_dict(), ensure_ascii=False, indent=2, default=float),
                                   encoding="utf-8")
    return 0


def _assimilate_agent(args, case, problem, obs, lf_spec, options) -> int:
    """The agent decides: assimilate, judge, refine the LF model or ask for a sensor (``PDEAgent.assimilate``)."""
    import numpy as np

    agent = _agent(args)
    _lend_exam_skill(agent, case, problem)
    if args.candidates:
        return _compare_candidates(args, agent, problem, obs)
    unknown = [n for n in re.split(r"[\s,，、]+", args.unknown or "") if n]
    agent.progress = lambda e: print(f"  · {e['text']}")
    rows = []
    for step in range(max(0, args.add if case is not None else 0) + 1):
        try:
            report = agent.assimilate(problem, obs, args.tol, args.budget, lf_spec.get("coefficients"), options,
                                      loso=args.loso, learn=args.learn, unknown=unknown or None)
        except (ValueError, FloatingPointError) as exc:
            print(f"同化失败：{exc}", file=sys.stderr)
            return 1
        print(report.text())
        row = report.to_dict()
        if case is not None and problem.kind == "rayleigh_benard":
            row["true_error"] = case.score(report.result)["velocity_judged"]
            print(f"  （隐藏真值打分：判定帧上的速度相对误差 {row['true_error']:.3g}）")
        elif case is not None:
            row["true_error"] = case.score(report.result)["space_time"]
            print(f"  （隐藏真值打分：全时空相对误差 {row['true_error']:.3g}）")
        rows.append(row)
        if case is None or report.recommendation is None or step == args.add:
            break
        if problem.kind == "rayleigh_benard":
            px, py = report.recommendation.x, report.recommendation.y
            obs = case.with_sensor(obs, (px, py), seed=step)
            print(f"  （演示：在 (x, y) = ({px:.3g}, {py:.3g}) 从隐藏真值读一组浮力，重新交给 agent）")
        elif problem.kind == "kolmogorov":
            from .da_eval import with_sensor_2d

            px, py = report.recommendation.x, report.recommendation.y
            obs = with_sensor_2d(case, obs, px, py, added=step)
            print(f"  （演示：在 (x, y) = ({px:.3g}, {py:.3g}) 从隐藏真值读一组涡量，重新交给 agent）")
        elif hasattr(case, "with_sensor"):
            px, py = report.recommendation.x, report.recommendation.y
            obs = case.with_sensor(obs, (px, py), seed=step)
            print(f"  （演示：在 (x, y) = ({px:.3g}, {py:.3g}) 从隐藏真值读一组带噪读数，重新交给 agent）")
        elif problem.dim == 1:
            from .da_eval import with_sensor

            obs = with_sensor(case, obs, report.recommendation.x, added=step)
            print(f"  （演示：在 x = {report.recommendation.x:.3g} 从隐藏真值读一组带噪读数，重新交给 agent）")
        else:
            break
    if args.out and problem.kind == "rayleigh_benard":
        r = report.result
        np.savez(args.out, x=r.x, y=r.y, t=r.times, b=r.b, u=r.u, v=r.v)
        print(f"结果写到了 {args.out}（x、y、t、b/u/v[帧, x, y]）")
    elif args.out and problem.kind == "kolmogorov":
        r = report.result
        np.savez(args.out, x=r.x, t=r.times, w=r.w, lf=r.lf)
        print(f"结果写到了 {args.out}（x、t、w[帧, y, x]、lf）")
    elif args.out and problem.dim == 2:
        _save_plane(args.out, report.result)
    elif args.out:
        r = report.result
        std = report.std()
        extra = {name: a for name, a in (("lf", r.lf), ("std", std)) if a is not None}
        np.savez(args.out, x=r.x, t=r.times, u=r.u, **extra)
        print(f"结果写到了 {args.out}（x、t、u[时间, 位置]" + "".join(f"、{k}" for k in extra) + "）")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return 0


def _assimilate_ensemble(args, case, problem, obs, lf_spec, options) -> int:
    """v3.10.0: any 1-D time-dependent equation with a solver in the registry (learned skills included)."""
    import numpy as np

    from .da_agent import DEDICATED
    from .ensemble_da import METHOD_NAMES, METHODS, assimilate_ensemble

    if args.method == "gappy_pod":
        print("gappy_pod 只用于热方程、kolmogorov 和 rayleigh_benard；其他方程用 ensemble、interp 或 lf", file=sys.stderr)
        return 2
    agent = _agent(args)
    _lend_exam_skill(agent, case, problem)
    main_method = "ensemble" if args.method in ("mfvar", "ensemble") else args.method
    options = {**options, "_progress": lambda stage, text: print(f"  · {text}")}
    options.pop("method", None)
    rows, main = [], None
    try:
        if problem.kind not in DEDICATED:
            problem = agent.assimilation_problem(problem, args.learn)
        eq = agent.equations.get(problem.kind)
        time_order = eq.time_order if eq is not None and eq.time_order else 1
        for method in METHODS if args.compare else [main_method]:
            result = assimilate_ensemble(problem, obs, agent.registry, method, lf_spec.get("coefficients"), options,
                                         time_order)
            row = {"method": method, "obs_misfit": result.obs_misfit, "runtime": result.runtime, "info": result.info}
            if case is not None:
                row["true_error"] = case.score(result)
            rows.append(row)
            if method == main_method:
                main = result
    except (ValueError, FloatingPointError) as exc:
        print(f"同化失败：{exc}", file=sys.stderr)
        return 1
    print(f"{len(obs)} 个读数，{len(obs.sensors())} 个传感器；求解器 {main.info['solver']}，n = {main.info['n']}")
    header = f"{'方法':<20}{'观测拟合':>10}{'集合离散度':>12}{'耗时(秒)':>10}"
    if case is not None:
        header += f"{'真值误差(全时空)':>18}{'真值误差(末时刻)':>16}"
    print(header)
    for row in rows:
        line = (f"{METHOD_NAMES[row['method']]:<18}{_fmt(row['obs_misfit'], '.3g'):>12}"
                f"{_fmt(row['info'].get('spread'), '.3g'):>14}{row['runtime']:>12.2f}")
        if case is not None:
            line += f"{row['true_error']['space_time']:>16.3g}{row['true_error']['final']:>18.3g}"
        print(line)
    print("观测拟合：读数残差 ÷ 噪声标准差的均方根（≈1 说明拟合到噪声水平）；集合离散度：各成员的标准差 ÷ 场的量级，"
          "是算法对误差的自估，可能偏小，不能当作可信判定；要判定请加 --agent")
    if args.out:
        extra = {name: a for name, a in (("lf", main.lf), ("std", main.std)) if a is not None}
        np.savez(args.out, x=main.x, t=main.times, u=main.u, **extra)
        print(f"{METHOD_NAMES[main.method]}的结果写到了 {args.out}（x、t、u[时间, 位置]" + "".join(f"、{k}" for k in extra) + "）")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return 0


def _save_plane(path, r) -> None:
    import numpy as np

    extra = {name: a for name, a in (("lf", r.lf), ("std", r.std)) if a is not None}
    np.savez(path, x=r.x, y=r.y, t=r.times, u=r.u, components=np.array(r.components), **extra)
    print(f"结果写到了 {path}（x、y、t、u[时间, 未知量, y, x]" + "".join(f"、{k}" for k in extra) + "）")


def _assimilate_plane(args, case, problem, obs, lf_spec, options) -> int:
    """v3.13.0: any smooth 2-D equation or small system on a periodic box."""
    from .plane_da import METHODS, assimilate_plane

    names = {"ensemble": "通用二维同化", "interp": "只插值", "lf": "纯低保真"}
    main_method = {"mfvar": "ensemble"}.get(args.method, args.method)
    if main_method not in METHODS:
        print("二维通用方程用 ensemble、interp 或 lf", file=sys.stderr)
        return 2
    options = {**options, "question": False, "_progress": lambda stage, text: print(f"  · {text}")}
    options.pop("method", None)
    rows, main = [], None
    try:
        for method in METHODS if args.compare else [main_method]:
            result = assimilate_plane(problem, obs, args.tol, method, lf_spec.get("coefficients"), options)
            row = {"method": method, "obs_misfit": result.obs_misfit, "runtime": result.runtime,
                   "spread": result.info.get("spread")}
            if case is not None:
                row["true_error"] = case.score(result)
            rows.append(row)
            if method == main_method:
                main = result
    except (ValueError, FloatingPointError) as exc:
        print(f"同化失败：{exc}", file=sys.stderr)
        return 1
    print(f"{len(obs)} 个读数，{len(obs.sensors())} 个传感器")
    print(f"{'方法':<16}{'观测拟合':>10}{'不确定度':>10}{'耗时(秒)':>10}" + (f"{'读数量的真值误差':>16}{'全部未知量':>12}" if case is not None else ""))
    for row in rows:
        line = f"{names[row['method']]:<14}{_fmt(row['obs_misfit'], '.3g'):>12}{_fmt(row['spread'], '.3g'):>14}{row['runtime']:>12.2f}"
        if case is not None:
            line += f"{_fmt(row['true_error']['observed'], '.3g'):>18}{_fmt(row['true_error']['space_time'], '.3g'):>16}"
        print(line)
    print("不确定度是算法对误差的自估，不能当作可信判定；要判定请加 --agent")
    if args.out:
        _save_plane(args.out, main)
    if args.json:
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return 0


def _assimilate_burgers(args, case, problem, obs, lf_spec, options) -> int:
    """Viscous Burgers: MF-VarDA by Gauss-Newton over one window, and rolling short windows."""
    import numpy as np

    from .burgers_da import assimilate_burgers, rolling
    from .observation import relative_l2

    windows = max(1, int(args.windows))
    sensors = obs.sensors()[:, 0]
    print(f"{len(obs)} 个读数，{sensors.size} 个传感器，位置 " + ", ".join(f"{v:.3g}" for v in sensors))
    lf_coefficients = lf_spec.get("coefficients")
    runs = []
    try:
        if args.compare or windows == 1:
            single = assimilate_burgers(problem, obs, lf_coefficients,
                                        {**options, "nt": int(options.get("nt", 64)) * windows})
            runs.append(("单窗口（全时段一次）", single))
        if windows > 1:
            runs.append((f"滚动窗口（{windows} 段）", rolling(problem, obs, windows, lf_coefficients, options)))
    except ValueError as exc:
        print(f"同化失败：{exc}", file=sys.stderr)
        return 1
    header = f"{'方法':<20}{'观测拟合':>10}{'Gauss–Newton 步':>16}{'耗时(秒)':>10}"
    if case is not None:
        header += f"{'真值误差(全时空)':>18}{'低保真误差':>12}"
    print(header)
    rows = []
    for name, result in runs:
        row = {"method": result.method, "obs_misfit": result.obs_misfit, "pde_residual": result.pde_residual,
               "runtime": result.runtime, "windows": result.info.get("windows"),
               "gauss_newton_steps": result.info.get("gauss_newton_steps")}
        line = (f"{name:<18}{_fmt(result.obs_misfit, '.3g'):>12}{result.info.get('gauss_newton_steps', 0):>14}"
                f"{result.runtime:>14.2f}")
        if case is not None:
            truth = case.truth_on(result.x, result.times)
            row["true_error"] = relative_l2(result.u, truth)
            row["lf_error"] = relative_l2(result.lf, truth)
            line += f"{row['true_error']:>16.3g}{row['lf_error']:>16.3g}"
        print(line)
        rows.append(row)
    print("观测拟合：读数残差 ÷ 噪声的均方根（≈1 拟合到噪声水平；单窗明显大于 1 而滚动窗接近 1，说明模型本身有误差，"
          "该用短窗口）")
    main = runs[-1][1]
    if args.out:
        np.savez(args.out, x=main.x, t=main.times, u=main.u, lf=main.lf)
        print(f"结果写到了 {args.out}（x、t、u[时间, 位置]、lf）")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return 0


def _assimilate_kolmogorov(args, case, problem, obs, lf_spec, options) -> int:
    """2-D Kolmogorov flow: 4D-Var in rolling windows, the baselines with --compare, the verdict on the last window."""
    import numpy as np

    from .identifiability import STATE_NAMES
    from .kolmogorov_da import METHODS, assimilate_kolmogorov

    names = {"lf": "LF（32² 粗网格）", "interp": "传感器插值", "gappy_pod": "LF-Gappy POD", "mfvar": "MF-VarDA（4D-Var）"}
    tol = args.tol  # None: the 2-D default; an explicit 0.1 stays 0.1 (v3.1.1)
    print(f"{len(obs)} 个读数，{len(obs.sensors())} 个涡量传感器，读数时刻 {len(np.unique(obs.times))} 个")
    header = f"{'方法':<20}{'观测拟合':>10}{'耗时(秒)':>10}{'每帧(秒)':>10}"
    if case is not None:
        header += f"{'涡量误差':>10}{'速度误差':>10}"
    print(header)
    rows, main = [], None
    for method in (METHODS if args.compare else (args.method,)):  # v3.1.1: --method was ignored here
        try:
            result = assimilate_kolmogorov(problem, obs, method, lf_spec.get("coefficients"), options,
                                           verify=method == "mfvar" and args.loso, tol=tol)
        except ValueError as exc:
            print(f"同化失败：{exc}", file=sys.stderr)
            return 1
        frames = max(result.times.size - 1, 1)
        row = {"method": method, "obs_misfit": result.obs_misfit, "runtime": result.runtime,
               "seconds_per_frame": result.runtime / frames}
        line = f"{names[method]:<16}{_fmt(result.obs_misfit, '.3g'):>12}{result.runtime:>12.1f}{row['seconds_per_frame']:>11.2f}"
        if case is not None:
            score = case.score(result)
            row["true_error"] = score
            line += f"{score['space_time']:>12.3g}{score['velocity']:>12.3g}"
        print(line)
        rows.append(row)
        if method == "mfvar" or main is None:
            main = result
    print("误差都按 64² 网格能分辨的尺度算（真值先截到它的 2/3 波段）；观测拟合 = 读数残差 ÷ (噪声 + 网格看不到的小涡) 的均方根")
    v = main.info.get("verdict")
    if v is not None:
        for w in main.info["per_window"]:
            print(f"  窗口 [{w['t0']:g}, {w['t1']:g}]：L-BFGS {w['iterations']} 步，读数拟合 {_fmt(w['misfit'], '.3g')}σ")
        print(f"判定（最后一个窗口）：{STATE_NAMES[v['state']]}，容差 {v['tol']:g}；留出估计误差 {_fmt(v['predicted'], '.3g')}，"
              f"传感器最大空洞 {_fmt(v['coverage'], '.2f')}（要求 ≤ {v['coverage_needed']:.2f}）")
        for reason in v["reasons"]:
            print(f"  · {reason}")
        if v["recommend"] is not None and v["state"] != "verified":
            print(f"  建议补测：在 (x, y) = ({v['recommend'][0]:.2f}, {v['recommend'][1]:.2f}) 加一个传感器（{v['recommend_why']}）")
        if case is not None and "last_window" in case.score(main):
            print(f"  （隐藏真值：最后一个窗口的误差 {case.score(main)['last_window']:.3g}）")
        rows.append({"method": "verdict", **{k: v[k] for k in ("state", "action", "tol", "predicted", "misfit",
                                                                   "coverage", "recommend")}})
    if args.out:
        np.savez(args.out, x=main.x, t=main.times, w=main.w, lf=main.lf)
        print(f"结果写到了 {args.out}（x、t、w[帧, y, x]、lf）")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return 0


def _assimilate_convection(args, case, problem, obs, options) -> int:
    """Rayleigh-Benard: buoyancy readings only; the LF ensemble filter infers the velocity, baselines with --compare."""
    import numpy as np

    from .convection_da import METHODS, assimilate_convection
    from .identifiability import STATE_NAMES

    names = {"lf": "LF（64×33 粗网格）", "interp": "浮力插值", "gappy_pod": "LF-Gappy POD", "mf_enkf": "MF-EnKF（集合滤波）"}
    method = "mf_enkf" if args.method == "mfvar" else args.method  # mfvar is the 1-D name of the main method
    if method not in METHODS:
        print(f"Rayleigh–Bénard 的方法：{', '.join(METHODS)}", file=sys.stderr)
        return 2
    print(f"{len(obs)} 个浮力读数，{len(obs.sensors())} 个传感器，读数时刻 {len(np.unique(obs.times))} 个；速度不测")
    header = f"{'方法':<20}{'观测拟合':>10}{'耗时(秒)':>10}{'每帧(秒)':>10}"
    if case is not None:
        header += f"{'浮力误差':>10}{'速度误差':>10}"
    print(header)
    rows, main = [], None
    for m in (METHODS if args.compare else (method,)):
        try:
            result = assimilate_convection(problem, obs, m, options, verify=m == "mf_enkf" and args.loso, tol=args.tol)
        except ValueError as exc:
            print(f"同化失败：{exc}", file=sys.stderr)
            return 1
        row = {"method": m, "obs_misfit": result.obs_misfit, "runtime": result.runtime,
               "seconds_per_frame": result.info["seconds_per_frame"]}
        line = f"{names[m]:<16}{_fmt(result.obs_misfit, '.3g'):>12}{result.runtime:>12.1f}{row['seconds_per_frame']:>11.2f}"
        if case is not None:
            score = case.score(result)
            row["true_error"] = score
            line += f"{score['b_judged']:>12.3g}{_fmt(score.get('velocity_judged'), '.3g'):>12}"
        print(line)
        rows.append(row)
        if m == method or main is None:
            main = result
    if case is not None:
        print("误差：最后 25% 的帧上的相对 L2（浮力按偏离导热剖面算；真值先挪到 64×33 网格）；插值只给浮力，没有速度")
    v = main.info.get("verdict")
    if v is not None:
        print(f"判定（最后 {100 * main.info.get('judge_share', 0.25):.0f}% 的帧）：{STATE_NAMES[v['state']]}，容差 {v['tol']:g}；"
              f"速度误差估计 {_fmt(v['predicted'], '.3g')}，留出浮力误差 {_fmt(v['held_out_b'], '.3g')}，"
              f"新息一致性 {_fmt(v['consistency'], '.2f')}，传感器最大空洞 {_fmt(v['coverage'], '.2f')}")
        for reason in v["reasons"]:
            print(f"  · {reason}")
        if v["recommend"] is not None and v["state"] != "verified":
            print(f"  建议补测：在 (x, y) = ({v['recommend'][0]:.2f}, {v['recommend'][1]:.2f}) 加一个浮力传感器"
                  f"（{v['recommend_why'] or '速度集合分歧最大的地方'}）")
        if v.get("scales"):  # v3.9.0
            mine = [r for r in rows if r["method"] == method]
            truth_scales = (mine[0].get("true_error") or {}).get("scales") if mine and case is not None else None
            print("分尺度判定（同一时间窗）：")
            for k, q in v["scales"].items():
                est = f"，估计值 {q['estimate']:.4g}" if q.get("estimate") is not None else ""
                line = (f"  {q['name']}：{STATE_NAMES[q['state']]}，误差估计 {_fmt(q['predicted'], '.3g')}，"
                        f"tol {q['tol']:g}{est}")
                if truth_scales:
                    line += f"；真值误差 {truth_scales[k]:.3g}"
                print(line)
        rows.append({"method": "verdict", **{k: v[k] for k in ("state", "action", "tol", "predicted", "held_out_b",
                                                                   "consistency", "coverage", "recommend", "scales")}})
    if args.out:
        np.savez(args.out, x=main.x, y=main.y, t=main.times, b=main.b,
                 **({"u": main.u, "v": main.v} if main.u is not None else {}))
        print(f"结果写到了 {args.out}（x、y、t、b/u/v[帧, x, y]）")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return 0


def cmd_invert(args) -> int:
    """Find the heat diffusivity alpha from sparse readings, with 95% intervals and an identifiability state."""
    from . import observation
    from .inversion import invert_alpha
    from .problem import PDEProblem

    case = None
    if args.demo:
        from .da_exam import heat_case

        t_final = args.t_final if args.t_final else (12.0 if args.steady else 0.5)
        read_from = args.read_from if args.read_from is not None else (10.0 if args.steady else 0.0)
        case = heat_case(seed=args.seed, sensors=args.sensors, kind=args.layout, t_final=t_final,
                         read_from=read_from, alpha_guess=args.guess)
        folder = Path(args.demo)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "problem.json").write_text(json.dumps(case.problem.to_dict(), ensure_ascii=False, indent=2),
                                             encoding="utf-8")
        (folder / "sensors.csv").write_text(case.obs.to_csv(), encoding="utf-8")
        args.problem, args.obs = str(folder / "problem.json"), str(folder / "sensors.csv")
        print(f"演示题写到了 {folder}：真 α = {case.alpha:g}（不写入文件），告诉反演的猜测值 α = {args.guess:g}，"
              f"读数取在 t ∈ ({read_from:g}, {t_final:g}]")
    if not args.problem or not args.obs:
        print("需要题目文件和传感器文件：pde-agent invert problem.json --obs sensors.csv（或用 --demo 目录 生成一组）",
              file=sys.stderr)
        return 2
    try:
        data = json.loads(Path(args.problem).read_text(encoding="utf-8"))
        problem = PDEProblem.from_dict(data.get("problem", data))
        obs = observation.load(args.obs, args.noise)
        result = invert_alpha(problem, obs, search=tuple(args.search) if args.search else None)
    except (OSError, TypeError, ValueError, KeyError) as exc:
        print(f"反演失败：{exc}", file=sys.stderr)
        return 1
    print(result.text())
    out = result.to_dict()
    if case is not None:
        out["true_alpha"] = case.alpha
        out["covers_truth"] = result.covers(case.alpha)
        print(f"  （隐藏真值：α = {case.alpha:g}，{'在' if out['covers_truth'] else '不在'} 95% 似然区间内）")
    if args.json:
        Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return 0


def _verdict_loop(args, case, problem, obs, lf_spec, options) -> list[dict]:
    """Judge the MF-VarDA answer; if it is not VERIFIED, recommend the next sensor. In a demo, ``--add k`` then
    reads that sensor from the hidden truth and goes again, up to k times."""
    from .active_sensing import recommend
    from .identifiability import VERIFIED, assess, posterior

    rounds = []
    for step in range(max(0, args.add if case is not None else 0) + 1):
        try:
            result, verdict, judged = assess(problem, obs, args.tol, lf_spec.get("coefficients"), options, args.loso)
        except ValueError as exc:
            print(f"判定失败：{exc}", file=sys.stderr)
            return rounds
        sensors = obs.sensors()[:, 0]
        if step:
            print(f"第 {step} 次补测后（{sensors.size} 个传感器）")
        print(verdict.text())
        row = {"sensors": sensors.tolist(), "state": verdict.state, "predicted": verdict.evidence.predicted,
               "loso": verdict.evidence.loso}
        if case is not None:
            row["true_error"] = case.score(result)["space_time"]
            print(f"  （隐藏真值打分：全时空相对误差 {row['true_error']:.3g}）")
        if verdict.state == VERIFIED:
            rounds.append(row)
            break
        rec = recommend(posterior(problem, obs, result, options), result.u, obs, r_need=verdict.evidence.r_need,
                        report=judged)
        print(rec.text())
        row["recommended_x"] = rec.x
        rounds.append(row)
        if case is None or step == args.add:
            break
        from .da_eval import with_sensor

        obs = with_sensor(case, obs, rec.x, added=step)
        print(f"  （演示：在 x = {rec.x:.3g} 从隐藏真值读一组带噪读数，重新同化）")
    return rounds


def cmd_ask(args) -> int:
    args.learn = True
    agent = _agent(args)
    report = agent.ask(args.text, args.tol)
    p = report.problem
    print(f"理解为：{p.kind}（{p.equation or p.signature()}），区域 {p.domain}"
          + (f"，t ∈ [0, {p.t_final:g}]" if p.t_final else ""))
    if p.description:
        print(f"假设：{p.description}")
    print(report.summary())
    print(report.cost_text())
    return EXIT_CODES[report.status]


def cmd_study(args) -> int:
    """v4.0.0: a description and a CSV file in, a report out; asks when something needed is not said."""
    from .identifiability import UNVERIFIED, VERIFIED
    from .report import save
    from .study import run_study

    args.learn = True
    table = Path(args.csv).read_text(encoding="utf-8-sig")
    try:
        agent = _agent(args)
        agent.progress = lambda event: print(f"  {event['text']}", file=sys.stderr, flush=True)
        answers = []
        for text in args.answer or []:
            question, eq, answer = text.partition("=")
            answers.append((question.strip(), answer.strip()) if eq else ("补充说明", text.strip()))
        plan = agent.study(args.description, table, answers)
        rounds = 0
        while plan.questions and not args.no_ask and sys.stdin.isatty() and rounds < 3:
            print("有几点要先问清楚：")
            for q in plan.questions:
                print(f"  {q.text()}")
                answers.append((q.question, input("  > ").strip() or "不知道"))
            plan = agent.study(args.description, table, answers)
            rounds += 1
        if plan.unsupported:
            print(f"这个问题目前算不了：{plan.unsupported}")
            return 1
        if plan.questions:
            print("还没有开始算，要先回答：")
            for q in plan.questions:
                print(f"  {q.text()}")
            print('把答案写进描述，或者加 --answer "问题=答案" 再运行一次。')
            return 3
        print(f"题目：{plan.title}\n  方程 {plan.form['equation']}")
        for line in [*plan.conversions, *(f"假设：{a}" for a in plan.assumptions)]:
            print(f"  · {line}")
        if args.plan_only:
            return 0
        report = run_study(plan, agent, args.seconds)
    except (LLMError, RuntimeError, ValueError, FloatingPointError) as exc:
        print(f"没有算成：{exc}", file=sys.stderr)
        return 1
    print(report.text())
    files = save(args.report, plan, report, answers)
    print(f"报告：{files[0]}（整个场在 {files[1].name}，题目和判定的原始记录在 {files[2].name}）")
    return {VERIFIED: 0, UNVERIFIED: 1}.get(report.state, 2)


def cmd_learn(args) -> int:
    args.learn = True
    data = json.loads(Path(args.problem).read_text(encoding="utf-8"))
    agent = _agent(args)
    problem = agent.equations.complete(problem_from_dict(data))
    outcome = agent.learn(problem, reason=args.reason or "user asked for a new method")
    if outcome.success:
        print(f"学会了 {outcome.solver}（{outcome.rounds} 轮）：{outcome.message}")
        return 0
    print(f"学习失败（{outcome.rounds} 轮）：{outcome.message}")
    if outcome.report:
        print(outcome.report.feedback())
    return 1


def cmd_bench(args) -> int:
    from .benchmark import ode_reference_problems, reference_problems, run_benchmark

    problems = ode_reference_problems() if args.ode else reference_problems()
    if args.problem:
        unknown = set(args.problem) - {b.name for b in problems}
        if unknown:
            print(f"没有这道基准题：{', '.join(sorted(unknown))}（可选：{', '.join(b.name for b in problems)}）", file=sys.stderr)
            return 1
        problems = [b for b in problems if b.name in args.problem]
    if args.tol:
        for bench in problems:
            bench.tol = args.tol
    agent = _agent(args)  # its registry includes learned skills
    scores = []
    print(f"{'基准题':<20} {'方法':<32} {'结果':<6} {'n':>5} {'误差':>9} {'耗时(秒)':>9} {'实测阶':>6}")
    for score in run_benchmark(problems, agent.registry, args.method, agent.home, not args.no_agent, args.budget):
        scores.append(score)
        best = score.best
        for m in score.methods:
            run = m.best or (m.runs[-1] if m.runs else None)
            mark = " ★" if m is best else ""
            outcome = "达到" if m.best else {"unstable": "发散", "error": "出错"}.get(m.outcome, "未达到")
            print(f"{score.bench.name:<20} {m.method + mark:<32} {outcome:<6} {run.n if run else '-':>5} "
                  f"{_fmt(run.error if run else None):>9} {_fmt(m.time_to_tol, '.4f'):>9} {_fmt(m.observed_order, '.2f'):>6}")
        if not score.methods:
            print(f"{score.bench.name:<20} （没有能解这类问题的方法）")
        a = score.agent
        if a:
            outcome = "达到" if a.success else "未达到"
            overhead = f"  是最快方法的 {score.agent_overhead:.1f} 倍" if score.agent_overhead else ""
            print(f"{score.bench.name:<20} {'agent → ' + (a.method or '-'):<32} {outcome:<6} {a.n or '-':>5} "
                  f"{_fmt(a.error):>9} {a.runtime:>9.4f} {'':>6}  求解 {a.solver_runs} 次{overhead}")
    if not args.no_agent:
        picked = [s for s in scores if s.best and s.agent and s.agent.success]
        best_pick = sum(s.agent.method == s.best.method for s in picked)
        print(f"agent 解出 {sum(bool(s.agent and s.agent.success) for s in scores)}/{len(scores)} 道，"
              f"其中 {best_pick}/{len(picked)} 道选中了最快的方法")
    if args.json:
        Path(args.json).write_text(json.dumps([s.to_dict() for s in scores], ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"详细结果已写入 {args.json}")
    return 0


def _rate(part: int, whole: int) -> str:
    return f"{part}/{whole}（{100 * part / whole:.0f}%）" if whole else "0/0"


def cmd_eval_da_inversion(args) -> int:
    from .da_eval import run_inversion_eval
    from .inversion import STATE_NAMES as INV_NAMES

    count = [0]

    def show(kind, row):
        if kind == "coverage":
            count[0] += 1
            if count[0] % 10 == 0 or not row["covers"]:
                lo, hi = row["interval"]
                print(f"  真值 {row['truth']} 第 {row['rep'] + 1:>3} 次噪声：α = {row['alpha']:.4g}，区间 [{lo:.4g}, {hi:.4g}]"
                      + ("" if row["covers"] else "  ← 没盖住"))
        else:
            print(f"  近稳态题 {row['seed']}：{INV_NAMES[row['state']]}，瞬态信号 {row['signal']:.2g}σ"
                  + ("" if row["flagged"] else "  ← 没报出来"))

    print(f"α 反演：每个隐藏真值重复 {args.reps} 次噪声（真 α = 0.05，告诉反演的猜测值 0.1）")
    report = run_inversion_eval(reps=args.reps, progress=show)
    s = report["summary"]
    lo, hi = s["band"]
    print(f"95% 似然区间覆盖率 {s['coverage']:.0%}（要在 {lo:.0%}–{hi:.0%}）；Fisher 区间 {s['coverage_fisher']:.0%}；"
          f"估计均值 {s['alpha_mean']:.4g}，标准差 {s['alpha_sd']:.2g}")
    print(f"近稳态采样被标为不可辨识或弱可辨识：{s['steady_flagged']}/{s['steady']}")
    if args.json:
        Path(args.json).write_text(json.dumps({"inversion": report}, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.gate and (not lo <= s["coverage"] <= hi or s["steady_flagged"] < s["steady"]):
        print("门禁：覆盖率不在范围内或近稳态没被标出", file=sys.stderr)
        return 1
    return 0


def cmd_eval_da_burgers(args) -> int:
    from .da_eval import run_burgers_eval

    def show(r):
        print(f"  种子 {r['seed']}，黏性误差 {r['model_error']:+.0%}：单窗 {r['single']:.3g}（拟合 {r['single_misfit']:.2g}σ），"
              f"滚动 {r['rolling']:.3g}（拟合 {r['rolling_misfit']:.2g}σ），低保真 {r['lf']:.3g}"
              + ("" if r["rolling_wins"] else "  ← 单窗更好"))

    print("Burgers：单窗口 vs 滚动窗口（4 段），全时空相对 L2 误差（隐藏 Cole–Hopf 真值）")
    report = run_burgers_eval(progress=show)
    me, pf = report["summary"]["model_error"], report["summary"]["perfect"]
    print(f"模型有误差：滚动窗赢 {me['rolling_wins']}/{me['cases']}，中位误差 单窗 {me['single_median']:.3g} → "
          f"滚动 {me['rolling_median']:.3g}（低保真 {me['lf_median']:.3g}）")
    if pf:
        print(f"模型完全正确：滚动窗赢 {pf['rolling_wins']}/{pf['cases']}，中位误差 单窗 {pf['single_median']:.3g}，"
              f"滚动 {pf['rolling_median']:.3g}（这时单窗用上了全部读数来定初值，通常更好）")
    if args.json:
        Path(args.json).write_text(json.dumps({"burgers": report}, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.gate and not me["rolling_median"] < me["single_median"]:
        print("门禁：模型有误差时滚动窗口没有降低误差", file=sys.stderr)
        return 1
    return 0


def cmd_eval_da_agent(args) -> int:
    from .da_eval import run_agent_eval
    from .da_agent import ACTION_NAMES

    names = {"verified": "可信", "candidate": "候选", "unverified": "拒答"}

    def show(r):
        print(f"  {r['name']:<26}{'充分' if r['group'] == 'sufficient' else '欠观测':<6}{names[r['state']]:<6}"
              f"真值误差 {r['error']:.3g}，{r['rounds']} 轮，LF 网格 {r['lf_n']}，{ACTION_NAMES[r['action']]}"
              + ("  ← 假可信" if r["false_verified"] else ""))

    print("同化评测（agent 自己调度：从很粗的 LF 网格 4 出发，自己决定加密还是请求补测）")
    report = run_agent_eval(progress=show)
    s = report["summary"]
    print(f"假可信：{s['false_verified']}/{s['verified']}；欠观测题被拒：{s['under_flagged']}/{s['under']}"
          f"（其中请求补测 {s['under_asked_sensor']}）；充分布点判为可信：{s['sufficient_verified']}/{s['sufficient']}")
    print(f"加密了 LF 的题：{s['refined']}/{s['cases']}；最多用了 {s['max_rounds']} 轮（预算 {s['budget']} 轮）")
    if args.json:
        Path(args.json).write_text(json.dumps({"da_agent": report}, ensure_ascii=False, indent=2, default=float),
                                   encoding="utf-8")
    if args.gate and (s["false_verified"] or s["max_rounds"] > s["budget"]):
        print("门禁：出现假可信，或超出预算", file=sys.stderr)
        return 1
    return 0


def cmd_eval_da_kolmogorov(args) -> int:
    from .da_eval import run_kolmogorov_eval
    from .identifiability import STATE_NAMES

    print("2D Kolmogorov 同化评测（Re 1000，128² 真值，64² 4D-Var，32² LF；各题并行跑，几分钟）")
    print(f"{'题目':<32}{'判定':<18}{'4D-Var':>8}{'LF':>8}{'插值':>8}{'POD':>8}{'末窗真值':>9}{'留出估计':>9}{'每帧秒':>8}")

    def show(r):
        print(f"{r['name']:<32}{STATE_NAMES[r['state']]:<18}{r['error']:>8.3f}{r['lf']:>8.3f}{r['interp']:>8.3f}"
              f"{r['gappy_pod']:>8.3f}{r['last_window']:>9.3f}{_fmt(r['predicted'], '.3f'):>9}{r['seconds_per_frame']:>8.2f}"
              + ("  ← 假可信" if r["false_verified"] else ""))

    report = run_kolmogorov_eval(progress=show)
    s = report["summary"]
    m, mv = s["median"], s["median_velocity"]
    print(f"涡量误差中位数：4D-Var {m['error']:.3f}，LF {m['lf']:.3f}，插值 {m['interp']:.3f}，LF-Gappy POD {m['gappy_pod']:.3f}")
    print(f"速度误差中位数：4D-Var {mv['mfvar']:.3f}，LF {mv['lf']:.3f}，插值 {mv['interp']:.3f}，LF-Gappy POD {mv['gappy_pod']:.3f}")
    print(f"4D-Var 三个基线全赢：{s['beats_all']}/{s['cases']}；假可信：{s['false_verified']}/{s['verified']}；"
          f"欠观测题被拒：{s['under_flagged']}/{s['under']}；最慢每帧 {s['max_seconds_per_frame']:.2f} 秒")
    if args.json:
        Path(args.json).write_text(json.dumps({"kolmogorov": report}, ensure_ascii=False, indent=2, default=float),
                                   encoding="utf-8")
    worse = any(m["error"] >= m[b] for b in ("lf", "interp", "gappy_pod"))
    if args.gate and (s["false_verified"] or worse or s["under_flagged"] < s["under"]):
        print("门禁：出现假可信、欠观测题被判可信，或 4D-Var 的中位误差没有全赢基线", file=sys.stderr)
        return 1
    return 0


def cmd_eval_da_sensing(args) -> int:
    from .da_eval import run_convection_sensing_eval

    names = {"none": "不补测", "random": "随机", "hole": "几何空洞", "variance": "速度方差", "gain": "G(s)"}

    def show(r):
        print(f"  {r['name']:<34} 种子 {r['seed']}  " + "  ".join(f"{names[k]} {r[k]:.3f}" for k in names)
              + f"  判定 {r['state_before']} → {r.get('state_after')}")

    print(f"对流补测闭环：每种策略补 {args.add} 个浮力传感器，从隐藏真值读数后重算，判定帧速度误差（两个滤波种子平均）")
    try:
        report = run_convection_sensing_eval(add=args.add, progress=show, path=getattr(args, "data", None))
    except (ImportError, OSError, ValueError) as exc:
        print(f"评测跑不了：{exc}（读 HDF5 需要 pip install -e \".[well]\"）", file=sys.stderr)
        return 1
    s = report["summary"]
    print(f"{'策略':<10}{'平均':>8}{'中位':>8}{'赢不补测':>10}{'赢随机':>8}{'最好':>6}")
    for k, name in names.items():
        t = s["table"][k]
        print(f"{name:<10}{t['mean']:>8.3f}{t['median']:>8.3f}{t['beats_none']:>10}{t['beats_random']:>8}{t['best']:>6}")
    print(f"agent 默认建议：{names[s['advised']]}；补测后翻成可信 {s['flipped']}/{s['cases']}，其中假可信 {s['false_verified_after']}；"
          f"总耗时 {s['wall_seconds']:.0f} 秒")
    if args.json:
        Path(args.json).write_text(json.dumps({"sensing": report}, ensure_ascii=False, indent=2, default=float),
                                   encoding="utf-8")
    if args.gate and s["false_verified_after"]:
        print("门禁：补测后出现假可信", file=sys.stderr)
        return 1
    return 0


def cmd_eval_da_convection(args) -> int:
    import math

    from .da_eval import run_convection_eval
    from .identifiability import STATE_NAMES

    if args.ra and any(not (math.isfinite(r) and r > 0) for r in args.ra):
        print("--ra 必须是正数", file=sys.stderr)
        return 2
    where = f"The Well 文件（{args.data}）" if args.data else "自己求解器生成的合成文件（The Well 同样格式）"
    lf_n = args.lf_n or 64
    mode = (f"agent 从 {lf_n}×{lf_n // 2 + 1} 起步，覆盖够但不可信时加密到 128×65" if args.agent
            else f"低保真 {lf_n}×{lf_n // 2 + 1}")
    if args.closure == "smagorinsky":
        mode += "；超过网格 Ra 上限时按真实 Ra 跑并加 Smagorinsky 涡粘"
    print(f"Rayleigh–Bénard 同化评测：只测浮力，反推速度；数据 = {where}；{mode}；各题并行跑")
    print(f"{'题目':<36}{'判定':<18}{'EnKF速度':>9}{'LF速度':>8}{'POD速度':>8}{'浮力':>7}{'插值浮力':>9}{'速度估计':>9}{'每帧秒':>7}")

    def show(r):
        print(f"{r['name']:<36}{STATE_NAMES[r['state']]:<18}{_fmt(r['velocity_judged'], '.3f'):>9}"
              f"{_fmt(r['lf_velocity'], '.3f'):>8}{_fmt(r['gappy_pod_velocity'], '.3f'):>8}{_fmt(r['b_judged'], '.3f'):>7}"
              f"{_fmt(r['interp_b'], '.3f'):>9}{_fmt(r['predicted'], '.3f'):>9}{_fmt(r['seconds_per_frame'], '.2f'):>7}"
              + (f"  LF {r['lf_n']}，{r['rounds']} 轮" if args.agent else "")
              + ("  ← 假可信" if r["false_verified"] else "") + (f"  ← 没算完：{r['failed']}" if r["failed"] else ""),
              flush=True)

    try:
        report = run_convection_eval(args.data, progress=show, trajectories=args.trajectories, lf_n=args.lf_n,
                                     agent=bool(args.agent), closure=args.closure, **({"ras": tuple(args.ra)} if args.ra else {}))
    except (ImportError, OSError, ValueError) as exc:
        print(f"评测跑不了：{exc}（读 HDF5 需要 pip install -e \".[well]\"）", file=sys.stderr)
        return 1
    s = report["summary"]
    print("校准曲线（每个 Ra：判定帧速度误差中位数，和各判定所占比例）")
    print(f"{'Ra':>8}{'题数':>5}{'EnKF':>8}{'LF':>8}{'POD':>8}{'可信':>7}{'拒答(非可信)':>13}{'不可信':>8}{'假可信':>7}{'没算完':>7}")
    for c in s["curve"]:
        print(f"{c['Ra']:>8.0e}{c['cases']:>5}{_fmt(c['velocity'], '.3f'):>8}{_fmt(c['lf'], '.3f'):>8}"
              f"{_fmt(c['gappy_pod'], '.3f'):>8}{c['verified']:>7.0%}{c['refused']:>13.0%}{c['unverified']:>8.0%}"
              f"{c['false_verified']:>7}{c['failed']:>7}")
    print(f"EnKF 速度赢 LF：{s['beats_lf']}/{s['compared_lf']}；三个基线全赢：{s['beats_all']}/{s['compared_all']}"
          + (f"（{s['baselines_failed']} 道有基线没算出来，不计入比较）" if s["baselines_failed"] else "") + "；"
          f"agent 各轮合计 {s['agent_seconds']:.0f} 秒；"
          f"假可信：{s['false_verified']}/{s['verified']}；欠观测题被拒：{s['under_flagged']}/{s['under']}；"
          f"最慢每帧 {_fmt(s['max_seconds_per_frame'], '.2f')} 秒；总耗时 {s['wall_seconds']:.0f} 秒"
          + (f"；{s['failed']} 道没算完（低保真发散或超时，按拒答计）" if s["failed"] else ""))
    if args.json:
        Path(args.json).write_text(json.dumps({"convection": report}, ensure_ascii=False, indent=2, default=float),
                                   encoding="utf-8")
    low = [c for c in s["curve"] if c["Ra"] <= 1e6 * 1.01]
    worse = any(c["velocity"] is None or c["lf"] is None or c["velocity"] >= c["lf"] for c in low)
    scale_false = _print_scale_counts(report["cases"])
    if args.gate and (s["false_verified"] or s["under_flagged"] < s["under"] or worse or scale_false):
        print("门禁：出现假可信（含分尺度判定）、欠观测题被判可信，或 Ra ≤ 1e6 时 EnKF 的速度误差中位数没赢 LF",
              file=sys.stderr)
        return 1
    return 0


def cmd_eval_da_scales(args) -> int:
    """v3.9.0: the high-Ra ablation (Ra x sensors x LF grid x closure) and the per-scale verdicts' calibration."""
    from .convection_scales import NAMES, SCALES
    from .da_eval import run_scales, scale_ablation_specs, scale_random_specs
    from .identifiability import STATE_NAMES

    specs = scale_ablation_specs(ras=tuple(args.ra) if args.ra else (1e6, 1e7, 1e8)) + scale_random_specs()
    print(f"对流高 Ra 消融 + 分尺度判定：{len(specs)} 题（消融网格 + 随机校准题），各题并行跑；"
          "128×65 的题每题 15–30 分钟，云端 4 核合计约 1.5 小时")

    def show(r):
        if r.get("failed"):
            print(f"  {r['name']}（LF {r['lf_n']}，{r['closure']}）：没算完：{r['failed']}", flush=True)
            return
        parts = [f"{NAMES[k]} {STATE_NAMES[r[k]['state']]} 估 {_fmt(r[k]['predicted'], '.3f')} 真 {r[k]['error']:.3f}"
                 for k in ("velocity",) + SCALES]
        print(f"  {r['name']}（LF {r['lf_n']}，{r['closure']}）：" + "；".join(parts), flush=True)

    report = run_scales(specs, progress=show)
    summ = report["summary"]

    def cell(q):
        return (f"{q[VERIFIED_KEY]}/{q['candidate']}/{q['unverified']} {_fmt(q['median_error'], '.3f')}"
                f"（LF {_fmt(q['median_lf_error'], '.3f')}）")

    print("消融（每格：可信/候选/拒答 判定帧真值误差中位（纯 LF 的））：")
    keys = ("velocity",) + SCALES
    print("  配置".ljust(44) + "".join(f"{NAMES[k]:<26}" for k in keys))
    for name, part in summ["ablation"].items():
        print(f"  {name:<42}" + "".join(f"{cell(part[k]):<28}" for k in keys))
    false = 0
    for label, group in (("全部", "all"), ("LF 按真实 Ra 跑", "true_ra"), ("LF 降了 Ra（有模型偏差）", "biased"),
                         ("随机题 tune 半", "tune"), ("随机题 test 半", "test")):
        print(f"{label}：")
        for k in keys:
            q = summ[group][k]
            if not q["cases"]:
                continue
            r = q["true_over_predicted"]
            print(f"  {NAMES[k]}（tol {_fmt(q['tol'], 'g')}）：{q['cases']} 题，可信 {q[VERIFIED_KEY]}（假 {q['false_verified']}），"
                  f"候选 {q['candidate']}（合格 {q['candidate_good']}），拒答 {q['unverified']}（其实合格 {q['unverified_good']}）；"
                  f"真值 ÷ 估计 中位 {_fmt(r['median'], '.2f')} 最大 {_fmt(r['max'], '.2f')}，≤ 1 的占 {_fmt(r['share_le_1'], '.0%')}")
        if group == "all":
            false = sum(summ["all"][k]["false_verified"] for k in keys)
    if args.json:
        Path(args.json).write_text(json.dumps({"scales": report}, ensure_ascii=False, indent=2, default=float),
                                   encoding="utf-8")
    if args.gate and false:
        print("门禁：出现假可信", file=sys.stderr)
        return 1
    return 0


VERIFIED_KEY = "verified"


def _print_scale_counts(rows: list[dict]) -> int:
    """v3.9.0: per-scale verdict counts of the exam rows; returns the number of false VERIFIED among them."""
    from .convection_scales import NAMES, SCALES

    false = 0
    parts = []
    for k in SCALES:
        qs = [r["scales"][k] for r in rows if r.get("scales")]
        if not qs:
            continue
        ver = [q for q in qs if q["state"] == "verified"]
        bad = sum(1 for q in ver if q["error"] > q["tol"])
        false += bad
        cand = [q for q in qs if q["state"] == "candidate"]
        parts.append(f"{NAMES[k]} 可信 {len(ver)}（假 {bad}）/ 候选 {len(cand)} / 拒答 {len(qs) - len(ver) - len(cand)}")
    if parts:
        print("分尺度判定（v3.9.0）：" + "；".join(parts))
    return false


CAL_NAMES = {"heat": "1D 热方程", "kolmogorov": "2D Kolmogorov", "convection": "Rayleigh–Bénard 对流",
             "generic": "任意 1D 方程（通用判定）"}
CAL_METRIC = {"heat": "全时空场的相对 L2", "kolmogorov": "末窗涡量的相对 L2", "convection": "判定帧速度的相对 L2",
              "generic": "全时空场的相对 L2"}
CAL_GATE_UPPER = 0.05  # --gate: the false-verified rate's 95% upper bound must stay below this
CAL_GATE_ENOUGH = 59  # fewer VERIFIED answers than this cannot push the bound under 5% even without a false one
CAL_GATE_COVERAGE = 0.95  # --gate: true error <= predicted / SAFETY in at least this share of the cases


def _pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def _print_calibration(family: str, c: dict, window: str | None, tol: float) -> None:
    st = c["states"]
    q = c["ratio_quantiles"] or {}
    print(f"判定：可信 {st['verified']} / 候选 {st['candidate']} / 拒答 {st['unverified']}；"
          f"真值误差在容差内的 {c['good']} 题（全答时的风险 {_pct(c['base_risk'])}）")
    print(f"假可信率 {c['false_verified']}/{c['verified']} = {_pct(c['false_verified_rate'])}"
          f"（95% 上界 {_pct(c['false_verified_upper'])}）；可信召回率 {_pct(c['verified_recall'])}"
          f"（真值合格的题里判为可信的比例）；候选里真值合格 {c['candidate_good']}/{c['candidates']}，"
          f"拒答里其实合格 {c['refused_good']}/{c['refused']}")
    if c["estimates"]:
        print(f"误差估计覆盖率：真值 ≤ 估计 {_pct(c['estimate_coverage'])}，≤ 估计 ÷ {c['safety']:g} "
              f"{_pct(c['estimate_coverage_safety'])}；真值 ÷ 估计 中位 {q['median']:.2f}，90% 分位 {q['q90']:.2f}，"
              f"最大 {q['max']:.2f}；只看估计时不出错的门槛 估计/容差 ≤ {_fmt(c['safe_threshold'], '.2f')}"
              + ("（现在可信要离散度的 2.5 倍加求解器误差 ≤ 容差，另有其他检查）" if family == "generic" else
                 f"（现在可信要 ≤ {c['safety']:g}，另有其他检查）"))
    print(f"  {'估计/容差':<12}{'题数':>5}{'真值/容差中位':>14}{'超容差':>8}")
    for b in c["reliability"]:
        name = "没有估计" if b.get("no_estimate") else (f"[{b['from']:g}, {b['to']:g})" if b["to"] != float("inf")
                                                       else f"≥ {b['from']:g}")
        print(f"  {name:<12}{b['cases']:>5}{_fmt(b['median_error_over_tol'], '.2f'):>14}"
              f"{(str(b['missed']) + '/' + str(b['cases'])) if b['cases'] else '–':>8}")
    pts = "  ".join(f"{100 * p['coverage']:.0f}%:{_pct(p['risk'])}" for p in c["curve_points"])
    print(f"风险–覆盖曲线（先答最有把握的：可信 → 候选 → 拒答，同一判定里按 估计/容差 从小到大）：{pts}")
    op = c["operating_points"]
    print(f"AURC {_fmt(c['aurc'], '.4f')}（按真值误差排的理想顺序 {_fmt(c['aurc_oracle'], '.4f')}，全答 {_pct(c['base_risk'])}）；"
          f"只答可信：覆盖 {_pct(op['verified']['coverage'])}，风险 {_pct(op['verified']['risk'])}；"
          f"可信 + 候选：覆盖 {_pct(op['verified_or_candidate']['coverage'])}，风险 {_pct(op['verified_or_candidate']['risk'])}")


def _print_equations(equations: dict) -> None:
    from .generic_exam import FAMILY_NAMES

    print("分方程（误差是中位数；“隐藏”的方程完全没有参与定阈值）：")
    print(f"  {'方程':<22}{'题数':>4}{'可信':>5}{'假可信':>6}{'召回':>8}{'误差':>9}{'低保真':>8}{'插值':>8}{'专用':>8}{'赢过两个基线':>12}")
    for name, e in equations.items():
        c, m = e["calibration"], e["median"]
        label = FAMILY_NAMES[name] + ("（隐藏）" if e["split"] == "hidden" else "")
        print(f"  {label:<20}{e['cases']:>5}{c['verified']:>6}{c['false_verified']:>7}{_pct(c['verified_recall']):>10}"
              f"{_fmt(m['error'], '.4f'):>10}{_fmt(m['error_lf'], '.3f'):>9}{_fmt(m['error_interp'], '.3f'):>9}"
              f"{_fmt(m['error_dedicated'], '.4f'):>9}{e['beats_baselines']:>8}/{e['cases']}"
              + (f"  没算完 {e['failed']}" if e["failed"] else ""))


def cmd_eval_da_equations(args) -> int:
    """v3.12.0: unknown coefficients (interval coverage), wrong equations (pointed out, never VERIFIED)."""
    from .equation_exam import COVERAGE_NAMES, WRONG_KINDS, run_exam

    def show(row, done, total):
        if done % 20 == 0 or done == total:
            print(f"  {done}/{total}", file=sys.stderr, flush=True)

    report = run_exam(args.cases or 40, progress=show)
    s = report["summary"]
    t = s["totals"]
    print("系数反演：猜测值偏最多 2 倍，95% 区间包住真值的比例")
    for family, c in s["coverage"].items():
        print(f"  {COVERAGE_NAMES[family]}：{c['covered']}/{c['intervals']} = {c['rate']:.1%}，不可辨识 {c['unidentifiable']}，"
              f"算不出 {c['failed']}，每题 {c['seconds']:.1f} 秒")
    print("写错的方程（场至少差 10%）：指出 / 回答分辨不了 / 没发现 / 判可信")
    for kind, c in s["wrong"].items():
        print(f"  {WRONG_KINDS[kind][2]}：{c['pointed_out']}/{c['cases']}，{c['blind']}，{c['missed']}，{c['verified']}，"
              f"每题 {c['seconds']:.1f} 秒")
    if t["wrong"]:
        print(f"  合计指出 {t['pointed_out']}/{t['wrong']} = {t['pointed_out'] / t['wrong']:.1%}，判可信 {t['wrong_verified']}")
    print("方程写对、系数未知，整个 agent：可信 / 假可信")
    for family, c in s["unknown"].items():
        print(f"  {COVERAGE_NAMES[family]}：{c['verified']}/{c['cases']}，{c['false']}（达到精度的有 {c['good']}），每题 {c['seconds']:.1f} 秒")
    print(f"用时 {report['runtime']:.0f} 秒，种子 {report['seed']}")
    for why in s["failures"]:
        print(f"没通过：{why}", file=sys.stderr)
    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return 1 if args.gate and s["failures"] else 0


def cmd_eval_study(args) -> int:
    """v4.0.0: 20 Chinese descriptions read by a language model; with ``--flow`` flows from a sentence and a CSV to the verdict."""
    from .study_fixtures import ReferenceBrain, run_study_eval, run_whole_eval, summary

    llm = None
    if not args.reference:
        import os

        home, variable = Path(args.home) if args.home else default_home(), PROVIDERS[args.llm][1]
        key = Settings(home).key(args.llm) or os.environ.get(variable)
        if not key:
            print(f"要用大模型读描述，可是没有 API key：在网页的“设置”里填，或者设置 {variable}。"
                  "（加 --reference 用标准答案代替大模型，只检查后面的步骤）", file=sys.stderr)
            return 2
        args.learn = True
        brain = _brain(args)
        llm = {"provider": args.llm, "model": args.model, "api_key": key}
    else:
        brain = ReferenceBrain()
    if args.flow:
        return _eval_study_flow(args, llm)
    names = {"right": "建模正确", "asked": "问对了", "asked_needlessly": "多问了", "wrong": "建错了", "failed": "没建成"}

    def show(row):
        print(f"  {row['name']:<22}{names[row['outcome']]}" + (f"：{row['detail']}" if row["detail"] else "")
              + ("".join(f"\n      问：{q}" for q in row["questions"])), flush=True)

    print("20 段中文描述加 CSV：方程、边界、单位要建对，缺了东西要问" + ("（标准答案，不经过大模型）" if args.reference else ""))
    rows = run_study_eval(brain, show)
    s = summary(rows)
    print(f"通过 {s['passed']}/{s['cases']} = {s['rate']:.0%}：建模正确 {s['right']}，该问的问对了 {s['asked']}，多问了 {s['asked_needlessly']}，"
          f"建错了 {s['wrong']}（其中该问没问 {s['missed_questions']}），没建成 {s['failed']}")
    whole = []
    if args.simulated:
        print(f"用按方程生成的带噪读数走完全程（每道 {args.simulated} 组，题目用标准答案）：")
        whole = run_whole_eval(args.simulated)
        for name in dict.fromkeys(r["name"] for r in whole):
            mine = [r for r in whole if r["name"] == name]
            count = {k: sum(r["state"] == k for r in mine) for k in ("verified", "candidate", "unverified", "failed")}
            errors = [r["error"] for r in mine if r["error"] is not None]
            print(f"  {name:<22}可信 {count['verified']}，候选 {count['candidate']}，拒答 {count['unverified']}，没算完 {count['failed']}，"
                  f"假可信 {sum(r['false'] for r in mine)}，误差最大 {_fmt(max(errors) if errors else None, '.3f')}（容差 {mine[0]['tol'] or 0.1:g}）")
        sure = sum(r["state"] == "verified" for r in whole)
        print(f"  合计可信 {sure}/{len(whole)}，假可信 {sum(r['false'] for r in whole)}")
    if args.json:
        Path(args.json).write_text(json.dumps({"rows": rows, "summary": s, "whole": whole, "llm": None if llm is None else args.llm}, ensure_ascii=False,
                                              indent=2), encoding="utf-8")
    if args.gate and s["rate"] < 0.9:
        print("没通过：要 ≥ 90%", file=sys.stderr)
        return 1
    if args.gate and any(r["false"] or r["state"] == "failed" for r in whole):
        print("没通过：有假可信或没算完的题", file=sys.stderr)
        return 1
    return 0


def _eval_study_flow(args, llm) -> int:
    from .flow_exam import RATIO, run_flow_exam

    states = {"verified": "可信", "candidate": "候选", "unverified": "拒答", "failed": "没算完"}

    def show(row, done, total):
        other = row["dedicated"]
        print(f"  {done}/{total} {row['name']}：{states[row['state']]}，速度误差 {_fmt(row['velocity'], '.3f')}，估计 {_fmt(row['predicted'], '.3f')}"
              + "".join(f"，{k} 误差 {v:.3f}" for k, v in row["others"].items())
              + (f"；专用算法 {_fmt(other['velocity'], '.3f')}（{states[other['state']]}）" if other else "")
              + f"，{row['seconds']:.0f} 秒" + (f"；{row['error']}" if row["error"] else ""), flush=True)

    print("一句话加一份 CSV，走完全程；全场数据到打分时才打开。" + ("数据：The Well（数值模拟，不是实测）" if args.data else "数据：自己的求解器在更细的网格上生成")
          + ("；描述由大模型读" if llm else "；描述用标准答案代替大模型"))
    report = run_flow_exam(args.data, llm, progress=show, short=args.short, reports=args.reports)
    s = report["summary"]
    print(f"  {'题目':<14}{'可信':>6}{'候选':>6}{'拒答':>6}{'假可信':>7}{'速度误差':>9}{'专用算法':>9}{'每题(秒)':>9}")
    for name, g in s["groups"].items():
        print(f"  {name:<16}{g['verified']:>6}/{g['cases']}{g['candidate']:>6}{g['unverified']:>8}{g['false']:>9}{_fmt(g['velocity'], '.3f'):>12}"
              f"{_fmt(g['dedicated'], '.3f'):>12}{g['seconds']:>11.0f}")
    if s["ratio"] is not None:
        print(f"Ra 1e6：速度误差的中位数是专用算法的 {s['ratio']:.2f} 倍（{s['compared']} 道同样的读数；要 ≤ {RATIO:g}）")
    print(f"用时 {report['runtime']:.0f} 秒")
    for why in s["failures"]:
        print(f"没通过：{why}", file=sys.stderr)
    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return 1 if args.gate and s["failures"] else 0


def cmd_eval_da_plane(args) -> int:
    """v3.13.0: any 2-D equation: right cases against the baselines, wrong equations."""
    from .plane_exam import NAMES, WRONG, run_plane_exam

    def show(row, done, total):
        if done % 20 == 0 or done == total:
            print(f"  {done}/{total}", file=sys.stderr, flush=True)

    report = run_plane_exam(args.cases or 40, progress=show)
    s = report["summary"]
    t = s["totals"]
    print("通用二维同化：误差是全时空、所有未知量合起来的相对 L2 中位数；插值只比有读数的那个未知量")
    print(f"  {'方程':<34}{'可信':>8}{'假可信':>8}{'达标':>6}{'误差':>8}{'低保真':>8}{'读数量误差':>10}{'插值':>8}{'赢过两个基线':>12}{'每题(秒)':>10}")
    for family, c in s["right"].items():
        print(f"  {NAMES[family]:<34}{c['verified']:>4}/{c['cases']}{c['false']:>8}{c['good']:>8}{c['error']:>10.3f}{c['lf']:>10.3f}"
              f"{c['observed']:>10.3f}{c['interp']:>12.3f}{c['beats']:>10}/{c['cases']}{c['seconds']:>10.1f}")
    if t["right"]:
        print(f"  合计可信 {t['verified']}/{t['right']}，假可信 {t['false']}"
              + (f"（95% 上界 {t['false_upper']:.1%}）" if t["false_upper"] is not None else "")
              + f"；方程写对却说对不上 {t['alarms']}")
    print("写错的方程（场至少差 10%）：指出 / 回答分辨不了 / 没发现 / 判可信")
    for kind, c in s["wrong"].items():
        print(f"  {WRONG[kind][2]}：{c['pointed_out']}/{c['cases']}，{c['blind']}，{c['missed']}，{c['verified']}，每题 {c['seconds']:.1f} 秒")
    if t["wrong"]:
        print(f"  合计指出 {t['pointed_out']}/{t['wrong']} = {t['pointed_out'] / t['wrong']:.1%}，判可信 {t['wrong_verified']}")
    print(f"用时 {report['runtime']:.0f} 秒，种子 {report['seed']}")
    for why in s["failures"]:
        print(f"没通过：{why}", file=sys.stderr)
    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return 1 if args.gate and s["failures"] else 0


def cmd_eval_da_calibration(args) -> int:
    from .da_eval import CALIBRATION_FAMILIES, run_calibration

    families = tuple(args.family or CALIBRATION_FAMILIES)
    counts = {f: args.cases for f in families} if args.cases else None
    print("可信判定校准：每类方程随机抽题（布局、传感器数、噪声、读数、种子都和评测题不重复），"
          "先判定，再拿隐藏真值打分；每类按题号分成两半（tune / test）")
    seen = [0]

    def show(r):
        seen[0] += 1
        if r["family"] != "heat" or seen[0] % 50 == 0:
            print(f"  [{seen[0]}] {CAL_NAMES[r['family']]} {r['name']}：{r['state']}，真值 {_fmt(r.get('error'), '.3f')}，"
                  f"估计 {_fmt(r.get('predicted'), '.3f')}，{r['runtime']:.0f} 秒"
                  + (f"  ← 没算完：{r['failed']}" if r.get("failed") else ""), flush=True)

    try:
        report = run_calibration(families, counts, progress=show, folder=getattr(args, "data", None))
    except (ImportError, OSError, ValueError) as exc:
        print(f"校准跑不了：{exc}", file=sys.stderr)
        return 1
    failures = []
    for family, part in report["families"].items():
        rows, summ = part["cases"], part["summary"]
        if not rows:
            continue
        tol = rows[0]["tol"]
        window = {"heat": "整个时空场（含初值）", "kolmogorov": "最后一个 4D-Var 窗口",
                  "convection": "最后 25% 的读数帧", "generic": "整个时空场（含初值）"}[family]
        print()
        print(f"== {CAL_NAMES[family]}：{len(rows)} 题，容差 {tol:g}（{CAL_METRIC[family]}）"
              + (f"；判定时间窗：{window}" if window else ""))
        _print_calibration(family, summ["all"], window, tol)
        sp = summ["splits"]
        if {"tune", "test"} <= set(sp):
            a, b = sp["tune"], sp["test"]
            print(f"两半对照：tune 假可信 {a['false_verified']}/{a['verified']}、召回 {_pct(a['verified_recall'])}、"
                  f"不出错门槛 {_fmt(a['safe_threshold'], '.2f')}；test 假可信 {b['false_verified']}/{b['verified']}、"
                  f"召回 {_pct(b['verified_recall'])}、不出错门槛 {_fmt(b['safe_threshold'], '.2f')}")
        if summ.get("equations"):
            _print_equations(summ["equations"])
        if summ.get("windows"):
            print("判定时间窗对照（同一批留出重跑，只换判定看的帧；真值误差也在同一段上算）：")
            print(f"  {'时间窗':<10}{'可信':>5}{'假可信':>7}{'95%上界':>9}{'召回':>8}{'覆盖(÷0.5)':>11}{'AURC':>8}")
            for key, w in summ["windows"].items():
                label = "全部帧" if float(key) >= 1 else f"最后 {100 * float(key):.0f}%"
                print(f"  {label:<10}{w['verified']:>5}{w['false_verified']:>7}{_pct(w['false_verified_upper']):>9}"
                      f"{_pct(w['verified_recall']):>8}{_pct(w['estimate_coverage_safety']):>11}{_fmt(w['aurc'], '.3f'):>8}")
        c = summ["all"]
        if family == "generic" and c["verified"] < CAL_GATE_ENOUGH:  # a short run (CI): too few for the bound
            if c["false_verified"]:
                failures.append(f"{CAL_NAMES[family]} 有 {c['false_verified']} 道假可信")
        elif c["verified"] and (c["false_verified_upper"] or 0) > CAL_GATE_UPPER:
            failures.append(f"{CAL_NAMES[family]} 假可信率 95% 上界 {_pct(c['false_verified_upper'])} > {_pct(CAL_GATE_UPPER)}")
        if c["estimate_coverage_safety"] is not None and c["estimate_coverage_safety"] < CAL_GATE_COVERAGE:
            failures.append(f"{CAL_NAMES[family]} 真值 ≤ 估计÷{c['safety']:g} 只有 {_pct(c['estimate_coverage_safety'])}"
                            f" < {_pct(CAL_GATE_COVERAGE)}")
    print(f"\n总耗时 {report['wall_seconds']:.0f} 秒")
    if args.json:
        Path(args.json).write_text(json.dumps({"calibration": report}, ensure_ascii=False, indent=2, default=float),
                                   encoding="utf-8")
        print(f"详细结果已写入 {args.json}")
    if args.gate and failures:
        print("门禁：" + "；".join(failures), file=sys.stderr)
        return 1
    return 0


def cmd_eval_da_budget(args) -> int:
    from .da_eval import BUDGET_SENSORS, run_budget_eval, run_convection_tradeoff

    if getattr(args, "convection", False):
        print("对流：加密 LF（64×33 → 128×65）和补几何空洞传感器各买到多少（判定帧速度误差：估计和真值），各题并行跑，云端 4 核约 35 分钟")

        def show_t(r):
            parts = []
            for label in ("base", "refine", "sensor1", "sensor2"):
                v = r.get(label)
                if v and "failed" not in v:
                    parts.append(f"{label} {v['state'][:4]} 估计 {_fmt(v['predicted'], '.3f')} 真值 {v['error']:.3f} {v['seconds']:.0f}s")
            print(f"  {r['name']}：" + "；".join(parts), flush=True)

        report = run_convection_tradeoff(progress=show_t, path=getattr(args, "data", None))
        names = {"refine": "加密到 128×65", "sensor1": "补 1 个传感器", "sensor2": "补 2 个传感器"}
        for where, part in report["summary"].items():
            print(f"{'传感器覆盖全域' if where == 'covered' else '有空洞'}：")
            for label, t in part.items():
                print(f"  {names.get(label, label)}：{t['cases']} 题，误差估计 ×{_fmt(t['predicted_ratio'], '.2f')}，"
                      f"真值误差 ×{_fmt(t['true_ratio'], '.2f')}，耗时是基础轮的 {_fmt(t['seconds_ratio'], '.1f')} 倍，"
                      f"判可信 {t['verified']}（假可信 {t['false_verified']}）")
        if args.json:
            Path(args.json).write_text(json.dumps({"tradeoff": report}, ensure_ascii=False, indent=2, default=float),
                                       encoding="utf-8")
        false = sum(t["false_verified"] for part in report["summary"].values() for t in part.values())
        if args.gate and false:
            print("门禁：出现假可信", file=sys.stderr)
            return 1
        return 0
    sensors = args.sensor_budget if args.sensor_budget is not None else BUDGET_SENSORS
    print(f"一维热方程预算调度：每题最多补 {sensors} 个传感器（从隐藏真值读），从 LF 网格 4 出发；"
          "三种策略：按预算调度 / 固定规则（先加密到收敛再补测）/ 只补测")
    report = run_budget_eval(sensors=sensors)
    names = {"schedule": "按预算调度", "rules": "固定规则", "sensors": "只补测"}
    print(f"{'策略':<10}{'可信':>6}{'假可信':>7}{'容差内':>7}{'用传感器':>9}{'每个可信':>9}{'计算秒':>8}{'加密次数':>9}{'中位误差':>9}")
    for policy, t in report["summary"].items():
        print(f"{names[policy]:<10}{t['verified']:>6}{t['false_verified']:>7}{t['within_tol']:>7}{t['sensors']:>9}"
              f"{_fmt(t['sensors_per_verified'], '.2f'):>9}{t['seconds']:>8.0f}{t['refined']:>9}{_fmt(t['median_error'], '.4f'):>9}")
    if args.json:
        Path(args.json).write_text(json.dumps({"budget": report}, ensure_ascii=False, indent=2, default=float),
                                   encoding="utf-8")
    false = sum(t["false_verified"] for t in report["summary"].values())
    s, r = report["summary"].get("schedule"), report["summary"].get("rules")
    worse = s is not None and r is not None and (s["verified"] < r["verified"] - 1 or s["sensors"] > r["sensors"])
    if args.gate and (false or worse):
        print("门禁：出现假可信，或按预算调度比固定规则可信更少 / 用的传感器更多", file=sys.stderr)
        return 1
    return 0


def cmd_eval_da(args) -> int:
    if getattr(args, "budget_eval", False):
        return cmd_eval_da_budget(args)
    if getattr(args, "equations", False):
        return cmd_eval_da_equations(args)
    if getattr(args, "plane", False):
        return cmd_eval_da_plane(args)
    if getattr(args, "calibration", False):
        return cmd_eval_da_calibration(args)
    if getattr(args, "sensing", False) and not getattr(args, "convection", False):
        print("--sensing 需要搭配 --convection 使用（例：pde-agent eval --da --convection --sensing）", file=sys.stderr)
        return 2
    if getattr(args, "convection", False) and getattr(args, "sensing", False):
        return cmd_eval_da_sensing(args)
    if getattr(args, "convection", False) and getattr(args, "scales", False):
        return cmd_eval_da_scales(args)
    if getattr(args, "convection", False):
        return cmd_eval_da_convection(args)
    if getattr(args, "kolmogorov", False):
        return cmd_eval_da_kolmogorov(args)
    if getattr(args, "agent", False):
        return cmd_eval_da_agent(args)
    if getattr(args, "inversion", False):
        return cmd_eval_da_inversion(args)
    if getattr(args, "burgers", False):
        return cmd_eval_da_burgers(args)
    from .da_eval import run_da_eval
    from .identifiability import STATE_NAMES

    names = {"verified": "可信", "candidate": "候选", "unverified": "拒答"}
    print(f"{'题目':<26}{'组':<6}{'判定':<6}{'真值误差':>9}{'预测误差':>9}{'留一':>8}   补测建议（推荐 vs 随机中位数）")

    def show(r):
        line = (f"{r.name:<26}{'充分' if r.group == 'sufficient' else '欠观测':<6}{names[r.state]:<6}"
                f"{r.error:>10.3g}{r.predicted:>10.3g}{_fmt(r.loso, '.3g'):>9}")
        if r.recommended_x is not None:
            line += (f"   x={r.recommended_x:.2f}：{r.error_after:.3g} vs {r.random_median:.3g}"
                     f"{'（赢）' if r.beats_random else '（输）'} → {names[r.state_after]}")
        if r.false_verified:
            line += "  ← 假可信"
        print(line)

    report = run_da_eval(progress=show)
    s = report["summary"]
    print()
    print(f"假可信（判为 {STATE_NAMES['verified']}，但隐藏误差超过 {report['tol']:g}）：{s['false_verified']}/{s['verified']}")
    print(f"欠观测题被拒（候选或拒答）：{s['under_flagged']}/{s['under']}；充分布点判为可信：{s['sufficient_verified']}/{s['sufficient']}")
    print(f"补 1 个推荐传感器比补 1 个随机传感器（随机 8 次的中位数）误差更小：{s['sensor_beats_random']}/{s['sensor_asked']}")
    print(f"补测后翻成可信：{s['flipped_to_verified']}/{s['sensor_asked']}（其中假可信 {s['flipped_false']}）")
    if args.json:
        Path(args.json).write_text(json.dumps({"da": report}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"详细结果已写入 {args.json}")
    if args.gate and (s["false_verified"] or s["flipped_false"]):
        print("门禁：出现假可信", file=sys.stderr)
        return 1
    return 0


def cmd_eval(args) -> int:
    if getattr(args, "study", False):
        return cmd_eval_study(args)
    if getattr(args, "da", False):
        return cmd_eval_da(args)
    from .evaluation import (ARMS, GROUPS, all_cases, dedupe, environment, gate_failures, memory_gain, run_eval,
                             run_parse_eval, summarize, test_order)

    report: dict = {"environment": environment()}
    failures: list[str] = []
    arms = {"train": "训练", "memory_off": "无经验", "memory_frozen": "冻结", "memory_online": "在线"}
    groups = {"param": "参数留出", "regularity": "正则性留出", "ood": "分布外"}
    if not args.parse_only:
        parts = tuple(args.only) if args.only else ("pde", "ode")
        cases, dropped = dedupe(all_cases(parts))
        n_train = sum(c.split == "train" for c in cases)
        tests = test_order(cases, args.seed)
        print(f"评测：训练集 {n_train} 道（带精确解练习，积累经验），测试集 {len(tests)} 道（藏起精确解，agent 自己估计误差，"
              f"再用精确解打分）；测试顺序：{'按列表' if args.seed is None else f'随机打乱，种子 {args.seed}'}")
        print("测试集：" + "，".join(f"{groups[g]} {sum(c.group == g for c in tests)} 道" for g in GROUPS))
        if dropped:
            print("去掉和前面数学上相同的题：" + "，".join(f"{c.name} = {twin.name}" for c, twin in dropped))
        print("经验模式：无经验（每题读空经验、不写入）/ 冻结（只读训练经验）/ 在线（从训练经验出发，边测边学）")
        print(f"{'组':<6} {'题目':<30} {'自报':<4} {'真实':<4} {'方法':<26} {'自估误差':>9} {'真实误差':>9} {'求解次数':>6}")

        def show(r):
            said = "成功" if r.reported else "失败"
            truth = "达标" if r.correct else "超差"
            flag = "  ← 假成功" if r.false_success else ""
            print(f"{arms[r.arm]:<6} {r.case.name:<30} {said:<4} {truth:<4} {r.method or '-':<26} "
                  f"{_fmt(r.claimed_error):>9} {_fmt(r.true_error):>9} {r.solver_runs:>8}{flag}")

        results = run_eval(cases, time_budget=args.budget, progress=show, seed=args.seed)
        print()
        print(f"{'':<8} {'自报成功':>10} {'真正达标':>10} {'假成功率':>14} {'保守失败':>6} {'求解次数':>8} {'工作量':>10} "
              f"{'耗时(秒)':>9}")
        summaries = {}
        for arm in ARMS:
            s = summarize(results, arm)
            summaries[arm] = s
            rate = _rate(s.false_success, s.reported)
            print(f"{arms[arm]:<8} {s.reported:>10}/{s.cases:<3} {s.correct:>7}/{s.cases:<3} {rate:>14} {s.missed:>8} "
                  f"{s.solver_runs:>8} {s.work:>10.3g} {s.runtime:>9.2f}")
        print("\n按留出方式（真正达标 / 题数，假成功）：")
        by_group = {}
        for g in GROUPS:
            row = {arm: summarize(results, arm, g) for arm in ARMS}
            by_group[g] = {arm: v.to_dict() for arm, v in row.items()}
            print(f"  {groups[g]:<8} " + "   ".join(f"{arms[a]} {v.correct}/{v.cases}，假成功 {v.false_success}"
                                                   for a, v in row.items()))
        gains = {arm: memory_gain(results, arm) for arm in ("memory_frozen", "memory_online")}
        print("\n经验收益（和无经验比，只算两边都真正达标的题；小于 1 表示省了）：")
        for arm, g in gains.items():
            if not g["both_correct"]:
                continue
            print(f"  {arms[arm]}：{g['both_correct']} 道题，求解次数 {g['runs_ratio']:.2f} 倍，工作量 {g['work_ratio']:.2f} 倍，"
                  f"耗时 {g['runtime_ratio']:.2f} 倍；方法相同 {g['same_method']} 道；只有它做对 {g['only_arm']} 道，"
                  f"只有无经验做对 {g['only_base']} 道")
        failures = gate_failures(results)
        if failures:
            print("假成功（自称达到精度，实际没有）：" + "；".join(failures))
        else:
            print("没有假成功：每个自称成功的答案都真的达到了精度")
        report["solve"] = {"seed": args.seed, "test_order": [c.name for c in tests],
                           "duplicates": [[c.name, twin.name] for c, twin in dropped],
                           "results": [r.to_dict() for r in results],
                           "summary": {k: v.to_dict() for k, v in summaries.items()},
                           "groups": by_group, "memory_gain": gains}

    want_parse = args.parse or args.parse_only
    if want_parse:
        from .llm import make_brain

        home = Path(args.home) if args.home else default_home()
        saved_key = Settings(home).key(args.llm)
        brain = make_brain(args.llm, args.model, log_path=home / "deepseek_requests.jsonl", api_key=saved_key or None)
        name, _ = PROVIDERS[args.llm]
        print(f"\n自然语言解析评测（{name}）：")

        def show_parse(r):
            print(f"  {'对' if r.ok else '错'}  {r.name:<22} {r.seconds:5.1f} 秒  {r.text}")
            for m in r.mismatches:
                print(f"      └ {m}")
            if r.error:
                print(f"      └ 出错：{r.error}")

        parsed = run_parse_eval(brain, progress=show_parse)
        print(f"解析正确 {_rate(sum(r.ok for r in parsed), len(parsed))}")
        report["parse"] = [r.to_dict() for r in parsed]
    elif not args.parse_only:
        print("\n（加 --parse 用大模型跑中文自然语言解析评测）")

    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"详细结果已写入 {args.json}")
    if args.gate and failures:
        print(f"评测门槛没有通过：{len(failures)} 个假成功")
        return 1
    return 0


def cmd_stats(args) -> int:
    agent = _agent(args)
    rows = agent.memory.summary()
    if not rows:
        print("还没有经验记录。先运行：pde-agent curriculum")
        return 0
    print(f"{'问题类别':<26} {'方法':<34} {'尝试':>4} {'成功':>4} {'平均工作量':>12}")
    for r in rows:
        print(f"{r['signature']:<26} {r['method']:<34} {r['tries']:>6g} {r['successes']:>6g} {_fmt(r['mean_work'], '.3g'):>14}")
    print(f"共 {len(agent.memory.episodes)} 次求解记录：{agent.memory.path}")
    if agent.memory.shared:
        print(f"另有 {len(agent.memory.shared)} 条来自经验中心的共享记录：{agent.memory.shared_path}")
    return 0


def cmd_sync(args) -> int:
    from .cloud import CloudError, HubClient, sync

    home = Path(args.home) if args.home else default_home()
    settings = Settings(home)
    cloud = settings.cloud
    url = args.url or cloud.get("url")
    token = args.token or (cloud.get("token") if url == cloud.get("url") else None)
    if not url or not token:
        print("还没有设置经验中心：pde-agent sync --url https://… --token …（或在网页设置里填）", file=sys.stderr)
        return 1
    try:
        client = HubClient(url, token)
        agent = _agent(args)
        result = sync(agent.memory, home, client)
        if args.url or args.token:  # remember them once they work
            settings.update_cloud(client.url, token, enabled=cloud.get("enabled", True))
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    except CloudError as exc:
        print(f"同步失败：{exc}", file=sys.stderr)
        return 2
    print(f"已同步 {client.url}：上传 {result.pushed} 条，下载 {result.pulled} 条新经验，"
          f"本机共有 {result.shared_total} 条共享经验")
    return 0


def cmd_hub(args) -> int:
    from .hub import Hub, default_hub_dir, make_hub_server

    hub = Hub(Path(args.data) if args.data else default_hub_dir())
    if args.hub_command == "add-member":
        try:
            token = hub.add_member(args.name)
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 1
        print(f"成员 {args.name} 的访问令牌（只显示这一次，发给他本人）：\n{token}")
        return 0
    if args.hub_command == "remove-member":
        if hub.remove_member(args.name):
            print(f"已移除 {args.name}，他的令牌立即失效（已上传的经验保留）")
            return 0
        print(f"没有成员 {args.name}", file=sys.stderr)
        return 1
    if args.hub_command == "members":
        stats = hub.stats()
        for name in sorted(hub.members()):
            print(f"{name}：上传 {stats['by_member'].get(name, 0)} 条")
        print(f"共 {stats['members']} 个成员，{stats['episodes']} 条经验，数据在 {hub.dir}")
        return 0
    if not hub.members():
        print("还没有成员。先运行：pde-agent hub add-member 你的名字", file=sys.stderr)
        return 1
    try:
        server = make_hub_server(hub, args.host, args.port)
    except OSError as exc:
        print(f"无法在 {args.host}:{args.port} 启动：{exc}", file=sys.stderr)
        return 1
    print(f"经验中心已启动：http://{args.host}:{server.server_address[1]}/（数据在 {hub.dir}，按 Ctrl+C 退出）")
    if args.host not in ("127.0.0.1", "localhost"):
        print("提醒：令牌会随每个请求发送，对外开放时请放在 HTTPS 反向代理后面（见 README）。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已退出")
    finally:
        server.server_close()
    return 0


def cmd_skills(args) -> int:
    agent = _agent(args)
    print(f"已知方程：{', '.join(eq.kind for eq in agent.equations)}")
    for spec in agent.registry:
        print(f"  [{'内置' if spec.origin == 'builtin' else '学会'}] {spec.name:<36} {spec.order:g} 阶  {spec.description}")
    return 0


def cmd_app(args) -> int:
    from .app import AppState, serve

    agent = _agent(args)
    try:
        serve(AppState(agent, args.llm, args.model, job_timeout=args.timeout), args.port,
              open_browser=not args.no_browser)
    except OSError as exc:
        print(f"无法在端口 {args.port} 启动：{exc}（换一个端口：--port 8766）", file=sys.stderr)
        return 1
    return 0


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("要是正整数")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pde-agent", description="会学习进化的 PDE 求解 agent")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--home", help="经验和技能的存放目录（默认 ~/.pde_agent 或 $PDE_AGENT_HOME）")
    parser.add_argument("--llm", choices=sorted(PROVIDERS),
                        help="用哪个大模型（默认：网页“设置”里选的；没选过时，只设置了 DEEPSEEK_API_KEY 就用 deepseek，否则用 claude）")
    parser.add_argument("--model", help="模型名（默认 Claude 用 claude-opus-5-5，DeepSeek 用 deepseek-flash）")
    parser.add_argument("--no-explore", action="store_true", help="只用已知最好的方法，不尝试新方法")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("curriculum", help="按课程表从基础方程开始练习")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--level", type=int, help="只做到这一级")
    p.add_argument("--frontier", action="store_true", help="包含需要学习新方法的课程")
    p.add_argument("--ode", action="store_true", help="常微分方程课程：第 0 阶段（不刚性）和第 1 阶段（刚性）")
    p.add_argument("--exam", action="store_true", help="期末考（没练过的参数）：默认考常微分方程第 0、1 阶段，加 --pde 考第 2–4 阶段")
    p.add_argument("--pde", action="store_true", help="偏微分方程课程第 2–4 阶段：抛物型、光滑双曲、有间断和激波的双曲方程")
    p.add_argument("--regret", action="store_true", help="最后一轮算后悔度：agent 的工作量 ÷ 最省方法在合适网格上跑一次的工作量")
    p.add_argument("--learn", "--claude", action="store_true", help="允许请大模型学习新方法")
    p.set_defaults(func=cmd_curriculum)

    p = sub.add_parser("solve", help="求解 JSON 描述的问题")
    p.add_argument("problem")
    p.add_argument("--tol", type=float, default=1e-3)
    p.add_argument("--learn", "--claude", action="store_true", help="没有合适方法时请大模型学习新方法")
    p.set_defaults(func=cmd_solve)

    p = sub.add_parser("assimilate", help="稀疏数据同化：低保真粗解 + 稀疏带噪传感器 + 方程，重构高分辨率时空场")
    p.add_argument("problem", nargs="?", help="题目 JSON：问题本身，或 {\"problem\": …, \"lf\": {\"coefficients\": …, \"n\": 16}}")
    p.add_argument("--obs", help="传感器读数：CSV（表头 x,t,value[,sigma]）或 JSON")
    p.add_argument("--method", choices=["mfvar", "mf_enkf", "gappy_pod", "interp", "lf", "ensemble"], default="mfvar",
                   help="同化方法（默认 mfvar：多保真变分同化；rayleigh_benard 用 mf_enkf 集合滤波，mfvar 等同于它；"
                        "没有专用算法的一维时变方程自动用 ensemble 通用集合平滑，热方程和 Burgers 也可以指定它）")
    p.add_argument("--learn", "--claude", action="store_true",
                   help="还没有能解这个方程的求解器时，先请大模型写一个（考试通过才用）")
    p.add_argument("--compare", action="store_true", help="所有方法都跑一遍对照（通用集合平滑对照纯低保真和插值）")
    p.add_argument("--noise", type=float, help="读数的噪声标准差（文件里没有 sigma 列时用）")
    p.add_argument("--no-loso", dest="loso", action="store_false", help="不算留一传感器误差")
    p.add_argument("--out", help="把重构的时空场写到这个 .npz 文件")
    p.add_argument("--json", help="把各方法的指标写到这个 JSON 文件")
    p.add_argument("--demo", help="先在这个目录生成一组热方程演示题（真值隐藏），再同化并用真值打分")
    p.add_argument("--layout", choices=["uniform", "random", "eccentric", "occluded"], default="uniform",
                   help="演示题的布点：均匀、随机、偏心、遮挡")
    p.add_argument("--sensors", type=int, help="演示题的传感器个数（默认 6；kolmogorov 默认 144；rayleigh_benard 默认 64）")
    p.add_argument("--seed", type=int, default=0, help="演示题的随机种子")
    p.add_argument("--tol", type=float, default=None,
                   help="可信判定的精度要求：全时空相对 L2 误差（默认 0.1；kolmogorov 默认 0.5，见 CHANGELOG）")
    p.add_argument("--add", type=int, default=0,
                   help="演示题：判定不可信时，按建议补测几次（从隐藏真值读数），看能否翻成可信")
    p.add_argument("--equation", choices=["heat", "burgers", "advection", "wave", "convection_diffusion",
                                             "fisher_kpp", "kolmogorov", "rayleigh_benard",
                                             "convection_diffusion_2d", "fisher_kpp_2d", "allen_cahn_2d", "gray_scott"],
                   default="heat",
                   help="演示题的方程（默认热方程；advection、wave、convection_diffusion、fisher_kpp 走通用集合平滑，"
                        "后两个的求解器是考试用的技能；kolmogorov = 2D 周期 Kolmogorov 流，Re 1000；"
                        "rayleigh_benard = 对流，只测浮力，默认 64 个传感器；最后四个走通用二维同化，默认 36 个传感器）")
    p.add_argument("--data", help="rayleigh_benard 演示题：The Well 的 HDF5 文件（不给就用自己求解器生成的合成文件）")
    p.add_argument("--trajectory", type=int, default=0, help="rayleigh_benard：文件里第几条轨迹（默认 0）")
    p.add_argument("--start", type=float, default=20.0, help="rayleigh_benard：读数从这个时刻之后开始（默认 20）")
    p.add_argument("--end", type=float, default=30.0, help="rayleigh_benard：读数到这个时刻为止（默认 30，每 0.25 一帧）")
    p.add_argument("--t-final", type=float, help="kolmogorov 演示题的时长（默认 2，每个 4D-Var 窗口 1 个时间单位）")
    p.add_argument("--agent", action="store_true",
                   help="交给 agent：自己判断 LF 是否太粗并加密，信息不足时请求补测（记进同化经验）")
    p.add_argument("--unknown", metavar="名字", help="不知道准确值的系数，用逗号隔开，最多 3 个，例如 c,D（v3.12.0）：和初值一起反演，"
                   "题目里写猜测值；自动用 --agent")
    p.add_argument("--candidates", nargs="+", metavar="方程", help="候选方程（v3.12.0），例如 \"u_t = D*u_xx\" "
                   "\"u_t + c*u_x = D*u_xx\"：用同一组读数比较哪个更符合，不做同化")
    p.add_argument("--budget", type=int, default=3, help="--agent：最多几轮“同化 + 判定”（默认 3）")
    p.add_argument("--seconds", type=float, help="--agent（v3.8.0）：计算预算（秒）；给了它或 --sensor-budget 就按预算调度")
    p.add_argument("--sensor-budget", type=int,
                   help="--agent（v3.8.0）：还能补几个传感器；演示题从隐藏真值读，自己的数据只排出补测建议")
    p.add_argument("--goal", choices=["verified", "error"], default="verified",
                   help="--sensor-budget：verified（默认）= 补了也判不了可信就先不花传感器；error = 尽量压低误差")
    p.add_argument("--windows", type=int, default=4, help="Burgers：滚动窗口段数（1 = 单窗口；默认 4）")
    p.add_argument("--model-error", type=float, default=0.0,
                   help="Burgers 演示题：告诉同化器的黏性相对真值的误差（如 0.3），模拟模型不准")
    p.set_defaults(func=cmd_assimilate)

    p = sub.add_parser("invert", help="从稀疏读数反演热扩散系数 α，给 95%% 区间，并判断能不能辨识")
    p.add_argument("problem", nargs="?", help="题目 JSON（coefficients.alpha 是猜测值，initial 是背景初值）")
    p.add_argument("--obs", help="传感器读数：CSV（表头 x,t,value[,sigma]）或 JSON")
    p.add_argument("--noise", type=float, help="读数的噪声标准差（文件里没有 sigma 列时用）")
    p.add_argument("--search", type=float, nargs=2, metavar=("LO", "HI"), help="α 的搜索范围（默认猜测值的 1/10 到 10 倍）")
    p.add_argument("--json", help="把结果写到这个 JSON 文件")
    p.add_argument("--demo", help="先在这个目录生成一组演示题（真 α = 0.05 隐藏），再反演")
    p.add_argument("--guess", type=float, default=0.1, help="演示题告诉反演的 α 猜测值（默认 0.1）")
    p.add_argument("--steady", action="store_true", help="演示题只在近稳态时段取读数（t ∈ (10, 12]），看 α 不可辨识的报告")
    p.add_argument("--t-final", type=float, help="演示题的终止时刻")
    p.add_argument("--read-from", type=float, help="演示题读数从这个时刻之后开始")
    p.add_argument("--layout", choices=["uniform", "random", "eccentric", "occluded"], default="uniform")
    p.add_argument("--sensors", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_invert)

    p = sub.add_parser("ask", help="用自然语言描述问题（需要大模型）")
    p.add_argument("text")
    p.add_argument("--tol", type=float, default=1e-3)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("study", help="从数据到结论：一段描述加一份传感器 CSV，直接得到带判定的报告（需要大模型）")
    p.add_argument("csv", help="传感器读数（第一行是表头；一行一个读数，或者一列一个传感器）")
    p.add_argument("description", help="用一两句话说明这是什么系统、多大、边界怎样、传感器误差多大")
    p.add_argument("--report", default="study-report", help="报告放在哪个文件夹（默认 study-report）")
    p.add_argument("--answer", action="append", metavar="问题=答案", help="回答上一次运行提出的问题，可以写多次")
    p.add_argument("--no-ask", action="store_true", help="不在终端里提问：有问题就列出来并退出（返回码 3）")
    p.add_argument("--plan-only", action="store_true", help="只看它把描述理解成什么题目，不计算")
    p.add_argument("--seconds", type=float, help="计算时间上限（秒）")
    p.set_defaults(func=cmd_study)

    p = sub.add_parser("learn", help="让大模型为某类问题写一个新方法")
    p.add_argument("problem")
    p.add_argument("--reason", default="")
    p.set_defaults(func=cmd_learn)

    p = sub.add_parser("bench", help="在有精确解的基准题上给各个方法和 agent 的选择打分")
    p.add_argument("--problem", action="append", help="只跑这道题（可重复）")
    p.add_argument("--method", action="append", help="只跑这个方法（可重复）")
    p.add_argument("--tol", type=float, help="统一的精度要求（默认每道题自己的，一般是 1e-3）")
    p.add_argument("--budget", type=float, default=20.0, help="每个方法在每道题上最多用多少秒（默认 20）")
    p.add_argument("--no-agent", action="store_true", help="只给方法打分，不跑 agent")
    p.add_argument("--ode", action="store_true", help="改用常微分方程第 0、1 阶段的基准题")
    p.add_argument("--json", help="把详细结果写到这个 JSON 文件")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("eval", help="评测：假成功率、三种经验模式（无经验/冻结/在线）、留出测试题、中文解析")
    p.add_argument("--only", action="append", choices=["pde", "ode"], help="只评测偏微分或常微分方程（可重复）")
    p.add_argument("--budget", type=float, default=60.0, help="每道题最多用多少秒（默认 60）")
    p.add_argument("--parse", action="store_true", help="同时用大模型跑中文自然语言解析评测（需要 API key）")
    p.add_argument("--parse-only", action="store_true", help="只跑中文自然语言解析评测")
    p.add_argument("--seed", type=int, help="按这个随机种子打乱测试题顺序（只影响“在线”组的结果）")
    p.add_argument("--gate", action="store_true", help="出现假成功时返回非零退出码（给 CI 用）")
    p.add_argument("--da", action="store_true", help="改跑稀疏数据同化评测：可信判定的假可信率、欠观测拒答、补测建议")
    p.add_argument("--study", action="store_true",
                   help="改跑“从数据到结论”的评测（v4.0.0）：20 段中文描述加 CSV，由大模型建模（需要 API key）")
    p.add_argument("--flow", action="store_true",
                   help="和 --study 一起：对流从一句话加 CSV 走到判定，和专用算法比（--data：The Well 目录，不给就用合成数据）")
    p.add_argument("--reference", action="store_true", help="和 --study 一起：用标准答案代替大模型，不需要 key")
    p.add_argument("--simulated", type=_positive_int, metavar="N",
                   help="和 --study 一起：再用按方程生成的读数走完全程，每道题 N 组")
    p.add_argument("--short", action="store_true", help="和 --study --flow 一起：只跑两道（CI 用）")
    p.add_argument("--reports", help="和 --study --flow 一起：每道题的网页报告写到这个目录")
    p.add_argument("--inversion", action="store_true", help="和 --da 一起：α 反演的 95%% 区间覆盖率、近稳态报告")
    p.add_argument("--equations", action="store_true",
                   help="和 --da 一起（v3.12.0）：未知系数的区间覆盖率、写错的方程能不能指出（--cases：每种方程抽多少题，默认 40）")
    p.add_argument("--plane", action="store_true",
                   help="和 --da 一起（v3.13.0）：任意二维方程的通用同化，误差、判定和写错的方程（--cases：每种方程抽多少题，默认 40）")
    p.add_argument("--burgers", action="store_true", help="和 --da 一起：Burgers 单窗口 vs 滚动窗口")
    p.add_argument("--agent", action="store_true", help="和 --da 一起：agent 自己调度（加密 LF 或请求补测）下的同化评测")
    p.add_argument("--kolmogorov", action="store_true",
                   help="和 --da 一起：2D Kolmogorov 流（Re 1000）：4D-Var vs LF / 插值 / Gappy POD，三态判定")
    p.add_argument("--convection", action="store_true",
                   help="和 --da 一起：Rayleigh–Bénard 对流（只测浮力反推速度），误差和拒答率随 Ra 的校准曲线")
    p.add_argument("--data", help="--convection：The Well rayleigh_benard 数据目录（不给就用合成文件）")
    p.add_argument("--trajectories", type=_positive_int, default=5, help="--convection --data：每个文件用几条轨迹（默认 5）")
    p.add_argument("--lf-n", type=_positive_int, help="--convection：低保真网格 n×(n/2+1)（默认 64；128 更准但慢约 5 倍）")
    p.add_argument("--closure", choices=("cap", "smagorinsky"),
                   help="--convection：Ra 超过网格上限时的低保真（默认 cap = 降 Ra；smagorinsky = 真实 Ra 加涡粘，v3.4.0）")
    p.add_argument("--ra", type=float, nargs="+", help="--convection 不给 --data 时：合成数据的 Ra（默认 1e6 1e7；1e8 要先算约 3 分钟）")
    p.add_argument("--sensing", action="store_true",
                   help="和 --da --convection 一起：对流补测闭环，不补测 / 随机 / 几何空洞 / 速度方差 / G(s) 五组对照（v3.5.0，约 20 分钟）")
    p.add_argument("--add", type=_positive_int, default=4, help="--sensing：每种策略补几个传感器（默认 4）")
    p.add_argument("--scales", action="store_true",
                   help="和 --da --convection 一起（v3.9.0）：高 Ra 消融（Ra × 传感器 × LF 网格 × 闭合）和分尺度判定"
                        "（大尺度环流、Nu、动能）的校准，约 1.5 小时")
    p.add_argument("--schedule", dest="budget_eval", action="store_true",
                   help="和 --da 一起（v3.8.0）：计算 + 传感器预算调度评测（一维：三种策略对照；加 --convection：加密 vs 补测各买到多少）")
    p.add_argument("--sensor-budget", type=int, help="--schedule：每题最多补几个传感器（默认 3）")
    p.add_argument("--calibration", action="store_true",
                   help="和 --da 一起：可信判定校准（随机抽的校准集：假可信率和上界、可信召回率、误差估计覆盖率、风险–覆盖曲线）")
    p.add_argument("--family", nargs="+", choices=["heat", "kolmogorov", "convection", "generic"],
                   help="--calibration：只跑这几类（默认 heat、kolmogorov、convection；heat 约 1 分钟，kolmogorov、convection "
                        "各十几分钟；generic = 六种 1D 方程的通用判定，4 核约 15 分钟）")
    p.add_argument("--cases", type=_positive_int, help="--calibration：每类抽多少题（默认 heat 400，kolmogorov 24，convection 32，generic 每种方程 40）")
    p.add_argument("--reps", type=_positive_int, default=100, help="--inversion 每个真值重复多少次噪声（默认 100）")
    p.add_argument("--json", help="把详细结果写到这个 JSON 文件")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("explore", help="自我探索：自己找更难的题来练，并把解法记进方法笔记")
    p.add_argument("--steps", type=int, default=5, help="这次做几道题（默认 5）")
    p.add_argument("--learn", "--claude", action="store_true", help="允许大模型为没有方法的新方程写方法，并出新题")
    p.add_argument("--propose", type=int, help="其中几道由大模型出新题（默认：加了 --learn 时 1 道）")
    p.add_argument("--only", action="append", help="只探索这个方向（可重复），比如 heat-stiff")
    p.add_argument("--time", type=float, help="最多用多少秒，到时不再开始新的一题")
    p.add_argument("--show", action="store_true", help="只看方法笔记，不做题")
    p.set_defaults(func=cmd_explore)

    sub.add_parser("stats", help="查看经验记忆").set_defaults(func=cmd_stats)
    sub.add_parser("skills", help="查看已知方程和方法").set_defaults(func=cmd_skills)

    p = sub.add_parser("sync", help="和经验中心同步：上传自己的经验，下载别人的")
    p.add_argument("--url", help="经验中心地址（第一次用时填，之后记住）")
    p.add_argument("--token", help="经验中心发给你的访问令牌")
    p.set_defaults(func=cmd_sync)

    p = sub.add_parser("hub", help="运行经验中心（给多人共享经验用）")
    p.add_argument("--data", help="经验中心的数据目录（默认 ~/.pde_agent_hub 或 $PDE_AGENT_HUB）")
    hub_sub = p.add_subparsers(dest="hub_command", required=True)
    q = hub_sub.add_parser("serve", help="启动经验中心")
    q.add_argument("--host", default="127.0.0.1", help="监听地址（对外开放用 0.0.0.0）")
    q.add_argument("--port", type=int, default=8800)
    q = hub_sub.add_parser("add-member", help="添加成员，生成他的访问令牌")
    q.add_argument("name")
    q = hub_sub.add_parser("remove-member", help="移除成员，令牌立即失效")
    q.add_argument("name")
    hub_sub.add_parser("members", help="查看成员和各自上传的经验数")
    p.set_defaults(func=cmd_hub)

    p = sub.add_parser("app", help="打开网页版（只在本机可访问）")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    p.add_argument("--timeout", type=float, default=600.0, help="一次求解最多多少秒，超时停止（默认 600）")
    p.set_defaults(func=cmd_app)

    args = parser.parse_args(argv)
    saved = Settings(Path(args.home) if args.home else default_home())  # choices saved on the web page
    args.llm = args.llm or saved.provider or default_provider()
    args.model = args.model or saved.model(args.llm)
    try:
        return args.func(args)
    except ModuleNotFoundError as exc:
        if exc.name == "anthropic":
            print('需要先安装 Claude SDK：pip install -e ".[llm]"', file=sys.stderr)
        elif exc.name == "openai":
            print('需要先安装 DeepSeek 用的 OpenAI SDK：pip install -e ".[deepseek]"', file=sys.stderr)
        else:
            raise
    except LLMError as exc:
        name, _ = PROVIDERS[args.llm]
        print(f"调用 {name} 失败：{exc}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
