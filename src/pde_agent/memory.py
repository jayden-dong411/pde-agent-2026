"""Experience memory: what happened every time the agent solved something.

Each solve ("episode") is appended to a JSON-lines file. From these records
the agent learns, per problem class (``kind/dim/boundary``):

* which methods succeed and how much work they need, to rank methods, and
* how fine a grid reached a given tolerance, to start near the right size
  instead of climbing up from a coarse grid every time.

Each episode also records the problem's feature tags (``stiff``, ``rough``,
``long``; see ``features.py``). Once the class has episodes with the same
tags, only those count, so a stiff problem does not inherit what worked on
gentle ones.

Each tried method also records the work its cost model predicted. The
measured work over the predicted work, averaged over the nearest past
problems in feature space (``calibration``), corrects the cost model where
it is off: two implicit methods the model rates alike can differ by a
factor of four in practice, and the history shows which.

Episodes shared by other people through an experience hub (see ``hub.py``)
are kept in a second file and count the same as local ones.

A store can refuse new episodes (``update=False``): then it is read-only, in
memory as well as on disk. The evaluation uses this for its "no experience"
and "frozen training experience" groups, and ``snapshot`` to copy a store.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .solvers.base import SolverSpec


@dataclass
class MethodStats:
    method: str
    tries: float = 0  # weighted: another person's episode counts SHARED_WEIGHT of one of ours
    successes: float = 0
    work: list[float] = field(default_factory=list)  # work spent in successful episodes
    grids: list[tuple[float, int, str]] = field(default_factory=list)  # (tol, n, error kind) on success
    local_grids: list[tuple[float, int, str]] = field(default_factory=list)  # the same, from this computer only

    @property
    def failures(self) -> int:
        return self.tries - self.successes

    @property
    def success_rate(self) -> float:
        """Posterior mean with a uniform prior, so one lucky run is not 100%."""
        return (self.successes + 1) / (self.tries + 2)

    @property
    def mean_work(self) -> float:
        return sum(self.work) / len(self.work) if self.work else math.inf


_ID = re.compile(r"[0-9a-f]{32}")
_SIGNATURE = re.compile(r"[a-z][a-z0-9_]{0,40}/[0-3]d/[a-z][a-z0-9_]{0,20}")
_NAME = re.compile(r"[A-Za-z0-9_.\-]{1,80}")
_OUTCOMES = {"success", "unstable", "error", "stagnated", "max_n", "budget", "skipped", "crosscheck", "oscillation",
             "contract", "candidate"}
_TAG = re.compile(r"[a-z]{1,20}")
_MEMBER = re.compile(r"[^\s/\\]{1,40}")
SHARED_WEIGHT = 0.5  # other people's episodes inform the choice, ours decide it
MAX_PER_MEMBER = 20  # per problem class, only a member's latest episodes count: nobody can outvote the rest
MAX_TRIALS = 50
RELIABLE = 0.5  # success rate (posterior mean) below which a method counts as unreliable
EXPLORE_RATIO = 8.0  # an untried method is explored first only if predicted to cost at most this many times the cheapest
MAX_PROBLEM_CHARS = 4000
# calibration: the nearest CALIB_K past problems within CALIB_RADIUS (in log feature units) count, each
# weighted 1 / (1 + distance / 2); CALIB_PRIOR is the weight of "the cost model is right" (ratio 1).
# A method's error in the model is much the same across a class (BDF's step control costs about twice
# the model's figure on every stiff linear problem), so even a problem 100x stiffer says something.
CALIB_K = 5
CALIB_RADIUS = 6.0
CALIB_PRIOR = 0.3
CALIB_OTHER_CLASS = 2.0  # extra distance of a problem from another class of the same kind and dimension
# raised when a cost model changes so much that measured / predicted ratios of older runs mean something else.
# 2 (v3.10.0): long advection counts the phase error; before, its work was predicted up to ~100x too low
COST_MODEL = 2
_LOG_FEATURES = ("stiffness", "travel", "scale", "rate")


@dataclass
class Calibration:
    method: str
    ratio: float  # measured work / predicted work on similar problems, shrunk toward 1
    neighbours: int  # how many similar problems it comes from
    distance: float  # of the nearest one (0: the same problem)


def feature_distance(a: dict, b: dict, tol_a: float, tol_b: float) -> float:
    """How far apart two problems of one class are: log differences of their features."""
    # the largest log difference, not their sum: stiffness and rate move together for an ODE
    d = max(abs(math.log1p(abs(float(a.get(key) or 0.0))) - math.log1p(abs(float(b.get(key) or 0.0))))
            for key in _LOG_FEATURES)
    fa, fb = a.get("floor"), b.get("floor")
    if fa and fb:
        d += abs(math.log2(fa / fb))
    if bool(a.get("smooth", True)) != bool(b.get("smooth", True)):
        d += 1.0
    if sorted(a.get("tags") or []) != sorted(b.get("tags") or []):
        d += 1.0
    if tol_a > 0 and tol_b > 0:
        d += 0.5 * abs(math.log10(tol_a / tol_b))
    return d


def _clean_features(value) -> dict | None:
    if not isinstance(value, dict):
        return None
    out = {}
    for key in _LOG_FEATURES:
        if key in value:
            out[key] = _number(value[key], 0.0, 1e300)
    if "floor" in value:
        out["floor"] = _count(value["floor"], 10**7)
    out["smooth"] = bool(value.get("smooth", True))
    tags = value.get("tags", [])
    out["tags"] = sorted({t for t in tags if isinstance(t, str) and _TAG.fullmatch(t)})[:8] if isinstance(tags, list) else []
    return out


def episode_id(episode: dict) -> str:
    """The episode's id; older records without one get a stable id from their content."""
    value = episode.get("id")
    if isinstance(value, str) and _ID.fullmatch(value):
        return value
    blob = json.dumps(episode, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]


def _number(value, low=-math.inf, high=math.inf, allow_none=True):
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("not a number")
    value = float(value)
    if math.isnan(value) or not low <= value <= high:
        raise ValueError("number out of range")
    return value if math.isfinite(value) else None


def _count(value, high=10**9, allow_none=True):
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= high:
        raise ValueError("not a count")
    return value


def clean_episode(episode) -> dict:
    """The fields of an episode that may be shared, checked; raises ValueError.

    Shared episodes come from other people, so only plain data with known
    shapes is kept (no code, no free text beyond the problem's expressions).
    """
    if not isinstance(episode, dict):
        raise ValueError("episode must be an object")
    signature = episode.get("signature")
    if not isinstance(signature, str) or not _SIGNATURE.fullmatch(signature):
        raise ValueError("bad signature")
    method = episode.get("method")
    if method is not None and not (isinstance(method, str) and _NAME.fullmatch(method)):
        raise ValueError("bad method name")
    error_kind = episode.get("error_kind", "exact")
    if error_kind not in ("exact", "estimated"):
        raise ValueError("bad error kind")
    trials = episode.get("methods", [])
    if not isinstance(trials, list) or len(trials) > MAX_TRIALS:
        raise ValueError("bad method list")
    clean_trials = []
    for trial in trials:
        if not isinstance(trial, dict) or not (isinstance(trial.get("method"), str) and _NAME.fullmatch(trial["method"])):
            raise ValueError("bad trial")
        if trial.get("outcome") not in _OUTCOMES:
            raise ValueError("bad trial outcome")
        clean_trials.append({
            "method": trial["method"], "outcome": trial["outcome"], "n": _count(trial.get("n"), 10**7),
            "error": _number(trial.get("error"), 0.0), "error_kind": trial.get("error_kind", error_kind)
            if trial.get("error_kind", error_kind) in ("exact", "estimated") else error_kind,
            "work": _number(trial.get("work"), 0.0),
            "predicted": _number(trial.get("predicted"), 0.0),
        })
        if trial.get("cost_model") is not None:
            clean_trials[-1]["cost_model"] = _count(trial["cost_model"], 1000)
        if trial["outcome"] == "success" and clean_trials[-1]["n"] is None:
            raise ValueError("a success needs its grid size")
    problem = episode.get("problem")
    if problem is not None:
        if not isinstance(problem, dict) or len(json.dumps(problem, ensure_ascii=False)) > MAX_PROBLEM_CHARS:
            raise ValueError("bad problem")
    tags = episode.get("tags", [])
    if not isinstance(tags, list) or len(tags) > 8 or not all(isinstance(t, str) and _TAG.fullmatch(t) for t in tags):
        raise ValueError("bad tags")
    time = episode.get("time")
    if time is not None and not (isinstance(time, str) and len(time) <= 40):
        raise ValueError("bad time")
    member = episode.get("member")
    if member is not None and not (isinstance(member, str) and _MEMBER.fullmatch(member)):
        member = None
    return {
        "member": member,
        "id": episode_id(episode),
        "time": time,
        "signature": signature,
        "problem": problem,
        "tol": _number(episode.get("tol"), 0.0, 1.0, allow_none=False),
        "success": bool(episode.get("success")),
        "method": method,
        "n": _count(episode.get("n"), 10**7),
        "error": _number(episode.get("error"), 0.0),
        "error_kind": error_kind,
        "solver_runs": _count(episode.get("solver_runs"), 10**6),
        "work": _number(episode.get("work"), 0.0),
        "runtime": _number(episode.get("runtime"), 0.0),
        "methods": clean_trials,
        "tags": sorted(set(tags)),
        "features": _clean_features(episode.get("features")),
    }


def _read_jsonl(path: Path | None) -> list[dict]:
    episodes = []
    if path and path.exists():
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        episodes.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue  # a torn final line from an interrupted write
    return episodes


class ExperienceStore:
    def __init__(self, path: Path | str | None = None, shared_path: Path | str | None = None,
                 update: bool = True):
        self.path = Path(path) if path else None
        self.update = update  # False: add() keeps nothing, so what is read never changes
        self.shared_path = Path(shared_path) if shared_path else None
        self.episodes: list[dict] = _read_jsonl(self.path)  # this computer's own solves
        self.shared: list[dict] = []  # other people's, from the experience hub
        for ep in _read_jsonl(self.shared_path):
            try:
                self.shared.append(clean_episode(ep))
            except ValueError:
                continue
        self._ids = {episode_id(ep) for ep in self.episodes} | {ep["id"] for ep in self.shared}

    def add(self, episode: dict) -> None:
        if not self.update:
            return
        episode = {"id": uuid.uuid4().hex, "time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **episode}
        self.episodes.append(episode)
        self._ids.add(episode["id"])
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(episode, ensure_ascii=False) + "\n")

    def snapshot(self, update: bool = False) -> ExperienceStore:
        """A copy of what this store holds, in memory only (no files); read-only unless ``update``."""
        copy = ExperienceStore(update=update)
        copy.episodes = [dict(ep) for ep in self.episodes]
        copy.shared = [dict(ep) for ep in self.shared]
        copy._ids = set(self._ids)
        return copy

    def fingerprint(self) -> str:
        """A hash of every episode held: equal fingerprints, equal experience."""
        text = json.dumps([self.episodes, self.shared], sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def add_shared(self, episodes: Iterable[dict]) -> int:
        """Keep other people's episodes (already checked); returns how many were new."""
        new = [ep for ep in episodes if ep["id"] not in self._ids]
        for ep in new:
            self._ids.add(ep["id"])
        self.shared.extend(new)
        if new and self.shared_path:
            self.shared_path.parent.mkdir(parents=True, exist_ok=True)
            with self.shared_path.open("a", encoding="utf-8") as fh:
                for ep in new:
                    fh.write(json.dumps(ep, ensure_ascii=False) + "\n")
        return len(new)

    def stats(self, signature: str, tags: Iterable[str] | None = None) -> dict[str, MethodStats]:
        """Per-method record for a problem class; with ``tags``, only episodes with
        the same feature tags, when there are any (otherwise the whole class)."""
        episodes = self._class_episodes(signature)
        if tags is not None:
            wanted = sorted(set(tags))
            same = [item for item in episodes if sorted(set(item[0].get("tags") or [])) == wanted]
            episodes = same or episodes
        table: dict[str, MethodStats] = {}
        for ep, weight in episodes:
            for trial in ep.get("methods", []):
                if trial.get("outcome") == "skipped":  # never run: says nothing about the method
                    continue
                st = table.setdefault(trial["method"], MethodStats(trial["method"]))
                st.tries += weight
                if trial.get("outcome") == "success":
                    st.successes += weight
                    st.work.append(float(trial.get("work") or 0.0))
                    grid = (float(ep.get("tol", 0.0)), int(trial["n"]), trial.get("error_kind", "exact"))
                    st.grids.append(grid)
                    if weight == 1.0:
                        st.local_grids.append(grid)
        return table

    def _class_episodes(self, signature: str) -> list[tuple[dict, float]]:
        local = [(ep, 1.0) for ep in self.episodes if ep.get("signature") == signature]
        per_member: dict[str, list[dict]] = {}
        for ep in self.shared:
            if ep.get("signature") == signature:
                per_member.setdefault(ep.get("member") or "", []).append(ep)
        return local + [(ep, SHARED_WEIGHT) for eps in per_member.values() for ep in eps[-MAX_PER_MEMBER:]]

    def calibration(self, signature: str, features: dict, tol: float) -> dict[str, Calibration]:
        """Per method, measured work / cost-model work on the nearest past problems of the class.

        Problems of another class of the same kind and dimension (another
        boundary, another system size) count too, CALIB_OTHER_CLASS further
        away. Only successful trials that recorded their prediction count. Each
        method uses its own CALIB_K nearest problems within CALIB_RADIUS;
        the log ratios are averaged with weights ``share / (1 + distance / 2)``
        and a prior of weight CALIB_PRIOR at ratio 1, so one run moves the
        model only part of the way.
        """
        found: dict[str, list[tuple[float, float, float]]] = {}
        family = signature.rsplit("/", 1)[0] + "/"  # kind/dim: the same methods, another boundary or system size
        others = sorted({ep.get("signature") for ep in self.episodes + self.shared
                         if isinstance(ep.get("signature"), str) and ep["signature"].startswith(family)} - {signature})
        pool = [(ep, w, 0.0) for ep, w in self._class_episodes(signature)]
        for other in others:
            pool += [(ep, w, CALIB_OTHER_CLASS) for ep, w in self._class_episodes(other)]
        for ep, weight, extra in pool:
            past = ep.get("features")
            if not isinstance(past, dict):
                continue
            try:
                d = extra + feature_distance(features, past, tol, float(ep.get("tol") or tol))
            except (TypeError, ValueError, ZeroDivisionError):
                continue
            if d > CALIB_RADIUS:
                continue
            remodelled = str(ep.get("signature", "")).startswith("advection/") and "long" in (ep.get("tags") or [])
            for trial in ep.get("methods", []):
                if remodelled and (trial.get("cost_model") or 1) < COST_MODEL:
                    continue  # its ratio corrects the old model's error, which the new one no longer makes
                predicted, work = trial.get("predicted"), trial.get("work")
                if trial.get("outcome") != "success" or not predicted or not work:
                    continue
                if not (math.isfinite(predicted) and math.isfinite(work) and predicted > 0 and work > 0):
                    continue
                found.setdefault(trial["method"], []).append((d, weight, math.log(work / predicted)))
        table = {}
        for method, rows in found.items():
            rows = sorted(rows, key=lambda r: r[0])[:CALIB_K]
            weights = [w / (1.0 + d / 2) for d, w, _ in rows]
            log_ratio = sum(w * lr for w, (_, _, lr) in zip(weights, rows)) / (sum(weights) + CALIB_PRIOR)
            table[method] = Calibration(method, math.exp(log_ratio), len(rows), rows[0][0])
        return table

    def rank(self, signature: str, candidates: Iterable[SolverSpec], explore: bool = True,
             predicted: dict[str, float] | None = None, tags: Iterable[str] | None = None) -> list[SolverSpec]:
        """Order methods: reliable ones first, then by expected work to succeed.

        ``predicted`` is the work each method is expected to need on this very
        problem (from its features); it breaks ties instead of the class-wide
        average, and orders untried methods. With ``explore`` an untried
        method goes first (optimism in the face of uncertainty) unless its
        predicted work is more than EXPLORE_RATIO times the cheapest prediction.
        """
        stats = self.stats(signature, tags)
        candidates = list(candidates)
        predicted = {k: v for k, v in (predicted or {}).items() if v is not None}
        cheapest = min((predicted.get(s.name, math.inf) for s in candidates), default=math.inf)

        def plausible(spec):
            work = predicted.get(spec.name)
            return work is None or not math.isfinite(cheapest) or work <= EXPLORE_RATIO * cheapest

        def expected_work(spec, st):
            return (predicted.get(spec.name, math.inf) if spec.name in predicted else st.mean_work) \
                / max(st.success_rate, 1e-9)

        # v3.4.1: the cheapest expected work among methods that already succeeded here. An untried method is
        # explored first only when it is predicted to beat that: with the "long" tag filter, Lax-Wendroff
        # looked untried on exam-advection-long, went before RK4-Central4 (known good and predicted 4x cheaper)
        # and cost 43x the work (the bulk of frozen memory's 1.57x)
        known = [expected_work(s, stats[s.name]) for s in candidates
                 if s.name in stats and stats[s.name].success_rate >= RELIABLE]
        best_known = min(known, default=math.inf)

        def key(item):
            index, spec = item
            st = stats.get(spec.name)
            work = predicted.get(spec.name, math.inf)
            if st is None:
                # untried: optimistic when exploring, plausible and predicted cheaper than every known-good
                # method; otherwise ranked by its prediction among the reliable known methods
                if explore and plausible(spec) and (spec.name not in predicted or work < best_known):
                    return (0, 0.0, work, -spec.order, index)
                if explore:
                    return (1, 0, work, -spec.order, index)
                return (1, 0.0, work, -spec.order, index)
            # a method that fails more often than not goes after the reliable ones; among reliable ones the
            # expected work to succeed decides (a failure costs a retry with the next method)
            unreliable = 1 if st.success_rate < RELIABLE else 0
            expected = expected_work(spec, st)
            if not explore:
                # known-good methods, then untried ones, then those that failed more often than not (v3.1.1:
                # an unreliable method used to go before every untried one)
                return (2 * unreliable, 0, expected, 0.0, index)
            return (1, unreliable, expected, 0.0, index)

        return [spec for _, spec in sorted(enumerate(candidates), key=key)]

    def suggest_n(self, signature: str, spec: SolverSpec, tol: float, error_kind: str,
                  tags: Iterable[str] | None = None) -> int | None:
        """Grid size predicted to reach ``tol`` from past successes, if any.

        Each success at (tol_i, n_i) predicts n_i * (tol_i / tol)^(1/order);
        the largest prediction among recent successes is used, rounded up to
        a power of two so grids stay nested for error estimation.
        """
        st = self.stats(signature, tags).get(spec.name)
        if not st or not st.grids:
            return None
        order = max(spec.order, 0.5)
        grids = st.local_grids or st.grids  # our own grids when there are any: another computer may run other code
        recent = [(t, n) for t, n, kind in grids[-5:] if kind == error_kind and t > 0] or [
            (t, n) for t, n, _ in grids[-5:] if t > 0
        ]
        if not recent:
            return None
        predicted = max(n * (t / tol) ** (1.0 / order) for t, n in recent)
        return max(4, 2 ** math.ceil(math.log2(max(predicted, 1.0)) - 1e-9))

    def summary(self) -> list[dict]:
        rows = []
        for signature in sorted({ep.get("signature", "") for ep in self.episodes + self.shared}):
            for name, st in sorted(self.stats(signature).items()):
                rows.append({
                    "signature": signature,
                    "method": name,
                    "tries": st.tries,
                    "successes": st.successes,
                    "mean_work": st.mean_work,
                })
        return rows
