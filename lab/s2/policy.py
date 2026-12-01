"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on the work that is waiting, not on CPU.

    1. Arrival rate estimate: what was served plus how fast the queue grew since the last
       decision (CPU only sees the served part, so it misses a growing queue).
    2. Steady-state workers for that rate at a target utilisation, plus extra workers to
       drain the backlog within a horizon. Workers still starting are already counted in
       the total we return, so they are neither forgotten nor added twice.
    3. Scale down only after the lower recommendation has held for a window tied to the
       cold start: dropping a worker we need again soon costs a full cold start.
    """
    rho = 0.85                                   # how hot we run ready workers
    per_decision = obs.capacity * DECIDE_EVERY   # tasks one worker clears per interval

    prev_wait = mem.get("prev_waiting", obs.waiting)
    growth = max(0.0, (obs.waiting - prev_wait) / DECIDE_EVERY)
    rate = obs.running + growth
    # smooth to ignore one noisy second, but follow increases immediately
    rate_s = max(rate, 0.5 * rate + 0.5 * mem.get("rate_s", rate))
    mem["rate_s"] = rate_s
    mem["prev_waiting"] = obs.waiting

    steady = rate_s / (obs.capacity * rho)
    # backlog: clear it within roughly one cold start (new workers are not useful sooner)
    horizon = max(DECIDE_EVERY, obs.cold_s)
    drain = obs.waiting / (obs.capacity * horizon)
    desired = math.ceil(steady + drain) if (steady + drain) > 0 else MIN_WORKERS

    current = obs.ready + obs.starting
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    window = max(2 * DECIDE_EVERY, obs.cold_s)
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        if obs.waiting > per_decision:           # still behind: never shrink
            desired = current
        else:
            desired = max(d for _, d in hist)
    return max(MIN_WORKERS, min(MAX_WORKERS, desired))


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
