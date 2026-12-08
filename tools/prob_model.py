#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""人物行为概率模型：贝叶斯后验 + 马尔可夫 + Wilson + Brier + 蒙特卡洛。
零第三方依赖，Python 3.8+。仅用于本地分析，不上传任何数据。
"""

import argparse
import json
import math
import random
import sys


def normalize(dist):
    total = sum(float(v) for v in dist.values())
    if total <= 0:
        raise ValueError("分布之和必须大于 0")
    return {k: float(v) / total for k, v in dist.items()}


def laplace(counter, alpha=1.0):
    total = sum(float(v) for v in counter.values())
    k = len(counter)
    if k == 0:
        return {}
    return {x: (float(n) + alpha) / (total + alpha * k) for x, n in counter.items()}


def shrink_factor(value, n=None):
    """LR 向 1 收缩，并截断到 [0.2, 5.0]。"""
    value = float(value)
    if n is not None and n >= 0:
        lam = n / (n + 10.0)
        value = 1.0 + lam * (value - 1.0)
    return max(0.2, min(5.0, value))


def parse_factor(item, reaction):
    """支持 1.4 或 {"value":1.4,"n":8} 两种写法。"""
    if isinstance(item, dict):
        if "value" in item or "lr" in item:
            raw = item.get("value", item.get("lr", 1.0))
            return shrink_factor(raw, item.get("n"))
        if reaction in item:
            raw = item[reaction]
            if isinstance(raw, dict):
                return shrink_factor(raw.get("value", 1.0), raw.get("n"))
            return shrink_factor(raw)
        return 1.0
    return shrink_factor(item)


def posterior(prior, likelihood_ratios):
    post = {}
    for reaction, p in prior.items():
        value = float(p)
        for item in likelihood_ratios:
            value *= parse_factor(item, reaction)
        post[reaction] = value
    return normalize(post)


def markov(state, transition, steps=1):
    states = list(state.keys())
    rows = []
    for row in transition:
        if isinstance(row, dict):
            row = [row.get(s, 0.0) for s in states]
        total = sum(float(x) for x in row)
        if total <= 0:
            raise ValueError("转移矩阵每行之和必须大于 0")
        rows.append([float(x) / total for x in row])
    pi = normalize(state)
    vec = [pi[s] for s in states]
    for _ in range(max(0, int(steps))):
        vec = [
            sum(vec[i] * rows[i][j] for i in range(len(states)))
            for j in range(len(states))
        ]
    return dict(zip(states, vec))


def stationary(state, transition, iters=2000, tol=1e-12):
    current = normalize(state)
    for _ in range(iters):
        nxt = markov(current, transition, 1)
        if max(abs(nxt[k] - current[k]) for k in current) < tol:
            return nxt
        current = nxt
    return current


def wilson(k, n, z=1.96):
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, center - half), min(1.0, center + half))


def brier(pairs):
    if not pairs:
        raise ValueError("Brier 需要至少一组 (预测概率, 实际结果)")
    return sum((float(p) - float(o)) ** 2 for p, o in pairs) / len(pairs)


def reliability(pairs, bins=5):
    buckets = [[] for _ in range(bins)]
    for p, o in pairs:
        p = float(p)
        idx = min(bins - 1, max(0, int(p * bins)))
        buckets[idx].append((p, float(o)))
    out = []
    for i, bucket in enumerate(buckets):
        label = "{:.0%}-{:.0%}".format(i / bins, (i + 1) / bins)
        if not bucket:
            out.append({"bin": label, "n": 0, "pred": None, "obs": None})
        else:
            out.append({
                "bin": label,
                "n": len(bucket),
                "pred": sum(x[0] for x in bucket) / len(bucket),
                "obs": sum(x[1] for x in bucket) / len(bucket),
            })
    return out


def brier_report(pairs, base=None):
    bs = brier(pairs)
    if base is None:
        base = sum(float(o) for _, o in pairs) / len(pairs)
    bs_ref = sum((float(base) - float(o)) ** 2 for _, o in pairs) / len(pairs)
    skill = 1 - bs / bs_ref if bs_ref > 0 else 0.0
    return {
        "brier": bs,
        "baseline": base,
        "brier_ref": bs_ref,
        "skill": skill,
        "reliability": reliability(pairs),
    }


def draw(dist, rnd):
    x = rnd.random()
    acc = 0.0
    for key, value in dist.items():
        acc += value
        if x <= acc:
            return key
    return list(dist)[-1]


def monte_carlo(spec, n=10000, seed=42):
    rnd = random.Random(seed)
    emo = normalize(spec["emotion"])
    act = normalize(spec["action"])
    length = normalize(spec["length"])
    effect = normalize(spec["effect"])
    risks = []
    for _ in range(int(n)):
        e = draw(emo, rnd)
        a = draw(act, rnd)
        l = draw(length, rnd)
        f = draw(effect, rnd)
        risk = (
            0.40 * (f == "cool")
            + 0.30 * (e in ("irritate", "sad"))
            + 0.20 * (a == "avoid")
            + 0.10 * (l == "short")
        )
        risks.append(risk)
    risks.sort()

    def quantile(p):
        return risks[min(len(risks) - 1, int(p * len(risks)))]

    return {
        "n": int(n),
        "mean": sum(risks) / len(risks),
        "p10": quantile(0.10),
        "p50": quantile(0.50),
        "p90": quantile(0.90),
    }


def run_all(data):
    out = {}
    if "prior" in data:
        out["posterior"] = posterior(data["prior"], data.get("likelihood_ratios", []))
    if "state" in data and "transition" in data:
        out["markov_1"] = markov(data["state"], data["transition"], 1)
        out["markov_3"] = markov(data["state"], data["transition"], 3)
        out["stationary"] = stationary(data["state"], data["transition"])
    if "mc" in data:
        out["monte_carlo"] = monte_carlo(
            data["mc"], data.get("mc_n", 10000), data.get("seed", 42)
        )
    if "brier" in data:
        out["calibration"] = brier_report(data["brier"])
    return out


def selftest():
    prior = {"suppress": 0.4, "irritate": 0.2, "sad": 0.2, "express": 0.2}
    post = posterior(prior, [
        {"suppress": {"value": 1.2, "n": 30}, "express": {"value": 0.7, "n": 30}},
        {"sad": 1.1},
    ])
    assert abs(sum(post.values()) - 1.0) < 1e-9
    assert all(0.0 <= v <= 1.0 for v in post.values())

    lo, hi = wilson(24, 61)
    assert lo <= 24 / 61 <= hi
    lo2, hi2 = wilson(0, 10)
    assert 0.0 <= lo2 <= hi2 <= 1.0

    assert brier([(1.0, 1.0), (0.0, 0.0)]) == 0.0

    trans = [[0.8, 0.15, 0.04, 0.01], [0.2, 0.55, 0.2, 0.05],
             [0.05, 0.13, 0.62, 0.2], [0.03, 0.05, 0.2, 0.72]]
    state = {"H": 0.05, "M": 0.15, "L": 0.55, "Z": 0.25}
    m1 = markov(state, trans, 1)
    assert abs(sum(m1.values()) - 1.0) < 1e-9
    m3 = markov(state, trans, 3)
    assert abs(sum(m3.values()) - 1.0) < 1e-9
    st = stationary(state, trans)
    assert abs(sum(st.values()) - 1.0) < 1e-9

    mc = monte_carlo({
        "emotion": {"suppress": 0.45, "irritate": 0.2, "sad": 0.25, "express": 0.1},
        "action": {"self": 0.55, "friend": 0.15, "you": 0.1, "confront": 0.1, "avoid": 0.1},
        "length": {"short": 0.6, "mid": 0.3, "long": 0.1},
        "effect": {"cool": 0.55, "none": 0.35, "warm": 0.1},
    }, n=2000, seed=7)
    assert mc["p10"] <= mc["p50"] <= mc["p90"]

    print("SELFTEST PASS：后验/马尔可夫/Wilson/Brier/蒙特卡洛 全部通过")


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def emit(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description="人物行为概率模型（零依赖）")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest", help="运行内置自检")

    for name, help_text in [
        ("posterior", "计算贝叶斯后验"),
        ("markov", "计算关系状态转移"),
        ("brier", "计算 Brier 校准"),
        ("mc", "蒙特卡洛组合风险"),
        ("all", "一次跑完 posterior/markov/mc/brier"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("-i", "--input", required=True, help="输入 JSON 路径")
        if name == "markov":
            p.add_argument("--steps", type=int, default=1)
        if name == "mc":
            p.add_argument("--count", type=int, default=None)
            p.add_argument("--seed", type=int, default=None)

    p = sub.add_parser("wilson", help="计算 Wilson 95% 区间")
    p.add_argument("--k", type=int, required=True, help="成功次数")
    p.add_argument("--n", type=int, required=True, help="总次数")

    args = parser.parse_args(argv)

    if args.cmd == "selftest":
        selftest()
        return 0

    if args.cmd == "wilson":
        lo, hi = wilson(args.k, args.n)
        emit({"k": args.k, "n": args.n, "p": args.k / args.n if args.n else None,
              "wilson_95": [lo, hi], "width": hi - lo})
        return 0

    data = load(args.input)

    if args.cmd == "posterior":
        emit(posterior(data["prior"], data.get("likelihood_ratios", [])))
    elif args.cmd == "markov":
        emit(markov(data["state"], data["transition"], args.steps))
    elif args.cmd == "brier":
        emit(brier_report(data["brier"], data.get("base_rate")))
    elif args.cmd == "mc":
        emit(monte_carlo(
            data["mc"],
            args.count if args.count is not None else data.get("mc_n", 10000),
            args.seed if args.seed is not None else data.get("seed", 42),
        ))
    elif args.cmd == "all":
        emit(run_all(data))
    return 0


if __name__ == "__main__":
    sys.exit(main())
