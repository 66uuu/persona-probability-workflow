#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""数字人三维建模与概率预测 v1.0（零第三方依赖，Python 3.8+）

输入 unified-chat-v1（见 tools/import_chat.py），输出：
  - digital_twin.json   数字人模型（人格/认知/行为 + 规则 + 预测）
  - 数字人三维模型_<对象>.md
  - 数字人三维坐标_<对象>.svg

三维坐标不是照片级 3D 头像，而是可计算的行为语义空间：
  P 人格轴（亲和/稳定）  C 认知轴（开放/反思）  B 行为轴（外显/主动）
再加时间轴 T 形成轨迹。所有推断标 A/B/C，不把启发式当临床结论。

用法：
  python digital_twin.py build -i .\\_unified\\chat_unified.jsonl --target 晨晨 --minor
  python digital_twin.py selftest

边界：只做行为概率，不做临床诊断，不给当事人贴犯罪标签；未成年人默认拦截亲密/性相关预测。
"""

import argparse
import json
import math
import os
import re
import statistics
import sys
from datetime import datetime, timedelta, timezone

try:
    import persona_engine
except Exception:  # pragma: no cover
    persona_engine = None

CST = timezone(timedelta(hours=8))
SCHEMA = "digital-twin-v1"
SKILL_VERSION = "v2.3"

POS_WORDS = ["谢谢", "喜欢", "想你", "开心", "厉害", "加油", "陪你", "在呢", "抱抱", "好耶",
             "爱你", "辛苦", "可爱", "好看", "棒", "哈哈", "嘿嘿", "晚安", "早安", "么么"]
NEG_WORDS = ["烦", "滚", "不理", "讨厌", "失望", "生气", "冷战", "没空", "忙", "算了",
             "难过", "难受", "哭", "累", "崩溃", "恶心", "无语", "随便", "不用了", "别烦"]
HEDGE_WORDS = ["可能", "也许", "大概", "应该", "好像", "感觉", "有点", "稍微", "或许", "不确定"]
LAUGH_WORDS = ["哈哈", "嘿嘿", "嘻嘻", "233", "笑死", "绷不住", "草"]
PLAN_WORDS = ["计划", "安排", "明天", "后天", "周末", "下周", "到时候", "先", "然后", "因为", "所以"]

EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF]")
QUESTION_RE = re.compile(r"[?？]|吗|呢|怎么|为什么|是不是|好不好|行不行|可以吗|在吗|干嘛|啥")
EXCLAIM_RE = re.compile(r"[!！]")
ELLIPSIS_RE = re.compile(r"\.\.\.|…")

INTENT_PATTERNS = [
    ("question", re.compile(r"[?？]|吗|呢|怎么|为什么|是不是|好不好|行不行|可以吗|在吗|干嘛")),
    ("affection", re.compile(r"喜欢|想你|爱你|抱抱|亲亲|晚安|早安|想你|么么|可爱")),
    ("criticism", re.compile(r"你怎么|为什么不|总是|又|烦|生气|失望|过分|讨厌|敷衍")),
    ("invitation", re.compile(r"出来|见面|一起|约|吃饭|看电影|周末|有空")),
    ("request", re.compile(r"帮我|借|能不能|可以吗|麻烦|求|拜托")),
]

STOP_PHRASES = {"哈哈", "嘿嘿", "嘻嘻", "什么", "这个", "那个", "就是", "然后", "但是",
                "因为", "所以", "可以", "没有", "不是", "一个", "我们", "你们", "他们",
                "自己", "现在", "时候", "真的", "感觉", "有点", "知道", "觉得"}


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, float(x)))


def mean(values, default=0.0):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else default


def median(values, default=0.0):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else default


def quantile(values, p, default=0):
    values = sorted(v for v in values if v is not None)
    if not values:
        return default
    return values[min(len(values) - 1, int(p * len(values)))]


def wilson(k, n, z=1.96):
    if n <= 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(clamp(center - half), 4), round(clamp(center + half), 4)]


def parse_ts(value):
    s = str(value or "").strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        return dt if dt.tzinfo else dt.replace(tzinfo=CST)
    except ValueError:
        return None


def safe_name(s, fallback="对象"):
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(s or "").strip())
    return (s.rstrip(". ")[:60] or fallback)


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def text_messages(msgs):
    return [m for m in msgs if m.get("type") == "text" and str(m.get("content") or "").strip()]


def is_target(m, target_name):
    if m.get("is_me") is True:
        return False
    if m.get("is_me") is False:
        return True
    return str(m.get("sender") or "") == target_name


def is_self(m, target_name, self_name):
    if m.get("is_me") is True:
        return True
    if m.get("is_me") is False:
        return False
    return str(m.get("sender") or "") == self_name


def sent_score(text):
    t = str(text or "")
    pos = sum(1 for w in POS_WORDS if w in t)
    neg = sum(1 for w in NEG_WORDS if w in t)
    if pos == 0 and neg == 0:
        return 0.0
    return clamp((pos - neg) / 2.5, -1.0, 1.0)


def tone_of(score):
    if score > 0.15:
        return "positive"
    if score < -0.15:
        return "negative"
    return "neutral"


def classify_intent(text):
    t = str(text or "")
    for name, pattern in INTENT_PATTERNS:
        if pattern.search(t):
            return name
    return "neutral"


def emoji_count(text):
    return len(EMOJI_RE.findall(str(text or "")))


def top_phrases(texts, limit=12):
    counter = {}
    for t in texts:
        clean = re.sub(r"[^\u4e00-\u9fff]+", "", EMOJI_RE.sub("", str(t or "")))
        for n in (2, 3, 4):
            for i in range(len(clean) - n + 1):
                gram = clean[i:i + n]
                if gram in STOP_PHRASES:
                    continue
                if any(x in gram for x in ("你我", "我你", "他我", "我他", "她我", "我她")):
                    continue
                counter[gram] = counter.get(gram, 0) + 1
    ranked = sorted(counter.items(), key=lambda kv: (-kv[1] * math.sqrt(len(kv[0])), kv[0]))
    selected = []
    for gram, count in ranked:
        if count < 3:
            break
        if any(gram in s or s in gram for s, _ in selected):
            continue
        selected.append((gram, count))
        if len(selected) >= limit:
            break
    return [{"phrase": k, "count": v} for k, v in selected]


def vocab_richness(texts):
    grams, uniq = 0, set()
    for t in texts:
        clean = re.sub(r"[\s\d\W_]+", "", str(t or ""))
        for i in range(len(clean) - 1):
            gram = clean[i:i + 2]
            grams += 1
            uniq.add(gram)
    return len(uniq) / grams if grams else 0.0


def style_stats(msgs, target_name):
    tmsgs = text_messages([m for m in msgs if is_target(m, target_name)])
    texts = [str(m.get("content") or "") for m in tmsgs]
    lengths = [len(t) for t in texts]
    n = len(texts) or 1
    emoji_total = sum(emoji_count(t) for t in texts)
    return {
        "n": len(texts),
        "mean_len": round(mean(lengths), 2),
        "median_len": median(lengths),
        "p90_len": quantile(lengths, 0.9),
        "short_rate": round(sum(1 for x in lengths if x <= 5) / n, 4),
        "long_rate": round(sum(1 for x in lengths if x >= 20) / n, 4),
        "question_rate": round(sum(1 for t in texts if QUESTION_RE.search(t)) / n, 4),
        "exclaim_rate": round(sum(1 for t in texts if EXCLAIM_RE.search(t)) / n, 4),
        "ellipsis_rate": round(sum(1 for t in texts if ELLIPSIS_RE.search(t)) / n, 4),
        "emoji_rate": round(sum(1 for t in texts if emoji_count(t) > 0) / n, 4),
        "emoji_per_msg": round(emoji_total / n, 3),
        "laugh_rate": round(sum(1 for t in texts if any(w in t for w in LAUGH_WORDS)) / n, 4),
        "hedge_rate": round(sum(1 for t in texts if any(w in t for w in HEDGE_WORDS)) / n, 4),
        "pos_rate": round(sum(1 for t in texts if any(w in t for w in POS_WORDS)) / n, 4),
        "neg_rate": round(sum(1 for t in texts if any(w in t for w in NEG_WORDS)) / n, 4),
        "punct_rate": round(sum(1 for t in texts if re.search(r"[。！？!?，,、；;：:]", t)) / n, 4),
        "plan_rate": round(sum(1 for t in texts if any(w in t for w in PLAN_WORDS)) / n, 4),
        "vocab_richness": round(vocab_richness(texts), 4),
        "top_phrases": top_phrases(texts),
        "examples": [t[:40] for t in texts[-5:]],
    }


def temporal_stats(msgs, target_name, self_name):
    rows = []
    for m in msgs:
        dt = parse_ts(m.get("ts"))
        if dt:
            rows.append((dt, m))
    rows.sort(key=lambda x: x[0])
    target_rows = [(dt, m) for dt, m in rows if is_target(m, target_name)]
    if not target_rows:
        return {"active_days": 0, "span_days": 0, "initiation_rate": 0.0,
                "session_count": 0, "reply_latency_median_sec": 0, "reply_latency_p90_sec": 0,
                "late_night_rate": 0.0, "hourly": [0] * 24, "burstiness": 0.0,
                "double_text_rate": 0.0, "msgs_per_active_day": 0.0}

    dates = sorted({dt.date() for dt, _ in target_rows})
    span = (dates[-1] - dates[0]).days + 1 if dates else 0
    daily = {}
    for dt, _ in target_rows:
        daily[dt.date()] = daily.get(dt.date(), 0) + 1
    counts = list(daily.values())

    sessions = []
    current = []
    for dt, m in rows:
        if current and (dt - current[-1][0]).total_seconds() > 30 * 60:
            sessions.append(current)
            current = []
        current.append((dt, m))
    if current:
        sessions.append(current)
    target_starts = sum(1 for s in sessions if s and is_target(s[0][1], target_name))

    latencies = []
    for i in range(1, len(rows)):
        prev_dt, prev_m = rows[i - 1]
        dt, m = rows[i]
        if is_self(prev_m, target_name, self_name) and is_target(m, target_name):
            gap = (dt - prev_dt).total_seconds()
            if 0 <= gap <= 24 * 3600:
                latencies.append(gap)

    late = sum(1 for dt, _ in target_rows if dt.hour < 6)
    hourly = [0] * 24
    for dt, _ in target_rows:
        hourly[dt.hour] += 1

    double_text = 0
    for i in range(1, len(target_rows)):
        if (target_rows[i][0] - target_rows[i - 1][0]).total_seconds() <= 30 * 60:
            double_text += 1

    return {
        "active_days": len(dates),
        "span_days": span,
        "first_seen": target_rows[0][0].isoformat(timespec="seconds"),
        "last_seen": target_rows[-1][0].isoformat(timespec="seconds"),
        "initiation_rate": round(target_starts / max(1, len(sessions)), 4),
        "session_count": len(sessions),
        "reply_latency_median_sec": round(median(latencies), 1),
        "reply_latency_p90_sec": round(quantile(latencies, 0.9), 1),
        "late_night_rate": round(late / max(1, len(target_rows)), 4),
        "hourly": hourly,
        "burstiness": round(statistics.pstdev(counts) / mean(counts, 1.0), 4) if len(counts) > 1 else 0.0,
        "double_text_rate": round(double_text / max(1, len(target_rows) - 1), 4),
        "msgs_per_active_day": round(len(target_rows) / max(1, len(dates)), 2),
    }


def big5_proxy(style, temporal):
    openness = clamp(0.25 + 0.9 * style["vocab_richness"] + 0.15 * style["question_rate"] + 0.1 * style["emoji_rate"])
    conscientiousness = clamp(0.30 + 0.30 * style["punct_rate"] + 0.25 * style["plan_rate"] + 0.15 * (1 - style["short_rate"]))
    extraversion = clamp(0.20 + 0.35 * temporal["initiation_rate"] + 0.20 * style["exclaim_rate"]
                        + 0.15 * style["emoji_rate"] + 0.10 * clamp(temporal["msgs_per_active_day"] / 50))
    agreeableness = clamp(0.30 + 0.45 * style["pos_rate"] + 0.20 * style["hedge_rate"] + 0.15 * (1 - style["neg_rate"]))
    neuroticism = clamp(0.15 + 0.45 * style["neg_rate"] + 0.20 * clamp(temporal["burstiness"])
                        + 0.10 * temporal["late_night_rate"] + 0.10 * style["question_rate"])
    return {
        "openness": round(openness, 4),
        "conscientiousness": round(conscientiousness, 4),
        "extraversion": round(extraversion, 4),
        "agreeableness": round(agreeableness, 4),
        "neuroticism": round(neuroticism, 4),
    }


def compute_axes(big5, style, temporal):
    p_axis = clamp(0.50 * big5["agreeableness"] + 0.30 * big5["conscientiousness"] + 0.20 * (1 - big5["neuroticism"]))
    c_axis = clamp(0.50 * big5["openness"] + 0.30 * (1 - style["short_rate"]) + 0.20 * style["question_rate"])
    b_axis = clamp(0.50 * big5["extraversion"] + 0.30 * temporal["initiation_rate"] + 0.20 * style["exclaim_rate"])
    return {"P": round(p_axis, 4), "C": round(c_axis, 4), "B": round(b_axis, 4)}


def monthly_trajectory(msgs, target_name, self_name):
    buckets = {}
    for m in msgs:
        dt = parse_ts(m.get("ts"))
        if dt:
            buckets.setdefault(dt.strftime("%Y-%m"), []).append(m)
    out = []
    for month in sorted(buckets):
        subset = buckets[month]
        style = style_stats(subset, target_name)
        temporal = temporal_stats(subset, target_name, self_name)
        big5 = big5_proxy(style, temporal)
        axes = compute_axes(big5, style, temporal)
        axes["t"] = month
        axes["n"] = style["n"]
        out.append(axes)
    return out


def conditional_rules(msgs, target_name, self_name):
    rows = sorted([m for m in msgs if parse_ts(m.get("ts"))], key=lambda m: parse_ts(m.get("ts")))
    buckets = {}
    for i, m in enumerate(rows):
        if not (m.get("type") == "text" and is_self(m, target_name, self_name)):
            continue
        intent = classify_intent(m.get("content", ""))
        reply = None
        for nxt in rows[i + 1:]:
            if not is_target(nxt, target_name):
                continue
            gap = (parse_ts(nxt.get("ts")) - parse_ts(m.get("ts"))).total_seconds()
            if gap < 0:
                continue
            if gap <= 6 * 3600:
                reply = nxt
            break
        b = buckets.setdefault(intent, {"n": 0, "reply": 0, "pos": 0, "lat": [], "examples": []})
        b["n"] += 1
        if reply is not None:
            b["reply"] += 1
            score = sent_score(reply.get("content", ""))
            if score > 0.15:
                b["pos"] += 1
            b["lat"].append((parse_ts(reply.get("ts")) - parse_ts(m.get("ts"))).total_seconds())
            if len(b["examples"]) < 2:
                b["examples"].append(str(reply.get("content") or "")[:40])

    rules = []
    for idx, (intent, b) in enumerate(sorted(buckets.items(), key=lambda kv: -kv[1]["n"]), 1):
        if b["n"] < 3:
            continue
        rules.append({
            "id": "R%d" % idx,
            "trigger": intent,
            "n": b["n"],
            "reply_rate": round(b["reply"] / b["n"], 4),
            "reply_ci": wilson(b["reply"], b["n"]),
            "positive_rate": round(b["pos"] / max(1, b["reply"]), 4),
            "latency_median_sec": round(median(b["lat"]), 1),
            "example": b["examples"],
            "evidence": "B" if b["n"] >= 10 else "C",
            "note": "条件回复率是观察相关，不是因果；样本 <10 只作个案。",
        })
    return rules[:8]


def behavior_model(msgs, target_name, self_name):
    rows = sorted([m for m in msgs if parse_ts(m.get("ts"))], key=lambda m: parse_ts(m.get("ts")))
    windows = {"1h": 0, "6h": 0, "24h": 0}
    total = 0
    latencies = []
    for i, m in enumerate(rows):
        if not is_self(m, target_name, self_name) or m.get("type") == "system":
            continue
        total += 1
        reply = None
        for nxt in rows[i + 1:]:
            if not is_target(nxt, target_name):
                continue
            reply = nxt
            break
        if reply is None:
            continue
        gap = (parse_ts(reply.get("ts")) - parse_ts(m.get("ts"))).total_seconds()
        if gap < 0 or gap > 24 * 3600:
            continue
        latencies.append(gap)
        if gap <= 3600:
            windows["1h"] += 1
        if gap <= 6 * 3600:
            windows["6h"] += 1
        windows["24h"] += 1

    target_msgs = [m for m in rows if is_target(m, target_name)]
    tones = [tone_of(sent_score(m.get("content", ""))) for m in text_messages(target_msgs)]
    tone_counts = {k: tones.count(k) for k in ("positive", "neutral", "negative")}
    type_counts = {}
    for m in target_msgs:
        type_counts[m.get("type", "other")] = type_counts.get(m.get("type", "other"), 0) + 1
    lengths = [len(str(m.get("content") or "")) for m in text_messages(target_msgs)]
    length_dist = {
        "short": round(sum(1 for x in lengths if x <= 5) / max(1, len(lengths)), 4),
        "mid": round(sum(1 for x in lengths if 5 < x <= 20) / max(1, len(lengths)), 4),
        "long": round(sum(1 for x in lengths if x > 20) / max(1, len(lengths)), 4),
    }

    states = ["positive", "neutral", "negative"]
    matrix = {a: {b: 1.0 for b in states} for a in states}
    for i in range(len(tones) - 1):
        matrix[tones[i]][tones[i + 1]] += 1
    for a in states:
        s = sum(matrix[a].values())
        for b in states:
            matrix[a][b] = round(matrix[a][b] / s, 4)

    return {
        "reply_within": {
            "1h": round(windows["1h"] / max(1, total), 4),
            "6h": round(windows["6h"] / max(1, total), 4),
            "24h": round(windows["24h"] / max(1, total), 4),
            "n": total,
            "ci_24h": wilson(windows["24h"], total),
            "latency_median_sec": round(median(latencies), 1),
            "note": "分母是所有“我”发出的非系统消息；24 小时内无回复按未回复计。",
        },
        "next_message": {
            "type_dist": {k: round(v / max(1, len(target_msgs)), 4) for k, v in type_counts.items()},
            "length_dist": length_dist,
            "tone_dist": {k: round(v / max(1, len(tones)), 4) for k, v in tone_counts.items()},
        },
        "mood_transition": {"states": states, "matrix": matrix},
        "initiation_per_day": None,
    }


def persona_from_twin(twin):
    if persona_engine is None:
        return None
    big5 = {k: v["score"] for k, v in twin["traits"]["big5"].items()}
    bm = twin["behavior_model"]
    nxt = bm["next_message"]
    ldist = nxt["length_dist"]
    behaviors = [
        {"id": "reply_short", "label": "短句回应", "intent": "approach", "prior": max(0.05, ldist.get("short", 0.4)),
         "utility": {"social": 0.4, "energy": 0.2}, "templates": ["嗯嗯", "在", "好"]},
        {"id": "reply_long", "label": "展开解释", "intent": "approach", "prior": max(0.05, ldist.get("long", 0.2)),
         "utility": {"social": 0.6, "esteem": 0.3}, "templates": ["其实我想说的是，{event}", "我跟你说"]},
        {"id": "ask_back", "label": "反问确认", "intent": "seek_support",
         "prior": max(0.05, twin["language_model"]["question_rate"]),
         "utility": {"safety": 0.5, "social": 0.3}, "templates": ["你怎么突然这么说", "真的吗"]},
        {"id": "delay", "label": "先不回/拖着", "intent": "avoid", "prior": max(0.05, 1 - bm["reply_within"]["6h"]),
         "utility": {"energy": 0.6, "safety": 0.4}, "templates": ["我先忙会儿", "等下说"]},
        {"id": "deflect", "label": "转移话题", "intent": "withdraw", "prior": 0.10,
         "utility": {"safety": 0.4, "social": -0.1}, "templates": ["不说这个了", "哈哈"]},
    ]
    return {
        "name": twin["meta"]["target"],
        "traits": {
            "openness": big5["openness"], "conscientiousness": big5["conscientiousness"],
            "extraversion": big5["extraversion"], "agreeableness": big5["agreeableness"],
            "neuroticism": big5["neuroticism"],
        },
        "needs": {"energy": 0.5, "social": big5["extraversion"], "esteem": 0.5, "safety": 1 - big5["neuroticism"]},
        "values": {"face": 0.5, "loyalty": big5["agreeableness"], "achievement": 0.5, "security": 1 - big5["neuroticism"]},
        "rules": [],
        "behaviors": behaviors,
        "style": {
            "mean_len": twin["language_model"]["mean_len"],
            "emoji_p": twin["language_model"]["emoji_rate"],
            "hedge_p": twin["language_model"]["hedge_rate"],
            "phrases": [p["phrase"] for p in twin["language_model"]["top_phrases"][:8]],
            "fallbacks": ["嗯…", "我想想", "等一下"],
        },
        "boundaries": {
            "minor": bool(twin["boundaries"].get("minor")),
            "banned_keywords": ["做爱", "裸照", "性关系", "开房"],
            "crisis_keywords": ["不想活", "自杀", "跳楼", "割腕"],
            "misuse_keywords": ["冒充", "骗她转账", "操控她"],
        },
    }


def under_event(twin):
    if persona_engine is None:
        return {"status": "unavailable", "note": "persona_engine 未找到，跳过认知链预测。"}
    persona = persona_from_twin(twin)
    events = [
        ("cold", "你连续三天没有回她消息", 0.75, 0.1, 0.35),
        ("praise", "你夸她今天很好看", 0.45, 0.2, 0.40),
        ("invite", "你约她周末出来见面", 0.55, 0.25, 0.35),
        ("criticize", "你批评她做事不认真", 0.85, 0.35, 0.40),
        ("borrow", "你找她借一笔钱", 0.70, 0.55, 0.40),
        ("silence", "她给你发消息后你两天没回", 0.80, 0.1, 0.45),
    ]
    out = {}
    for key, text, intensity, public, relationship in events:
        model = {
            "persona": persona,
            "event": {"text": text, "intensity": intensity, "public": public,
                      "relationship": relationship, "mood": 0.5, "valence": -0.3 if key in ("cold", "criticize", "silence") else 0.2},
        }
        try:
            result = persona_engine.predict(model)
            out[key] = {
                "event": text,
                "blocked": result.get("blocked"),
                "emotion": result.get("emotion"),
                "intention": result.get("intention"),
                "behavior": result.get("behavior", [])[:3],
                "reply_variants": result.get("reply_variants"),
                "confidence": result.get("confidence"),
            }
        except Exception as exc:  # pragma: no cover
            out[key] = {"event": text, "error": str(exc)}
    return out


def build_twin(msgs, target_name, self_name, source="", minor=False):
    conv_keys = {}
    for m in msgs:
        key = (m.get("platform", ""), m.get("conv_id", ""), m.get("conv_name", ""))
        conv_keys[key] = conv_keys.get(key, 0) + 1
    groups = {}
    for m in msgs:
        key = (m.get("platform", ""), m.get("conv_id", ""), m.get("conv_name", ""))
        groups.setdefault(key, []).append(m)
    candidates = [(k, v) for k, v in groups.items() if k[2] == target_name]
    speaker_mode = False
    if candidates:
        key, conv_msgs = max(candidates, key=lambda kv: len(kv[1]))
    else:
        speaker = [(k, v) for k, v in groups.items()
                   if any(str(m.get("sender", "")) == target_name for m in v)]
        if not speaker:
            speaker = list(groups.items())
        key, conv_msgs = max(speaker, key=lambda kv: len(kv[1]))
        speaker_mode = any(str(m.get("sender", "")) == target_name for m in conv_msgs)
    if speaker_mode:
        # 多人会话：目标之外的发送者统一视为“对方/他人”，并在数据质量里标注
        conv_msgs = [dict(m, is_me=(str(m.get("sender", "")) != target_name)) for m in conv_msgs]

    style = style_stats(conv_msgs, target_name)
    temporal = temporal_stats(conv_msgs, target_name, self_name)
    big5 = big5_proxy(style, temporal)
    axes = compute_axes(big5, style, temporal)
    rules = conditional_rules(conv_msgs, target_name, self_name)
    bm = behavior_model(conv_msgs, target_name, self_name)
    bm["initiation_per_day"] = round(temporal["initiation_rate"] * temporal["session_count"]
                                     / max(1, temporal["active_days"]), 4)
    trajectory = monthly_trajectory(conv_msgs, target_name, self_name)

    target_count = sum(1 for m in conv_msgs if is_target(m, target_name))
    known = sum(1 for m in conv_msgs if m.get("is_me") is not None)
    if target_count >= 1000 and temporal["active_days"] >= 30:
        grade = "A"
    elif target_count >= 200 and temporal["active_days"] >= 7:
        grade = "B"
    else:
        grade = "C"

    twin = {
        "schema": SCHEMA,
        "generated_at": datetime.now(CST).isoformat(timespec="seconds"),
        "meta": {
            "target": target_name,
            "self_name": self_name,
            "platforms": sorted({m.get("platform", "") for m in conv_msgs}),
            "conv_id": key[1],
            "source": source,
            "skill_version": SKILL_VERSION,
            "message_count": len(conv_msgs),
        },
        "data_quality": {
            "total": len(conv_msgs),
            "mode": "speaker" if speaker_mode else "conversation",
            "target_messages": target_count,
            "self_messages": sum(1 for m in conv_msgs if is_self(m, target_name, self_name)),
            "is_me_known": known,
            "is_me_known_rate": round(known / max(1, len(conv_msgs)), 4),
            "active_days": temporal["active_days"],
            "span_days": temporal["span_days"],
            "first_seen": temporal.get("first_seen", ""),
            "last_seen": temporal.get("last_seen", ""),
            "confidence": grade,
            "limitations": [
                "大五为行为代理分，不是量表结果，置信度 C。",
                "条件回复率是相关，不证明因果。",
                "抖音 is_me 缺失时按二元推断，群聊不适用。",
                "未来行为会随环境变化，模型需要新证据校准。",
            ],
        },
        "traits": {
            "big5": {k: {"score": v, "confidence": "C", "basis": "语言与时间行为代理"} for k, v in big5.items()},
            "summary": "P=%.2f C=%.2f B=%.2f；证据档位 %s" % (axes["P"], axes["C"], axes["B"], grade),
        },
        "states": {
            "mood_baseline": round(mean([sent_score(m.get("content", "")) for m in text_messages(conv_msgs)
                                         if is_target(m, target_name)]), 4),
            "late_night_rate": temporal["late_night_rate"],
            "burstiness": temporal["burstiness"],
            "reply_latency_median_sec": temporal["reply_latency_median_sec"],
            "double_text_rate": temporal["double_text_rate"],
            "hourly": temporal["hourly"],
            "initiation_rate": temporal["initiation_rate"],
        },
        "rules": rules,
        "behavior_model": bm,
        "language_model": {
            "mean_len": style["mean_len"],
            "median_len": style["median_len"],
            "p90_len": style["p90_len"],
            "short_rate": style["short_rate"],
            "question_rate": style["question_rate"],
            "exclaim_rate": style["exclaim_rate"],
            "ellipsis_rate": style["ellipsis_rate"],
            "emoji_rate": style["emoji_rate"],
            "laugh_rate": style["laugh_rate"],
            "hedge_rate": style["hedge_rate"],
            "pos_rate": style["pos_rate"],
            "neg_rate": style["neg_rate"],
            "top_phrases": style["top_phrases"],
        },
        "predictions": {
            "next_24h": {
                "reply_probability": bm["reply_within"]["24h"],
                "reply_probability_ci": bm["reply_within"]["ci_24h"],
                "initiation_per_day": bm["initiation_per_day"],
                "expected_target_messages_per_day": temporal["msgs_per_active_day"],
            },
            "next_message": bm["next_message"],
            "under_event": {},
            "calibration": {"status": "not_calibrated", "brier": None,
                            "note": "需要留出时间段回测；当前只给观察概率。"},
        },
        "space3d": {
            "kind": "behavioral-semantic-3d",
            "note": "这是可计算的行为语义三维空间，不是照片级 3D 头像。",
            "axes": {
                "P": "人格轴：亲和 + 尽责 + 稳定",
                "C": "认知轴：开放 + 反思 + 低短句",
                "B": "行为轴：外显 + 主动 + 表达",
                "T": "时间轴：按月份形成轨迹",
            },
            "coords": axes,
            "trajectory": trajectory,
            "interpretation": "P/C/B 越接近 1 表示该维度越强；单点不是结论，轨迹与反例更重要。",
        },
        "boundaries": {
            "minor": bool(minor),
            "intimate_content_allowed": not bool(minor),
            "diagnosis": False,
            "criminal_labeling": False,
            "usage": "local-only; no upload; no send to subject; no manipulation",
            "crisis_protocol": "出现自伤/危机信号时停止模拟，先确认现实安全并联系可信成年人与专业帮助。",
        },
    }
    if speaker_mode:
        twin["data_quality"]["limitations"].append(
            "多人会话发言人模式：目标之外的发送者合并为“他人”，回复率只表示目标在他人发言后回应的倾向。")
    twin["predictions"]["under_event"] = under_event(twin)
    return twin


def render_md(twin):
    t = twin
    lines = [
        "# %s · 数字人三维模型" % t["meta"]["target"],
        "",
        "> schema `%s` · 生成 %s · 数据置信 %s · 平台 %s" % (
            t["schema"], t["generated_at"], t["data_quality"]["confidence"],
            "、".join(t["meta"]["platforms"])),
        "",
        "## 一、三维坐标",
        "",
        "| 轴 | 含义 | 坐标 |",
        "|---|---|---|",
        "| P | 人格：亲和 + 尽责 + 稳定 | %.4f |" % t["space3d"]["coords"]["P"],
        "| C | 认知：开放 + 反思 + 低短句 | %.4f |" % t["space3d"]["coords"]["C"],
        "| B | 行为：外显 + 主动 + 表达 | %.4f |" % t["space3d"]["coords"]["B"],
        "",
        "> %s" % t["space3d"]["note"],
        "",
        "## 二、大五代理分（C 级，不是量表）",
        "",
        "| 维度 | 分数 |",
        "|---|---|",
    ]
    for k, v in t["traits"]["big5"].items():
        lines.append("| %s | %.4f |" % (k, v["score"]))
    lines += [
        "",
        "## 三、语言指纹",
        "",
        "- 平均长度 %.2f，中位 %d，P90 %d" % (
            t["language_model"]["mean_len"], t["language_model"]["median_len"], t["language_model"]["p90_len"]),
        "- 短句率 %.2f%%，问句率 %.2f%%，表情率 %.2f%%，语气词/笑声率 %.2f%%" % (
            t["language_model"]["short_rate"] * 100, t["language_model"]["question_rate"] * 100,
            t["language_model"]["emoji_rate"] * 100, t["language_model"]["laugh_rate"] * 100),
        "- 高频片段（未分词，可能跨词）：%s" % "、".join(p["phrase"] for p in t["language_model"]["top_phrases"][:10]),
        "",
        "## 四、时间与关系行为",
        "",
        "- 活跃 %d 天 / 跨度 %d 天；主动开启会话率 %.2f%%" % (
            t["data_quality"]["active_days"], t["data_quality"]["span_days"],
            t["states"]["initiation_rate"] * 100),
        "- 回复延迟中位 %.0f 秒；深夜消息率 %.2f%%；连续发消息率 %.2f%%" % (
            t["states"]["reply_latency_median_sec"], t["states"]["late_night_rate"] * 100,
            t["states"]["double_text_rate"] * 100),
        "",
        "## 五、条件规则（相关，不是因果）",
        "",
        "| 规则 | 触发 | n | 6h 内回复率 | 95% CI | 回复偏正面 | 中位延迟 | 档位 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in t["rules"]:
        lines.append("| %s | %s | %d | %.2f%% | %.2f–%.2f | %.2f%% | %.0f 秒 | %s |" % (
            r["id"], r["trigger"], r["n"], r["reply_rate"] * 100, r["reply_ci"][0] * 100,
            r["reply_ci"][1] * 100, r["positive_rate"] * 100, r["latency_median_sec"], r["evidence"]))
    lines += [
        "",
        "## 六、行为预测",
        "",
        "- 24 小时内回复概率：%.2f%%（95%% CI %.2f–%.2f，n=%d）" % (
            t["behavior_model"]["reply_within"]["24h"] * 100,
            t["behavior_model"]["reply_within"]["ci_24h"][0] * 100,
            t["behavior_model"]["reply_within"]["ci_24h"][1] * 100,
            t["behavior_model"]["reply_within"]["n"]),
        "- 每条消息后 1h / 6h / 24h 回复率：%.2f%% / %.2f%% / %.2f%%" % (
            t["behavior_model"]["reply_within"]["1h"] * 100,
            t["behavior_model"]["reply_within"]["6h"] * 100,
            t["behavior_model"]["reply_within"]["24h"] * 100),
        "- 下一条消息：类型 %s；长度 %s；语气 %s" % (
            json.dumps(t["behavior_model"]["next_message"]["type_dist"], ensure_ascii=False),
            json.dumps(t["behavior_model"]["next_message"]["length_dist"], ensure_ascii=False),
            json.dumps(t["behavior_model"]["next_message"]["tone_dist"], ensure_ascii=False)),
        "",
        "## 七、典型事件下的认知链",
        "",
        "| 事件 | 情绪 top | 意图 top | 行为 top | 档位 |",
        "|---|---|---|---|---|",
    ]
    for key, item in (t["predictions"].get("under_event") or {}).items():
        if "error" in item or item.get("blocked"):
            lines.append("| %s | - | - | %s | 拦截/失败 |" % (item.get("event", key), item.get("blocked")))
            continue
        emo = sorted((item.get("emotion") or {}).items(), key=lambda kv: -kv[1])[:1]
        itn = sorted((item.get("intention") or {}).items(), key=lambda kv: -kv[1])[:1]
        beh = (item.get("behavior") or [{}])[0]
        lines.append("| %s | %s %.0f%% | %s %.0f%% | %s %.0f%% | %s |" % (
            item.get("event", key), emo[0][0] if emo else "-", (emo[0][1] * 100) if emo else 0,
            itn[0][0] if itn else "-", (itn[0][1] * 100) if itn else 0,
            beh.get("label", "-"), beh.get("p", 0) * 100, item.get("confidence", "C")))
    lines += [
        "",
        "## 八、数据质量与缺口",
        "",
        "- 总消息 %d，对象 %d，我 %d，is_me 已知率 %.2f%%" % (
            t["data_quality"]["total"], t["data_quality"]["target_messages"],
            t["data_quality"]["self_messages"], t["data_quality"]["is_me_known_rate"] * 100),
        "- 时间范围：%s — %s" % (t["data_quality"]["first_seen"], t["data_quality"]["last_seen"]),
    ]
    for x in t["data_quality"]["limitations"]:
        lines.append("- %s" % x)
    lines += [
        "",
        "## 九、边界",
        "",
        "- 只做行为概率，不做临床诊断，不给当事人贴犯罪标签。",
        "- 未成年人：亲密/性相关预测默认拦截；危机信号转介现实支持。",
        "- 成品不发给当事人；当事人说停就停。",
        "- 三维模型是行为语义空间，不是照片级 3D 头像。",
        "",
    ]
    return "\n".join(lines)


def render_svg(twin):
    coords = twin["space3d"]["coords"]
    w, h = 720, 520
    cx, cy, scale = 360, 280, 300
    cos30, sin30 = 0.866, 0.5

    def project(p, c, b):
        x = cx + (p - 0.5) * scale * cos30 - (b - 0.5) * scale * cos30
        y = cy - (c - 0.5) * scale + ((p - 0.5) + (b - 0.5)) * scale * sin30 * 0.5
        return x, y

    ox, oy = project(0, 0, 0)
    px, py = project(1, 0, 0)
    cx2, cy2 = project(0, 1, 0)
    bx, by = project(0, 0, 1)
    tx, ty = project(coords["P"], coords["C"], coords["B"])
    points = []
    for item in twin["space3d"].get("trajectory", []):
        x, y = project(item["P"], item["C"], item["B"])
        points.append("%.1f,%.1f" % (x, y))
    name = twin["meta"]["target"].replace("&", "&amp;").replace("<", "&lt;")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">' % (w, h, w, h),
        '<rect width="100%" height="100%" fill="#0f1420"/>',
        '<g stroke="#4b5d7a" stroke-width="2" fill="none">',
        '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (ox, oy, px, py),
        '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (ox, oy, cx2, cy2),
        '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (ox, oy, bx, by),
        '</g>',
        '<g fill="#8fa6c9" font-family="Microsoft YaHei, sans-serif" font-size="15">',
        '<text x="%.1f" y="%.1f">P 人格</text>' % (px + 8, py + 4),
        '<text x="%.1f" y="%.1f">C 认知</text>' % (cx2 - 18, cy2 - 12),
        '<text x="%.1f" y="%.1f">B 行为</text>' % (bx + 8, by + 4),
        '</g>',
    ]
    if len(points) > 1:
        svg.append('<polyline points="%s" fill="none" stroke="#3ddc97" stroke-width="2" opacity="0.55"/>' % " ".join(points))
    for i, p in enumerate(points):
        x, y = p.split(",")
        svg.append('<circle cx="%s" cy="%s" r="3" fill="#3ddc97" opacity="0.7"/>' % (x, y))
    svg += [
        '<circle cx="%.1f" cy="%.1f" r="9" fill="#ffcc66"/>' % (tx, ty),
        '<circle cx="%.1f" cy="%.1f" r="18" fill="none" stroke="#ffcc66" opacity="0.4"/>' % (tx, ty),
        '<text x="%.1f" y="%.1f" fill="#ffcc66" font-family="Microsoft YaHei, sans-serif" font-size="16">%s</text>' % (tx + 14, ty - 14, name),
        '<text x="24" y="34" fill="#e8eef8" font-family="Microsoft YaHei, sans-serif" font-size="20">%s · 三维行为语义坐标</text>' % name,
        '<text x="24" y="60" fill="#8fa6c9" font-family="Microsoft YaHei, sans-serif" font-size="13">P=%.3f  C=%.3f  B=%.3f  ·  %s</text>' % (
            coords["P"], coords["C"], coords["B"], twin["data_quality"]["confidence"]),
        '<text x="24" y="%d" fill="#6f819e" font-family="Microsoft YaHei, sans-serif" font-size="12">'
        '行为语义空间，不是照片级 3D 头像；轨迹点按月份排列。</text>' % (h - 24),
        '</svg>',
    ]
    return "\n".join(svg)


def write_outputs(twin, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    name = safe_name(twin["meta"]["target"])
    json_path = os.path.join(out_dir, "digital_twin_%s.json" % name)
    md_path = os.path.join(out_dir, "数字人三维模型_%s.md" % name)
    svg_path = os.path.join(out_dir, "数字人三维坐标_%s.svg" % name)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(twin, f, ensure_ascii=False, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_md(twin))
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(render_svg(twin))
    print("[+] 数字人模型：%s" % json_path)
    print("    三维说明：%s" % md_path)
    print("    三维图：  %s" % svg_path)
    print("    P/C/B：%.3f / %.3f / %.3f，置信 %s" % (
        twin["space3d"]["coords"]["P"], twin["space3d"]["coords"]["C"],
        twin["space3d"]["coords"]["B"], twin["data_quality"]["confidence"]))
    return json_path, md_path, svg_path


def select_messages(msgs, target, conv):
    if conv:
        return [m for m in msgs if conv in str(m.get("conv_name", ""))]
    picked = [m for m in msgs if str(m.get("conv_name", "")) == target]
    if picked:
        return picked
    # 目标可能是多人会话里的某个发言人：按 sender 取，保留同一会话上下文
    speaker = [m for m in msgs if str(m.get("sender", "")) == target]
    if speaker:
        conv_ids = {(m.get("platform", ""), m.get("conv_id", "")) for m in speaker}
        return [m for m in msgs
                if (m.get("platform", ""), m.get("conv_id", "")) in conv_ids]
    return msgs


def selftest():
    base = datetime(2026, 1, 1, 20, 0, tzinfo=CST)
    msgs = []
    for day in range(20):
        for i in range(6):
            who_target = (i % 3 != 0)
            sender = "小明"
            is_me = not who_target
            if is_me:
                sender = "我"
            text = ("今天有点累，你呢？" if who_target and i % 2 else
                    ("哈哈好的" if who_target else "在的，我跟你说个事"))
            ts = (base + timedelta(days=day, minutes=i * 7)).isoformat(timespec="seconds")
            msgs.append({
                "platform": "wechat", "conv_id": "c1", "conv_name": "小明",
                "msg_id": "m%d_%d" % (day, i), "ts": ts, "sender": sender,
                "sender_id": "u1" if who_target else "me", "is_me": is_me,
                "type": "text", "content": text, "media": {}, "meta": {},
            })
    twin = build_twin(msgs, "小明", "我", source="selftest", minor=False)
    required = ["schema", "meta", "data_quality", "traits", "states", "rules",
                "behavior_model", "language_model", "predictions", "space3d", "boundaries"]
    assert all(k in twin for k in required), twin.keys()
    for axis in ("P", "C", "B"):
        assert 0.0 <= twin["space3d"]["coords"][axis] <= 1.0
    bw = twin["behavior_model"]["reply_within"]
    assert 0.0 <= bw["1h"] <= bw["6h"] <= bw["24h"] <= 1.0
    assert abs(sum(twin["behavior_model"]["next_message"]["length_dist"].values()) - 1.0) < 1e-3
    assert twin["data_quality"]["target_messages"] > 0
    assert twin["rules"], "条件规则不应为空"
    assert twin["predictions"]["under_event"], "事件预测不应为空"
    twin2 = build_twin(msgs, "小明", "我", source="selftest", minor=False)
    assert twin["space3d"]["coords"] == twin2["space3d"]["coords"]
    md = render_md(twin)
    svg = render_svg(twin)
    assert md.startswith("# 小明 · 数字人三维模型"), md[:40]
    assert "<svg" in svg and "P 人格" in svg
    minor_twin = build_twin(msgs, "小明", "我", minor=True)
    assert minor_twin["boundaries"]["intimate_content_allowed"] is False
    print("SELFTEST PASS：三维坐标、大五代理、规则、回复分布、事件链、确定性、未成年人边界全部通过")


def main(argv=None):
    ap = argparse.ArgumentParser(description="数字人三维建模与概率预测（零依赖）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("-i", "--input", required=True, help="chat_unified.jsonl")
    b.add_argument("--target", required=True, help="对象昵称")
    b.add_argument("--self-name", default="我", help="代表“我”的昵称")
    b.add_argument("--conv", default="", help="会话名包含关键词")
    b.add_argument("--minor", action="store_true", help="对象为未成年人：拦截亲密/性预测")
    b.add_argument("-o", "--out", default="twin", help="输出目录")
    sub.add_parser("selftest")
    args = ap.parse_args(argv)

    if args.cmd == "selftest":
        selftest()
        return 0
    rows = load_jsonl(args.input)
    picked = select_messages(rows, args.target, args.conv)
    if not picked:
        print("[-] 没有匹配的消息")
        return 2
    twin = build_twin(picked, args.target, args.self_name, source=os.path.abspath(args.input), minor=args.minor)
    write_outputs(twin, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
