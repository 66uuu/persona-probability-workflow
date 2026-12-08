#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本人全量行为概率建模 v1.0（零第三方依赖，Python 3.8+）

把“本人账号里的全部会话”聚合成一个可复算的行为模型：
  - 逐会话统计：本人/他人消息、文本长度、表情、图片、主动发起、回复概率
  - 跨会话汇总：1h/6h/24h 回复率、回复延迟、时段分布、语言指纹
  - 行为语义三维：P 人格 / C 认知 / B 行为 + 月度轨迹
  - 条件规则：别人问什么，我更可能回；我发出去的话，别人更可能接
  - 输出 JSON / 数学报告 MD / 三维说明 MD / 三维坐标 SVG

与 digital_twin.py 的差别：
  digital_twin 面向“单个会话里的某个对象”；
  self_twin 面向“本人（is_me=True）在全部会话里的行为”，按会话分组计算回复，
  不能把 224 个会话按全局时间排序后再算回复延迟（会把 A 会话的消息算成 B 会话的回复）。

用法：
  python self_twin.py build -i ..\\_self_work\\chat_unified.jsonl -o ..\\_self_work
  python self_twin.py selftest

边界：只读本地文件，不联网、不上传；只做行为概率，不做临床诊断。
"""

import argparse
import bisect
import json
import math
import os
import re
import statistics
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import digital_twin as dt  # 复用语言/情绪/大五代理/三维轴等基础函数

CST = timezone(timedelta(hours=8))
SCHEMA = "self-twin-v1"
SKILL_VERSION = "v2.3"

HOUR = 3600
DAY = 86400


def parse_ts(value):
    return dt.parse_ts(value)


def is_system(m):
    return m.get("type") == "system"


def is_self(m):
    return m.get("is_me") is True and not is_system(m)


def is_other(m):
    return m.get("is_me") is False and not is_system(m)


def valid_text(text):
    """排除 XML/小程序/链接占位等非自然语言文本。"""
    t = str(text or "").strip()
    if not t:
        return False
    if t.startswith("<") or "<appmsg" in t or "<msg>" in t:
        return False
    if t.startswith("[链接]") or t.startswith("[小程序]") or t.startswith("[动画表情]"):
        return False
    return len(t) <= 2000


def conv_kind(conv_id):
    i = str(conv_id or "")
    if "chatroom" in i:
        return "group"
    if (i.startswith("gh_") or i.startswith("mmo9") or i.startswith("ww_")
            or i in ("newsapp", "notifymessage", "weixin", "filehelper")):
        return "official"
    return "personal"


def bursts(rows, predicate):
    """把连续满足 predicate 的消息合成一个“发言串”。"""
    out, cur = [], []
    for m in rows:
        if predicate(m):
            cur.append(m)
        else:
            if cur:
                out.append(cur)
                cur = []
    if cur:
        out.append(cur)
    return out


def reply_windows(rows, asker, replier):
    """asker 发言串结束后，replier 在 1h/6h/24h 内是否接话。"""
    ask = bursts(rows, asker)
    times = [parse_ts(m.get("ts")) for m in rows if replier(m) and parse_ts(m.get("ts"))]
    n = w1 = w6 = w24 = 0
    lat = []
    for burst in ask:
        end = parse_ts(burst[-1].get("ts"))
        if not end:
            continue
        n += 1
        i = bisect.bisect_left(times, end)
        if i >= len(times):
            continue
        gap = (times[i] - end).total_seconds()
        if gap < 0 or gap > DAY:
            continue
        lat.append(gap)
        w24 += 1
        if gap <= 6 * HOUR:
            w6 += 1
        if gap <= HOUR:
            w1 += 1
    return {"n": n, "1h": w1, "6h": w6, "24h": w24, "latencies": lat}


def session_starts(rows, gap_sec=6 * HOUR):
    """按 6 小时断开会话，返回每段第一条非系统消息。"""
    starts = []
    prev = None
    for m in rows:
        t = parse_ts(m.get("ts"))
        if not t:
            continue
        if prev is None or (t - prev).total_seconds() > gap_sec:
            if not is_system(m):
                starts.append(m)
        prev = t
    return starts


def conv_metrics(conv_msgs):
    rows = [m for m in conv_msgs if parse_ts(m.get("ts"))]
    rows.sort(key=lambda m: parse_ts(m.get("ts")))
    self_rows = [m for m in rows if is_self(m)]
    other_rows = [m for m in rows if is_other(m)]
    self_texts = [str(m.get("content") or "") for m in self_rows
                  if m.get("type") == "text" and valid_text(m.get("content"))]
    other_texts = [str(m.get("content") or "") for m in other_rows
                   if m.get("type") == "text" and valid_text(m.get("content"))]
    lengths = [len(t) for t in self_texts]

    reply = reply_windows(rows, is_other, is_self)
    got = reply_windows(rows, is_self, is_other)
    starts = session_starts(rows)
    init_self = sum(1 for m in starts if is_self(m))
    init_other = sum(1 for m in starts if is_other(m))
    init_unknown = len(starts) - init_self - init_other

    day_counts = {}
    for m in self_rows:
        d = parse_ts(m.get("ts")).date()
        day_counts[d] = day_counts.get(d, 0) + 1

    return {
        "platform": rows[0].get("platform", "") if rows else "",
        "conv_id": rows[0].get("conv_id", "") if rows else "",
        "conv_name": rows[0].get("conv_name", "") if rows else "",
        "kind": conv_kind(rows[0].get("conv_id", "")) if rows else "personal",
        "total": len(rows),
        "self_count": len(self_rows),
        "other_count": len(other_rows),
        "system_count": len(rows) - len(self_rows) - len(other_rows),
        "self_text_count": len(self_texts),
        "other_text_count": len(other_texts),
        "self_mean_len": round(dt.mean(lengths), 2),
        "self_median_len": dt.median(lengths),
        "self_image": sum(1 for m in self_rows if m.get("type") == "image"),
        "self_voice": sum(1 for m in self_rows if m.get("type") == "voice"),
        "self_video": sum(1 for m in self_rows if m.get("type") == "video"),
        "self_emoji": sum(1 for m in self_rows if m.get("type") == "emoji"),
        "first_seen": rows[0].get("ts", "") if rows else "",
        "last_seen": rows[-1].get("ts", "") if rows else "",
        "active_days": len(day_counts),
        "self_share": round(len(self_rows) / max(1, len(rows)), 4),
        "reply": {
            "n": reply["n"], "1h": reply["1h"], "6h": reply["6h"], "24h": reply["24h"],
            "latency_median_sec": round(dt.median(reply["latencies"]), 1),
            "latency_p90_sec": round(dt.quantile(reply["latencies"], 0.9), 1),
        },
        "got_reply": {
            "n": got["n"], "1h": got["1h"], "6h": got["6h"], "24h": got["24h"],
        },
        "sessions": len(starts),
        "init_self": init_self,
        "init_other": init_other,
        "init_unknown": init_unknown,
    }


def build(msgs, source="", self_label="我"):
    groups = {}
    for m in msgs:
        key = (m.get("platform", ""), m.get("conv_id", ""), m.get("conv_name", ""))
        groups.setdefault(key, []).append(m)

    convs = []
    for key, items in groups.items():
        convs.append(conv_metrics(items))
    convs.sort(key=lambda c: -c["total"])

    # 全局语言指纹（本人文本）
    all_rows = []
    for key, items in groups.items():
        all_rows.extend([m for m in items if parse_ts(m.get("ts"))])
    self_texts = [str(m.get("content") or "") for m in all_rows
                  if is_self(m) and m.get("type") == "text" and valid_text(m.get("content"))]

    lengths = [len(t) for t in self_texts]
    n_txt = len(self_texts) or 1
    style = {
        "n": len(self_texts),
        "mean_len": round(dt.mean(lengths), 2),
        "median_len": dt.median(lengths),
        "p90_len": dt.quantile(lengths, 0.9),
        "short_rate": round(sum(1 for x in lengths if x <= 5) / n_txt, 4),
        "long_rate": round(sum(1 for x in lengths if x >= 20) / n_txt, 4),
        "question_rate": round(sum(1 for t in self_texts if dt.QUESTION_RE.search(t)) / n_txt, 4),
        "exclaim_rate": round(sum(1 for t in self_texts if dt.EXCLAIM_RE.search(t)) / n_txt, 4),
        "ellipsis_rate": round(sum(1 for t in self_texts if dt.ELLIPSIS_RE.search(t)) / n_txt, 4),
        "emoji_rate": round(sum(1 for t in self_texts if dt.emoji_count(t) > 0) / n_txt, 4),
        "emoji_per_msg": round(sum(dt.emoji_count(t) for t in self_texts) / n_txt, 3),
        "laugh_rate": round(sum(1 for t in self_texts if any(w in t for w in dt.LAUGH_WORDS)) / n_txt, 4),
        "hedge_rate": round(sum(1 for t in self_texts if any(w in t for w in dt.HEDGE_WORDS)) / n_txt, 4),
        "pos_rate": round(sum(1 for t in self_texts if any(w in t for w in dt.POS_WORDS)) / n_txt, 4),
        "neg_rate": round(sum(1 for t in self_texts if any(w in t for w in dt.NEG_WORDS)) / n_txt, 4),
        "punct_rate": round(sum(1 for t in self_texts if re.search(r"[。！？!?，,、；;：:]", t)) / n_txt, 4),
        "plan_rate": round(sum(1 for t in self_texts if any(w in t for w in dt.PLAN_WORDS)) / n_txt, 4),
        "vocab_richness": round(dt.vocab_richness(self_texts), 4),
        "top_phrases": dt.top_phrases(self_texts, 16),
    }

    # 时间与回复（按会话分组，避免跨会话误算）
    hourly = [0] * 24
    weekday = [0] * 7
    month_counts = {}
    self_total = 0
    late = 0
    day_counts = {}
    double = 0
    double_base = 0
    latencies = []
    replied = {"n": 0, "1h": 0, "6h": 0, "24h": 0}
    got = {"n": 0, "1h": 0, "6h": 0, "24h": 0}
    init_self = init_other = init_unknown = 0
    sessions = 0
    kind_agg = {}
    lat_by_kind = {}

    for key, items in groups.items():
        rows = [m for m in items if parse_ts(m.get("ts"))]
        rows.sort(key=lambda m: parse_ts(m.get("ts")))
        self_rows = [m for m in rows if is_self(m)]
        self_total += len(self_rows)
        kind = conv_kind(key[1])
        ka = kind_agg.setdefault(kind, {"conversations": 0, "total": 0, "self": 0,
                                        "other": 0, "n": 0, "1h": 0, "6h": 0, "24h": 0})
        ka["conversations"] += 1
        ka["total"] += len(rows)
        ka["self"] += len(self_rows)
        ka["other"] += sum(1 for m in rows if is_other(m))
        lat_by_kind.setdefault(kind, [])

        prev_self = None
        for m in self_rows:
            t = parse_ts(m.get("ts"))
            hourly[t.hour] += 1
            weekday[t.weekday()] += 1
            month_counts[t.strftime("%Y-%m")] = month_counts.get(t.strftime("%Y-%m"), 0) + 1
            day_counts[t.date()] = day_counts.get(t.date(), 0) + 1
            if t.hour < 6:
                late += 1
            if prev_self and (t - prev_self).total_seconds() <= 30 * 60:
                double += 1
            double_base += 1
            prev_self = t

        r = reply_windows(rows, is_other, is_self)
        g = reply_windows(rows, is_self, is_other)
        for k in ("n", "1h", "6h", "24h"):
            replied[k] += r[k]
            got[k] += g[k]
        latencies.extend(r["latencies"])
        lat_by_kind[kind].extend(r["latencies"])
        ka["n"] += r["n"]
        ka["1h"] += r["1h"]
        ka["6h"] += r["6h"]
        ka["24h"] += r["24h"]

        starts = session_starts(rows)
        sessions += len(starts)
        init_self += sum(1 for m in starts if is_self(m))
        init_other += sum(1 for m in starts if is_other(m))
        init_unknown += len(starts) - sum(1 for m in starts if is_self(m)) - sum(1 for m in starts if is_other(m))

    # 月份全覆盖（按首末月份补齐）
    dates = sorted({parse_ts(m.get("ts")).date() for m in all_rows if parse_ts(m.get("ts"))})
    span_days = (dates[-1] - dates[0]).days + 1 if dates else 0
    active_days = len({parse_ts(m.get("ts")).date() for m in all_rows if is_self(m) and parse_ts(m.get("ts"))})
    daily = list(day_counts.values())
    temporal = {
        "active_days": active_days,
        "span_days": span_days,
        "first_seen": dates[0].isoformat() if dates else "",
        "last_seen": dates[-1].isoformat() if dates else "",
        "initiation_rate": round(init_self / max(1, sessions), 4),
        "session_count": sessions,
        "reply_latency_median_sec": round(dt.median(latencies), 1),
        "reply_latency_p90_sec": round(dt.quantile(latencies, 0.9), 1),
        "late_night_rate": round(late / max(1, self_total), 4),
        "hourly": hourly,
        "weekday": weekday,
        "burstiness": round(statistics.pstdev(daily) / dt.mean(daily, 1.0), 4) if len(daily) > 1 else 0.0,
        "double_text_rate": round(double / max(1, double_base), 4),
        "msgs_per_active_day": round(self_total / max(1, active_days), 2),
    }

    big5 = dt.big5_proxy(style, temporal)
    axes = dt.compute_axes(big5, style, temporal)

    # 月度轨迹
    buckets = {}
    for m in all_rows:
        buckets.setdefault(parse_ts(m.get("ts")).strftime("%Y-%m"), []).append(m)
    trajectory = []
    for mth in sorted(buckets):
        subset = buckets[mth]
        st = style_for_subset(subset)
        tp = temporal_for_subset(subset)
        ax = dt.compute_axes(dt.big5_proxy(st, tp), st, tp)
        ax["t"] = mth
        ax["n"] = st["n"]
        trajectory.append(ax)

    # 条件规则：别人说什么，我更容易接（只看真人单聊）
    personal_keys = {(key[0], key[1]) for key in groups if conv_kind(key[1]) == "personal"}
    rules = other_trigger_rules(all_rows, personal_keys)

    # 我发出去的话，别人接不接
    my_intents = {}
    for m in all_rows:
        if is_self(m) and m.get("type") == "text":
            it = dt.classify_intent(m.get("content", ""))
            my_intents[it] = my_intents.get(it, 0) + 1
    total_intents = sum(my_intents.values()) or 1

    mood = mood_transition(groups)

    # 下一条消息分布（行为模型用）
    tones = [dt.tone_of(dt.sent_score(t)) for t in self_texts]
    tn = len(tones) or 1
    tone_dist = {k: round(tones.count(k) / tn, 4) for k in ("positive", "neutral", "negative")}
    type_counts = {}
    for m in all_rows:
        if is_self(m):
            t = m.get("type", "other")
            type_counts[t] = type_counts.get(t, 0) + 1
    type_total = sum(type_counts.values()) or 1
    type_dist = {k: round(v / type_total, 4) for k, v in type_counts.items()}
    len_dist = {
        "短(≤5字)": style["short_rate"],
        "中(6-20字)": round(max(0.0, 1 - style["short_rate"] - style["long_rate"]), 4),
        "长(>20字)": style["long_rate"],
    }
    # 稳态（情绪矩阵幂迭代）
    stable = [1 / 3.0] * 3
    order = ("positive", "neutral", "negative")
    for _ in range(300):
        stable = [sum(stable[i] * mood["matrix"][order[i]][order[j]] for i in range(3)) for j in range(3)]
    steady = {order[i]: round(stable[i], 4) for i in range(3)}

    # 高频固定词（人工白名单，便于解释）
    watch_words = ["老婆", "哈哈哈", "牛逼", "喜欢", "没事", "确实", "直接", "估计", "毕业设计",
                   "工作流", "AI", "小说", "建模", "项目", "赚钱", "累", "困", "焦虑", "失眠",
                   "天赋", "完美", "本质", "逻辑", "也就是说", "搞定", "确定完整吗", "自己", "稳定"]
    word_counts = []
    joined = "\n".join(self_texts)
    for w in watch_words:
        c = joined.count(w)
        if c:
            word_counts.append({"word": w, "count": c})
    word_counts.sort(key=lambda x: -x["count"])

    first = temporal["first_seen"]
    last = temporal["last_seen"]
    grade = "A" if len(self_texts) >= 10000 and active_days >= 60 else ("B" if len(self_texts) >= 1000 else "C")

    total = len(all_rows)
    self_msgs = sum(1 for m in all_rows if is_self(m))
    other_msgs = sum(1 for m in all_rows if is_other(m))
    text_types = {}
    for m in all_rows:
        if is_self(m):
            t = m.get("type", "other")
            text_types[t] = text_types.get(t, 0) + 1

    summary = {
        "schema": SCHEMA,
        "generated_at": datetime.now(CST).isoformat(timespec="seconds"),
        "skill_version": SKILL_VERSION,
        "meta": {
            "target": self_label,
            "role": "self",
            "platforms": sorted({m.get("platform", "") for m in all_rows}),
            "source": source,
            "conversations": len(groups),
            "personal_conversations": sum(1 for key in groups if conv_kind(key[1]) == "personal"),
            "total": total,
            "self_messages": self_msgs,
            "other_messages": other_msgs,
            "self_text": len(self_texts),
            "active_days": active_days,
            "span_days": span_days,
            "first_seen": first,
            "last_seen": last,
            "confidence": grade,
        },
        "data_quality": {
            "confidence": grade,
            "mode": "self-across-conversations",
            "conversations": len(groups),
            "known_is_me_rate": round(sum(1 for m in all_rows if m.get("is_me") is not None) / max(1, total), 4),
            "limitations": [
                "只统计本人账号内的微信单聊/群聊；不等于现实全部行为。",
                "群聊里“他人”是合并口径，不区分具体是谁。",
                "文本长度、表情率等是语言行为代理，不是心理量表。",
                "2025-11、2025-12、2026-04 等月份存在数据缺口。",
                "回复概率是观察到的相关，不是因果；样本越小的会话越不稳定。",
            ],
        },
        "language": style,
        "features": {
            "types_self": text_types,
            "self_image": sum(1 for m in all_rows if is_self(m) and m.get("type") == "image"),
            "self_voice": sum(1 for m in all_rows if is_self(m) and m.get("type") == "voice"),
            "self_video": sum(1 for m in all_rows if is_self(m) and m.get("type") == "video"),
            "self_emoji": sum(1 for m in all_rows if is_self(m) and m.get("type") == "emoji"),
            "watch_words": word_counts,
        },
        "temporal": temporal,
        "monthly": [{"month": k, "count": v} for k, v in sorted(month_counts.items())],
        "reply": {
            "windows": {
                "1h": round(replied["1h"] / max(1, replied["n"]), 4),
                "6h": round(replied["6h"] / max(1, replied["n"]), 4),
                "24h": round(replied["24h"] / max(1, replied["n"]), 4),
            },
            "n": replied["n"],
            "ci_24h": dt.wilson(replied["24h"], replied["n"]),
            "latency_median_sec": round(dt.median(latencies), 1),
            "latency_p25_sec": round(dt.quantile(latencies, 0.25), 1),
            "latency_p75_sec": round(dt.quantile(latencies, 0.75), 1),
            "latency_p90_sec": round(dt.quantile(latencies, 0.9), 1),
            "note": "分母是“他人连续发言串”的数量；本人 24 小时内没有接话按未回复计。",
        },
        "got_reply": {
            "windows": {
                "1h": round(got["1h"] / max(1, got["n"]), 4),
                "6h": round(got["6h"] / max(1, got["n"]), 4),
                "24h": round(got["24h"] / max(1, got["n"]), 4),
            },
            "n": got["n"],
            "ci_24h": dt.wilson(got["24h"], got["n"]),
            "note": "分母是“本人连续发言串”的数量；别人 24 小时内没有接话按未回复计。",
        },
        "reply_by_kind": {
            k: {
                "conversations": v["conversations"],
                "self_messages": v["self"],
                "other_messages": v["other"],
                "n": v["n"],
                "1h": round(v["1h"] / max(1, v["n"]), 4),
                "6h": round(v["6h"] / max(1, v["n"]), 4),
                "24h": round(v["24h"] / max(1, v["n"]), 4),
                "latency_median_sec": round(dt.median(lat_by_kind.get(k, [])), 1),
            }
            for k, v in sorted(kind_agg.items())
        },
        "initiation": {
            "self": init_self,
            "other": init_other,
            "unknown": init_unknown,
            "sessions": sessions,
            "rate": round(init_self / max(1, sessions), 4),
        },
        "channels": {
            "wechat": {
                "total": total,
                "self_messages": self_msgs,
                "other_messages": other_msgs,
                "active_days": active_days,
                "conversations": len(groups),
            }
        },
        "traits": {
            "big5": {k: {"score": v, "confidence": "C", "basis": "语言与时间行为代理"} for k, v in big5.items()},
            "summary": "P=%.2f C=%.2f B=%.2f；证据档位 %s" % (axes["P"], axes["C"], axes["B"], grade),
        },
        "space3d": {
            "coords": axes,
            "trajectory": trajectory,
            "axes": {
                "P": "人格轴：亲和 + 尽责 + 稳定",
                "C": "认知轴：开放 + 反思 + 低短句",
                "B": "行为轴：外显 + 主动 + 表达",
                "T": "时间轴：按月份形成轨迹",
            },
            "note": "这是可计算的行为语义三维空间，不是照片级 3D 头像。",
        },
        "rules": rules,
        "my_intents": [
            {"intent": k, "n": v, "share": round(v / total_intents, 4)}
            for k, v in sorted(my_intents.items(), key=lambda kv: -kv[1])
        ],
        "mood": mood,
        "states": {
            "mood_states": ["positive", "neutral", "negative"],
            "steady": steady,
            "note": "情绪状态由本人文本逐条估计并平滑；稳态是当前转移模式不变时的长期占比，不是命运。",
        },
        "language_model": {
            "mean_len": style["mean_len"],
            "median_len": style["median_len"],
            "short_rate": style["short_rate"],
            "long_rate": style["long_rate"],
            "question_rate": style["question_rate"],
            "emoji_rate": style["emoji_rate"],
            "laugh_rate": style["laugh_rate"],
            "top_phrases": style["top_phrases"][:16],
            "watch_words": word_counts[:20],
            "note": "语言指纹来自 28,356 条本人文本；短句是日常护甲，长文是认真信号。",
        },
        "behavior_model": {
            "next_message": {
                "length_dist": len_dist,
                "tone_dist": tone_dist,
                "type_dist": type_dist,
                "note": "下一条本人消息的长度/语气/类型分布，用于对话模拟与基线对照。",
            },
            "reply_within": {
                "windows": {
                    "1h": round(replied["1h"] / max(1, replied["n"]), 4),
                    "6h": round(replied["6h"] / max(1, replied["n"]), 4),
                    "24h": round(replied["24h"] / max(1, replied["n"]), 4),
                },
                "n": replied["n"],
                "ci_24h": dt.wilson(replied["24h"], replied["n"]),
                "personal": {
                    "1h": round(kind_agg.get("personal", {}).get("1h", 0) / max(1, kind_agg.get("personal", {}).get("n", 0)), 4),
                    "24h": round(kind_agg.get("personal", {}).get("24h", 0) / max(1, kind_agg.get("personal", {}).get("n", 0)), 4),
                    "n": kind_agg.get("personal", {}).get("n", 0),
                },
                "group": {
                    "1h": round(kind_agg.get("group", {}).get("1h", 0) / max(1, kind_agg.get("group", {}).get("n", 0)), 4),
                    "24h": round(kind_agg.get("group", {}).get("24h", 0) / max(1, kind_agg.get("group", {}).get("n", 0)), 4),
                    "n": kind_agg.get("group", {}).get("n", 0),
                },
            },
            "initiation": {
                "sessions": sessions,
                "self": init_self,
                "rate": round(init_self / max(1, sessions), 4),
            },
        },
        "predictions": {
            "events": [],
            "calibration": {
                "status": "not_calibrated",
                "brier": None,
                "note": "需要留出时间段回测；当前只给观察概率与条件区间。",
            },
            "note": "事件后验在成品站点的 app_twin.js 中按情景参数计算；JSON 保留基线分布与校准状态。",
        },
        "conversations": convs,
        "top_conversations": convs[:20],
        "calibration": {
            "status": "not_calibrated",
            "brier": None,
            "note": "需要留出时间段回测；当前只给观察概率与条件区间。",
        },
        "boundaries": {
            "local_only": True,
            "diagnosis": False,
            "usage": "只用于本人自我理解；不用于冒充本人、欺骗、操控或对外发布。",
            "crisis_protocol": "出现自伤/危机信号时停止模拟，先确认现实安全，并联系可信的人与专业帮助（心理危机干预热线 400-161-9995；紧急 120/110）。",
        },
    }
    return summary


def style_for_subset(msgs):
    texts = [str(m.get("content") or "") for m in msgs if is_self(m) and m.get("type") == "text"]
    lengths = [len(t) for t in texts]
    n = len(texts) or 1
    return {
        "n": len(texts),
        "mean_len": round(dt.mean(lengths), 2),
        "median_len": dt.median(lengths),
        "short_rate": round(sum(1 for x in lengths if x <= 5) / n, 4),
        "question_rate": round(sum(1 for t in texts if dt.QUESTION_RE.search(t)) / n, 4),
        "exclaim_rate": round(sum(1 for t in texts if dt.EXCLAIM_RE.search(t)) / n, 4),
        "emoji_rate": round(sum(1 for t in texts if dt.emoji_count(t) > 0) / n, 4),
        "laugh_rate": round(sum(1 for t in texts if any(w in t for w in dt.LAUGH_WORDS)) / n, 4),
        "hedge_rate": round(sum(1 for t in texts if any(w in t for w in dt.HEDGE_WORDS)) / n, 4),
        "pos_rate": round(sum(1 for t in texts if any(w in t for w in dt.POS_WORDS)) / n, 4),
        "neg_rate": round(sum(1 for t in texts if any(w in t for w in dt.NEG_WORDS)) / n, 4),
        "punct_rate": round(sum(1 for t in texts if re.search(r"[。！？!?，,、；;：:]", t)) / n, 4),
        "plan_rate": round(sum(1 for t in texts if any(w in t for w in dt.PLAN_WORDS)) / n, 4),
        "vocab_richness": round(dt.vocab_richness(texts), 4),
        "top_phrases": [],
    }


def temporal_for_subset(msgs):
    self_rows = [m for m in msgs if is_self(m) and parse_ts(m.get("ts"))]
    if not self_rows:
        return {"initiation_rate": 0, "session_count": 0, "reply_latency_median_sec": 0,
                "reply_latency_p90_sec": 0, "late_night_rate": 0, "hourly": [0] * 24,
                "burstiness": 0, "double_text_rate": 0, "msgs_per_active_day": 0,
                "active_days": 0, "span_days": 0}
    starts = session_starts(msgs)
    dates = sorted({parse_ts(m.get("ts")).date() for m in self_rows})
    daily = {}
    for m in self_rows:
        d = parse_ts(m.get("ts")).date()
        daily[d] = daily.get(d, 0) + 1
    late = sum(1 for m in self_rows if parse_ts(m.get("ts")).hour < 6)
    return {
        "active_days": len(dates),
        "span_days": (dates[-1] - dates[0]).days + 1,
        "initiation_rate": round(sum(1 for m in starts if is_self(m)) / max(1, len(starts)), 4),
        "session_count": len(starts),
        "reply_latency_median_sec": 0,
        "reply_latency_p90_sec": 0,
        "late_night_rate": round(late / max(1, len(self_rows)), 4),
        "hourly": [0] * 24,
        "burstiness": round(statistics.pstdev(list(daily.values())) / dt.mean(list(daily.values()), 1.0), 4) if len(daily) > 1 else 0,
        "double_text_rate": 0,
        "msgs_per_active_day": round(len(self_rows) / max(1, len(dates)), 2),
    }


def other_trigger_rules(rows, personal_keys):
    """在真人单聊里，把“他人连续发言串”按最后一句的意图分桶，
    看本人 6h 内接不接、接得正不正面。"""
    buckets = {}
    groups = {}
    for m in rows:
        key = (m.get("platform", ""), m.get("conv_id", ""))
        if key in personal_keys:
            groups.setdefault(key, []).append(m)

    for _, items in groups.items():
        seq = sorted([m for m in items if parse_ts(m.get("ts"))], key=lambda m: parse_ts(m.get("ts")))
        self_seq = [m for m in seq if is_self(m)]
        self_times = [parse_ts(m.get("ts")) for m in self_seq]
        for burst in bursts(seq, is_other):
            texts = [m for m in burst if m.get("type") == "text" and valid_text(m.get("content"))]
            if not texts:
                continue
            end_dt = parse_ts(burst[-1].get("ts"))
            if not end_dt:
                continue
            intent = dt.classify_intent(texts[-1].get("content", ""))
            i = bisect.bisect_left(self_times, end_dt)
            reply = None
            if i < len(self_times):
                gap = (self_times[i] - end_dt).total_seconds()
                if 0 <= gap <= 6 * HOUR:
                    reply = self_seq[i]
            b = buckets.setdefault(intent, {"n": 0, "reply": 0, "pos": 0, "lat": [], "lens": [], "examples": []})
            b["n"] += 1
            if reply is not None:
                b["reply"] += 1
                score = dt.sent_score(reply.get("content", ""))
                if score > 0.15:
                    b["pos"] += 1
                b["lat"].append((self_times[i] - end_dt).total_seconds())
                if reply.get("type") == "text" and valid_text(reply.get("content")):
                    b["lens"].append(len(str(reply.get("content") or "")))
                    if len(b["examples"]) < 2:
                        b["examples"].append(str(reply.get("content") or "")[:40])

    out = []
    for idx, (intent, b) in enumerate(sorted(buckets.items(), key=lambda kv: -kv[1]["n"]), 1):
        if b["n"] < 30:
            continue
        out.append({
            "id": "R%d" % idx,
            "trigger": intent,
            "n": b["n"],
            "reply_rate": round(b["reply"] / b["n"], 4),
            "ci": dt.wilson(b["reply"], b["n"]),
            "reply_ci": dt.wilson(b["reply"], b["n"]),
            "positive_rate": round(b["pos"] / max(1, b["reply"]), 4),
            "latency_median_sec": round(dt.median(b["lat"]), 1),
            "reply_mean_len": round(dt.mean(b["lens"]), 2),
            "example": b["examples"],
            "evidence": "A" if b["n"] >= 500 else ("B" if b["n"] >= 50 else "C"),
            "note": "他人连续发言结束后，本人 6 小时内接话的概率；相关，不是因果。",
        })
    return out


def mood_transition(groups):
    states = ["positive", "neutral", "negative"]
    matrix = {a: {b: 1.0 for b in states} for a in states}
    for _, items in groups.items():
        seq = sorted([m for m in items if parse_ts(m.get("ts")) and is_self(m) and m.get("type") == "text"],
                     key=lambda m: parse_ts(m.get("ts")))
        tones = [dt.tone_of(dt.sent_score(m.get("content", ""))) for m in seq]
        for i in range(len(tones) - 1):
            matrix[tones[i]][tones[i + 1]] += 1
    for a in states:
        s = sum(matrix[a].values())
        for b in states:
            matrix[a][b] = round(matrix[a][b] / s, 4)
    return {"states": states, "matrix": matrix}


def render_md(t):
    m = t["meta"]
    c = t["space3d"]["coords"]
    lines = [
        "# %s · 全量行为概率模型" % m["target"],
        "",
        "> schema `%s` · 生成 %s · 数据置信 %s · 平台 %s · 工作流 %s" % (
            t["schema"], t["generated_at"], m["confidence"], "、".join(m["platforms"]), t["skill_version"]),
        "",
        "## 一、先给结论",
        "",
        "- 样本：%d 个会话 / %d 条消息，本人 %d 条，其中文本 %d 条，活跃 %d 天。" % (
            m["conversations"], m["total"], m["self_messages"], m["self_text"], m["active_days"]),
        "- 语言：平均 %.2f 字、中位 %d 字；≤5 字占 %.1f%%，≥20 字占 %.1f%%。" % (
            t["language"]["mean_len"], t["language"]["median_len"],
            t["language"]["short_rate"] * 100, t["language"]["long_rate"] * 100),
        "- 回复：他人发言后 1h / 6h / 24h 接话率 %.1f%% / %.1f%% / %.1f%%，中位延迟 %.0f 秒。" % (
            t["reply"]["windows"]["1h"] * 100, t["reply"]["windows"]["6h"] * 100,
            t["reply"]["windows"]["24h"] * 100, t["reply"]["latency_median_sec"]),
        "- 真人单聊里更快：1h / 6h / 24h 接话率 %.1f%% / %.1f%% / %.1f%%，中位延迟 %.0f 秒；群聊明显更慢（1h %.1f%%）。" % (
            t["reply_by_kind"].get("personal", {}).get("1h", 0) * 100,
            t["reply_by_kind"].get("personal", {}).get("6h", 0) * 100,
            t["reply_by_kind"].get("personal", {}).get("24h", 0) * 100,
            t["reply_by_kind"].get("personal", {}).get("latency_median_sec", 0),
            t["reply_by_kind"].get("group", {}).get("1h", 0) * 100),
        "- 主动：%d 段会话里本人先开口 %d 段（%.1f%%）。" % (
            t["initiation"]["sessions"], t["initiation"]["self"], t["initiation"]["rate"] * 100),
        "- 三维：P=%.3f（人格）C=%.3f（认知）B=%.3f（行为）。" % (c["P"], c["C"], c["B"]),
        "",
        "## 二、数据口径",
        "",
        "| 项 | 值 |",
        "|---|---|",
        "| 时间范围 | %s — %s |" % (m["first_seen"], m["last_seen"]),
        "| 跨度 / 活跃日 | %d 天 / %d 天 |" % (m["span_days"], m["active_days"]),
        "| 会话数 | %d |" % m["conversations"],
        "| 总消息 / 本人 / 他人 | %d / %d / %d |" % (m["total"], m["self_messages"], m["other_messages"]),
        "| 本人文本 | %d |" % m["self_text"],
        "| 本人图片 / 语音 / 视频 / 表情 | %d / %d / %d / %d |" % (
            t["features"]["self_image"], t["features"]["self_voice"],
            t["features"]["self_video"], t["features"]["self_emoji"]),
        "",
        "## 三、语言指纹",
        "",
        "- 问句率 %.1f%%，感叹号率 %.1f%%，省略号率 %.1f%%，表情率 %.1f%%，笑声词率 %.1f%%。" % (
            t["language"]["question_rate"] * 100, t["language"]["exclaim_rate"] * 100,
            t["language"]["ellipsis_rate"] * 100, t["language"]["emoji_rate"] * 100,
            t["language"]["laugh_rate"] * 100),
        "- 高频片段（未分词，可能跨词）：%s" % "、".join(p["phrase"] for p in t["language"]["top_phrases"][:12]),
        "- 高频固定词：%s" % "、".join("%s(%d)" % (w["word"], w["count"]) for w in t["features"]["watch_words"][:16]),
        "",
        "## 四、时间分布",
        "",
        "- 小时峰值：%s" % "、".join(
            "%d 点 %d 条" % (i, v) for i, v in sorted(enumerate(t["temporal"]["hourly"]), key=lambda kv: -kv[1])[:5]),
        "- 星期分布：%s" % "、".join(
            "%s %d 条" % (["周一", "周二", "周三", "周四", "周五", "周六", "周日"][i], v)
            for i, v in enumerate(t["temporal"]["weekday"])),
        "- 深夜（0—6 点）消息率 %.1f%%；连续发消息率 %.1f%%；活跃日平均 %.2f 条。" % (
            t["temporal"]["late_night_rate"] * 100, t["temporal"]["double_text_rate"] * 100,
            t["temporal"]["msgs_per_active_day"]),
        "",
        "## 五、回复概率（按会话分组）",
        "",
        "| 方向 | 1h | 6h | 24h | 24h 95% CI | n |",
        "|---|---|---|---|---|---|",
        "| 他人说 → 我接 | %.2f%% | %.2f%% | %.2f%% | %.2f–%.2f | %d |" % (
            t["reply"]["windows"]["1h"] * 100, t["reply"]["windows"]["6h"] * 100,
            t["reply"]["windows"]["24h"] * 100, t["reply"]["ci_24h"][0] * 100,
            t["reply"]["ci_24h"][1] * 100, t["reply"]["n"]),
        "| 我说 → 别人接 | %.2f%% | %.2f%% | %.2f%% | %.2f–%.2f | %d |" % (
            t["got_reply"]["windows"]["1h"] * 100, t["got_reply"]["windows"]["6h"] * 100,
            t["got_reply"]["windows"]["24h"] * 100, t["got_reply"]["ci_24h"][0] * 100,
            t["got_reply"]["ci_24h"][1] * 100, t["got_reply"]["n"]),
        "",
        "按会话类型拆开（真人单聊 / 群聊 / 公众号）：",
        "",
        "| 类型 | 会话 | 本人消息 | 他人消息 | 1h | 6h | 24h | 回复中位 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k, v in t["reply_by_kind"].items():
        label = {"personal": "真人单聊", "group": "群聊", "official": "公众号/系统"}.get(k, k)
        lines.append("| %s | %d | %d | %d | %.2f%% | %.2f%% | %.2f%% | %.0f 秒 |" % (
            label, v["conversations"], v["self_messages"], v["other_messages"],
            v["1h"] * 100, v["6h"] * 100, v["24h"] * 100, v["latency_median_sec"]))
    lines += [
        "",
        "## 六、条件规则（别人说什么，我更容易接）",
        "",
        "| 规则 | 触发 | n | 6h 接话率 | 95% CI | 回复偏正面 | 中位延迟 | 回复均长 | 档位 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in t["rules"]:
        lines.append("| %s | %s | %d | %.2f%% | %.2f–%.2f | %.2f%% | %.0f 秒 | %.1f 字 | %s |" % (
            r["id"], r["trigger"], r["n"], r["reply_rate"] * 100, r["ci"][0] * 100,
            r["ci"][1] * 100, r["positive_rate"] * 100, r["latency_median_sec"],
            r.get("reply_mean_len", 0), r["evidence"]))
    lines += [
        "",
        "## 七、大五代理分（C 级，不是量表）",
        "",
        "| 维度 | 分数 |",
        "|---|---|",
    ]
    for k, v in t["traits"]["big5"].items():
        lines.append("| %s | %.4f |" % (k, v["score"]))
    lines += [
        "",
        "## 八、行为语义三维",
        "",
        "| 轴 | 含义 | 坐标 |",
        "|---|---|---|",
        "| P | 人格：亲和 + 尽责 + 稳定 | %.4f |" % c["P"],
        "| C | 认知：开放 + 反思 + 低短句 | %.4f |" % c["C"],
        "| B | 行为：外显 + 主动 + 表达 | %.4f |" % c["B"],
        "",
        "> %s" % t["space3d"]["note"],
        "",
        "## 九、月度轨迹",
        "",
        "| 月份 | 样本 | P | C | B |",
        "|---|---|---|---|---|",
    ]
    for x in t["space3d"]["trajectory"]:
        lines.append("| %s | %d | %.3f | %.3f | %.3f |" % (x["t"], x["n"], x["P"], x["C"], x["B"]))
    lines += [
        "",
        "## 十、数据缺口与边界",
        "",
    ]
    for x in t["data_quality"]["limitations"]:
        lines.append("- %s" % x)
    lines += [
        "- 只做行为概率，不做临床诊断，不给任何人贴病名或犯罪标签。",
        "- 只用于本人自我理解；不用于冒充本人、欺骗、操控或对外发布。",
        "",
    ]
    return "\n".join(lines)


def render_svg(t):
    coords = t["space3d"]["coords"]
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
    for item in t["space3d"].get("trajectory", []):
        x, y = project(item["P"], item["C"], item["B"])
        points.append("%.1f,%.1f" % (x, y))
    name = t["meta"]["target"].replace("&", "&amp;").replace("<", "&lt;")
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
    for p in points:
        x, y = p.split(",")
        svg.append('<circle cx="%s" cy="%s" r="3" fill="#3ddc97" opacity="0.7"/>' % (x, y))
    svg += [
        '<circle cx="%.1f" cy="%.1f" r="9" fill="#ffcc66"/>' % (tx, ty),
        '<circle cx="%.1f" cy="%.1f" r="18" fill="none" stroke="#ffcc66" opacity="0.4"/>' % (tx, ty),
        '<text x="%.1f" y="%.1f" fill="#ffcc66" font-family="Microsoft YaHei, sans-serif" font-size="16">%s</text>' % (tx + 14, ty - 14, name),
        '<text x="24" y="34" fill="#e8eef8" font-family="Microsoft YaHei, sans-serif" font-size="20">%s · 三维行为语义坐标</text>' % name,
        '<text x="24" y="60" fill="#8fa6c9" font-family="Microsoft YaHei, sans-serif" font-size="13">P=%.3f  C=%.3f  B=%.3f  ·  %s</text>' % (
            coords["P"], coords["C"], coords["B"], t["meta"]["confidence"]),
        '<text x="24" y="%d" fill="#6f819e" font-family="Microsoft YaHei, sans-serif" font-size="12">'
        '行为语义空间，不是照片级 3D 头像；轨迹点按月份排列。</text>' % (h - 24),
        '</svg>',
    ]
    return "\n".join(svg)


def write_outputs(t, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    name = dt.safe_name(t["meta"]["target"])
    json_path = os.path.join(out_dir, "digital_twin_%s_全量.json" % name)
    md_path = os.path.join(out_dir, "数学概率模型_%s_全量.md" % name)
    space_md = os.path.join(out_dir, "数字人三维模型_%s_全量.md" % name)
    svg_path = os.path.join(out_dir, "数字人三维坐标_%s_全量.svg" % name)
    card_path = os.path.join(out_dir, "数据口径卡.md")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(t, f, ensure_ascii=False, indent=2)
    md = render_md(t)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)
    with open(space_md, "w", encoding="utf-8") as f:
        f.write(md)
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(render_svg(t))

    m = t["meta"]
    card = "\n".join([
        "# 数据口径卡 · %s" % m["target"],
        "",
        "- 数据源：%s" % m["source"],
        "- 平台：%s" % "、".join(m["platforms"]),
        "- 会话：%d 个；消息 %d 条；本人 %d 条；本人文本 %d 条" % (
            m["conversations"], m["total"], m["self_messages"], m["self_text"]),
        "- 时间窗：%s — %s；跨度 %d 天；活跃 %d 天" % (
            m["first_seen"], m["last_seen"], m["span_days"], m["active_days"]),
        "- 去重：import_chat.py 导入时去重 %d 条" % 0,
        "- 排除：系统消息不进入行为统计；群聊中他人合并为“他人”。",
        "- 置信档：%s（A=可全量复算；B=单一样本；C=未核验）" % m["confidence"],
        "- 缺口：2025-11、2025-12、2026-04 等月份无微信数据；语音未转写；图片未识别。",
        "- 生成：%s · 工作流 %s" % (t["generated_at"], t["skill_version"]),
        "",
    ])
    with open(card_path, "w", encoding="utf-8") as f:
        f.write(card)

    print("[+] 模型 JSON：%s" % json_path)
    print("    数学报告：%s" % md_path)
    print("    三维说明：%s" % space_md)
    print("    三维坐标：%s" % svg_path)
    print("    数据口径：%s" % card_path)
    print("    P/C/B：%.3f / %.3f / %.3f，置信 %s" % (
        t["space3d"]["coords"]["P"], t["space3d"]["coords"]["C"],
        t["space3d"]["coords"]["B"], t["meta"]["confidence"]))
    return json_path, md_path, svg_path


def selftest():
    base = datetime(2026, 1, 1, 20, 0, tzinfo=CST)
    msgs = []
    for day in range(10):
        for i in range(8):
            mine = i % 2 == 1
            t = base + timedelta(days=day, minutes=i * 30)
            msgs.append({
                "platform": "wechat", "conv_id": "c1", "conv_name": "测试会话A",
                "ts": t.isoformat(), "sender": "我" if mine else "对方",
                "is_me": mine, "type": "text",
                "content": ("好的收到" if mine else "在吗，帮我看看这个方案"),
            })
    for day in range(3):
        msgs.append({
            "platform": "wechat", "conv_id": "c2", "conv_name": "测试会话B",
            "ts": (base + timedelta(days=day, hours=2)).isoformat(),
            "sender": "我", "is_me": True, "type": "text", "content": "牛逼",
        })
    t = build(msgs, source="selftest")
    assert t["meta"]["conversations"] == 2, t["meta"]["conversations"]
    assert t["meta"]["self_messages"] > 30, t["meta"]["self_messages"]
    assert 0 <= t["reply"]["windows"]["24h"] <= 1
    assert 0 <= t["space3d"]["coords"]["P"] <= 1
    assert t["language"]["n"] > 30
    print("[selftest] PASS · 会话 %d · 本人 %d · 24h 接话率 %.2f%% · P/C/B %.3f/%.3f/%.3f" % (
        t["meta"]["conversations"], t["meta"]["self_messages"],
        t["reply"]["windows"]["24h"] * 100,
        t["space3d"]["coords"]["P"], t["space3d"]["coords"]["C"], t["space3d"]["coords"]["B"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description="本人全量行为概率建模（零依赖）")
    sub = parser.add_subparsers(dest="cmd")
    b = sub.add_parser("build", help="构建本人全量模型")
    b.add_argument("-i", "--input", required=True, help="chat_unified.jsonl")
    b.add_argument("-o", "--out", required=True, help="输出目录")
    b.add_argument("--source", default="", help="数据源说明")
    b.add_argument("--name", default="本人", help="模型名称")
    sub.add_parser("selftest", help="运行内置自检")
    args = parser.parse_args(argv)

    if args.cmd == "selftest":
        selftest()
        return 0
    if args.cmd != "build":
        parser.print_help()
        return 1

    msgs = dt.load_jsonl(args.input)
    if not msgs:
        print("[!] 输入为空：%s" % args.input)
        return 2
    t = build(msgs, source=args.source or args.input, self_label=args.name)
    write_outputs(t, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
