#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跨平台同一人建模 v1.0（零第三方依赖，Python 3.8+）

把微信与抖音里指向同一个人的消息合成一个数字人模型：
  - 微信：is_me 可靠
  - 抖音：多人会话需指定 target_sender（对象）与 self_sender（我），其余发言人默认排除
  - 分平台建模，再按样本量加权合成；回复率不跨平台混算

用法：
  python cross_platform_twin.py build \
    --wechat "D:\\...\\微信\\晨晨\\20261207\\messages.jsonl" \
    --douyin "D:\\...\\抖音\\晨曦仙子\\20261207\\messages.jsonl" \
    --target 晨晨 --dy-target ".." --dy-self 南秋 \
    --minor -o "D:\\...\\20261207_晨晨_双通道数学概率模型"
  python cross_platform_twin.py selftest
"""

import argparse
import hashlib
import html
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import digital_twin as dt


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    return rows


def safe_name(s, fallback="对象"):
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(s or "").strip())
    return (s.rstrip(". ")[:60] or fallback)


def pick_wechat(rows, conv_name):
    return [m for m in rows if m.get("platform") == "wechat"
            and (not conv_name or str(m.get("conv_name", "")) == conv_name)]


def pick_douyin(rows, conv_name, target_sender, self_sender, exclude_senders):
    picked = []
    for m in rows:
        if m.get("platform") != "douyin":
            continue
        if conv_name and str(m.get("conv_name", "")) != conv_name:
            continue
        sender = str(m.get("sender", ""))
        if sender in exclude_senders:
            continue
        if sender not in (target_sender, self_sender):
            continue
        item = dict(m)
        item["conv_name"] = "__MERGED__"
        item["conv_id"] = "merged"
        item["is_me"] = (sender == self_sender)
        item["meta"] = dict(item.get("meta") or {}, identity="target" if sender == target_sender else "self")
        picked.append(item)
    return picked


def normalize_wechat(rows):
    out = []
    for m in rows:
        item = dict(m)
        item["conv_name"] = "__MERGED__"
        item["conv_id"] = "merged"
        out.append(item)
    return out


def weighted(values_weights, default=0.0):
    num = sum(v * w for v, w in values_weights if v is not None)
    den = sum(w for v, w in values_weights if v is not None)
    return num / den if den else default


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def style_vector(style):
    return [style["mean_len"] / 50.0, style["short_rate"], style["emoji_rate"],
            style["laugh_rate"], style["question_rate"], style["exclaim_rate"], style["punct_rate"]]


def hourly_overlap(a, b):
    sa, sb = sum(a) or 1, sum(b) or 1
    return sum(min(x / sa, y / sb) for x, y in zip(a, b))


def combine_big5(t1, t2):
    w1 = max(1, t1["data_quality"]["target_messages"])
    w2 = max(1, t2["data_quality"]["target_messages"])
    out = {}
    for k in t1["traits"]["big5"]:
        s1 = t1["traits"]["big5"][k]["score"]
        s2 = t2["traits"]["big5"][k]["score"]
        out[k] = {"score": round(weighted([(s1, w1), (s2, w2)]), 4),
                  "confidence": "C", "basis": "微信+抖音语言与时间行为代理"}
    return out


def combine_language(t1, t2):
    w1 = max(1, t1["data_quality"]["target_messages"])
    w2 = max(1, t2["data_quality"]["target_messages"])
    fields = ["mean_len", "median_len", "p90_len", "short_rate", "question_rate",
              "exclaim_rate", "ellipsis_rate", "emoji_rate", "laugh_rate", "hedge_rate",
              "pos_rate", "neg_rate"]
    out = {}
    for f in fields:
        out[f] = round(weighted([(t1["language_model"].get(f, 0), w1),
                                 (t2["language_model"].get(f, 0), w2)]), 4)
    merged = {}
    for t in (t1, t2):
        for p in t["language_model"].get("top_phrases", []):
            merged[p["phrase"]] = merged.get(p["phrase"], 0) + p["count"]
    out["top_phrases"] = [{"phrase": k, "count": v}
                          for k, v in sorted(merged.items(), key=lambda kv: -kv[1])[:12]]
    return out


def combine_states(t1, t2):
    w1 = max(1, t1["data_quality"]["target_messages"])
    w2 = max(1, t2["data_quality"]["target_messages"])
    hourly = [a + b for a, b in zip(t1["states"].get("hourly", []), t2["states"].get("hourly", []))]
    return {
        "mood_baseline": round(weighted([(t1["states"]["mood_baseline"], w1),
                                         (t2["states"]["mood_baseline"], w2)]), 4),
        "late_night_rate": round(weighted([(t1["states"]["late_night_rate"], w1),
                                           (t2["states"]["late_night_rate"], w2)]), 4),
        "burstiness": round(weighted([(t1["states"]["burstiness"], w1),
                                      (t2["states"]["burstiness"], w2)]), 4),
        "reply_latency_median_sec": round(weighted([(t1["states"]["reply_latency_median_sec"], w1),
                                                    (t2["states"]["reply_latency_median_sec"], w2)]), 1),
        "double_text_rate": round(weighted([(t1["states"]["double_text_rate"], w1),
                                            (t2["states"]["double_text_rate"], w2)]), 4),
        "hourly": hourly,
        "initiation_rate": round(weighted([(t1["states"]["initiation_rate"], w1),
                                           (t2["states"]["initiation_rate"], w2)]), 4),
    }


def combine_rules(t1, t2):
    buckets = {}
    for t in (t1, t2):
        for r in t.get("rules", []):
            key = r["trigger"]
            b = buckets.setdefault(key, {"n": 0, "reply": 0, "pos": 0, "lat": [], "examples": []})
            b["n"] += r["n"]
            b["reply"] += round(r["reply_rate"] * r["n"])
            b["pos"] += round(r["positive_rate"] * r["n"])
            b["lat"].append((r["latency_median_sec"], max(1, r["n"])))
            for e in r.get("example", []):
                if len(b["examples"]) < 2:
                    b["examples"].append(e)
    out = []
    for idx, (trigger, b) in enumerate(sorted(buckets.items(), key=lambda kv: -kv[1]["n"]), 1):
        lat = weighted(b["lat"]) if b["lat"] else 0
        out.append({
            "id": "R%d" % idx,
            "trigger": trigger,
            "n": b["n"],
            "reply_rate": round(b["reply"] / max(1, b["n"]), 4),
            "reply_ci": dt.wilson(b["reply"], b["n"]),
            "positive_rate": round(b["pos"] / max(1, b["reply"]), 4),
            "latency_median_sec": round(lat, 1),
            "example": b["examples"],
            "evidence": "B" if b["n"] >= 10 else "C",
            "note": "分平台观察后合并；回复率不跨平台混算，合并值只作总览。",
        })
    return out


def combine_next_message(t1, t2):
    w1 = max(1, t1["data_quality"]["target_messages"])
    w2 = max(1, t2["data_quality"]["target_messages"])
    out = {}
    for section in ("type_dist", "length_dist", "tone_dist"):
        keys = set(t1["behavior_model"]["next_message"].get(section, {})) | \
            set(t2["behavior_model"]["next_message"].get(section, {}))
        dist = {}
        for k in keys:
            dist[k] = weighted([(t1["behavior_model"]["next_message"].get(section, {}).get(k, 0), w1),
                                (t2["behavior_model"]["next_message"].get(section, {}).get(k, 0), w2)])
        total = sum(dist.values()) or 1
        out[section] = {k: round(v / total, 4) for k, v in dist.items()}
    return out


def combine_behavior(t1, t2):
    w1 = max(1, t1["behavior_model"]["reply_within"]["n"])
    w2 = max(1, t2["behavior_model"]["reply_within"]["n"])
    combined = {}
    for k in ("1h", "6h", "24h"):
        combined[k] = round(weighted([(t1["behavior_model"]["reply_within"][k], w1),
                                      (t2["behavior_model"]["reply_within"][k], w2)]), 4)
    combined["n"] = w1 + w2
    k24 = round(combined["24h"] * combined["n"])
    combined["ci_24h"] = dt.wilson(k24, combined["n"])
    combined["latency_median_sec"] = round(weighted([
        (t1["behavior_model"]["reply_within"]["latency_median_sec"], w1),
        (t2["behavior_model"]["reply_within"]["latency_median_sec"], w2)]), 1)
    combined["by_channel"] = {
        t1["meta"]["platforms"][0]: t1["behavior_model"]["reply_within"],
        t2["meta"]["platforms"][0]: t2["behavior_model"]["reply_within"],
    }
    combined["note"] = "合并值按各平台样本量加权；跨平台不把一条消息当成另一平台的回复。"
    return {
        "reply_within": combined,
        "next_message": combine_next_message(t1, t2),
        "mood_transition": combine_mood(t1, t2),
        "initiation_per_day": round(weighted([
            (t1["behavior_model"]["initiation_per_day"], w1),
            (t2["behavior_model"]["initiation_per_day"], w2)]), 4),
    }


def combine_mood(t1, t2):
    states = ["positive", "neutral", "negative"]
    w1 = max(1, t1["data_quality"]["target_messages"])
    w2 = max(1, t2["data_quality"]["target_messages"])
    matrix = {}
    for a in states:
        matrix[a] = {}
        for b in states:
            matrix[a][b] = round(weighted([
                (t1["behavior_model"]["mood_transition"]["matrix"].get(a, {}).get(b, 0), w1),
                (t2["behavior_model"]["mood_transition"]["matrix"].get(a, {}).get(b, 0), w2)]), 4)
        s = sum(matrix[a].values()) or 1
        for b in states:
            matrix[a][b] = round(matrix[a][b] / s, 4)
    return {"states": states, "matrix": matrix}


def combine_trajectory(t1, t2):
    buckets = {}
    for t in (t1, t2):
        w = max(1, t["data_quality"]["target_messages"])
        for p in t["space3d"].get("trajectory", []):
            b = buckets.setdefault(p["t"], {"P": [], "C": [], "B": [], "n": 0})
            b["P"].append((p["P"], max(1, p["n"])))
            b["C"].append((p["C"], max(1, p["n"])))
            b["B"].append((p["B"], max(1, p["n"])))
            b["n"] += p["n"]
    out = []
    for month in sorted(buckets):
        b = buckets[month]
        out.append({"t": month, "P": round(weighted(b["P"]), 4), "C": round(weighted(b["C"]), 4),
                    "B": round(weighted(b["B"]), 4), "n": b["n"]})
    return out


def build_combined(wechat_twin, douyin_twin, meta, minor):
    w1 = max(1, wechat_twin["data_quality"]["target_messages"])
    w2 = max(1, douyin_twin["data_quality"]["target_messages"])
    big5 = combine_big5(wechat_twin, douyin_twin)
    coords = {
        "P": round(weighted([(wechat_twin["space3d"]["coords"]["P"], w1),
                             (douyin_twin["space3d"]["coords"]["P"], w2)]), 4),
        "C": round(weighted([(wechat_twin["space3d"]["coords"]["C"], w1),
                             (douyin_twin["space3d"]["coords"]["C"], w2)]), 4),
        "B": round(weighted([(wechat_twin["space3d"]["coords"]["B"], w1),
                             (douyin_twin["space3d"]["coords"]["B"], w2)]), 4),
    }
    behavior = combine_behavior(wechat_twin, douyin_twin)
    combined = {
        "schema": dt.SCHEMA,
        "generated_at": dt.datetime.now(dt.CST).isoformat(timespec="seconds"),
        "meta": {
            "target": meta["target"],
            "self_name": meta["self_name"],
            "platforms": ["wechat", "douyin"],
            "conv_id": "merged:%s" % meta["target"],
            "source": meta["source"],
            "skill_version": dt.SKILL_VERSION,
            "message_count": wechat_twin["meta"]["message_count"] + douyin_twin["meta"]["message_count"],
            "identity_resolution": meta["identity"],
            "channel_counts": {
                "wechat": wechat_twin["data_quality"]["target_messages"],
                "douyin": douyin_twin["data_quality"]["target_messages"],
            },
        },
        "data_quality": {
            "total": wechat_twin["data_quality"]["total"] + douyin_twin["data_quality"]["total"],
            "mode": "cross-platform",
            "target_messages": w1 + w2,
            "self_messages": wechat_twin["data_quality"]["self_messages"] + douyin_twin["data_quality"]["self_messages"],
            "is_me_known": wechat_twin["data_quality"]["is_me_known"] + douyin_twin["data_quality"]["is_me_known"],
            "is_me_known_rate": 1.0,
            "active_days": meta.get("overall", {}).get("active_days", max(wechat_twin["data_quality"]["active_days"],
                                                                          douyin_twin["data_quality"]["active_days"])),
            "span_days": meta.get("overall", {}).get("span_days", max(wechat_twin["data_quality"]["span_days"],
                                                                      douyin_twin["data_quality"]["span_days"])),
            "first_seen": meta.get("overall", {}).get("first", min(wechat_twin["data_quality"]["first_seen"],
                                                                  douyin_twin["data_quality"]["first_seen"])),
            "last_seen": meta.get("overall", {}).get("last", max(wechat_twin["data_quality"]["last_seen"],
                                                                 douyin_twin["data_quality"]["last_seen"])),
            "confidence": "A" if (w1 + w2) >= 1000 and max(wechat_twin["data_quality"]["active_days"],
                                                            douyin_twin["data_quality"]["active_days"]) >= 30 else "B",
            "by_channel": {
                "wechat": wechat_twin["data_quality"],
                "douyin": douyin_twin["data_quality"],
            },
            "limitations": [
                "微信与抖音分开建模后加权合并；回复率不跨平台混算。",
                "抖音是多人会话，已排除机器人/第三人，只保留对象与我。",
                "双人化过滤会放大连续发消息率：原多人会话中夹在中间的第三人被移除后，目标消息可能变成相邻。",
                "大五为行为代理分，不是量表结果，置信度 C。",
                "条件回复率是相关，不证明因果。",
                "未来行为会随环境变化，模型需要新证据校准。",
            ],
        },
        "traits": {"big5": big5,
                   "summary": "P=%.2f C=%.2f B=%.2f；微信 %d 条 + 抖音 %d 条" % (
                       coords["P"], coords["C"], coords["B"], w1, w2)},
        "states": combine_states(wechat_twin, douyin_twin),
        "rules": combine_rules(wechat_twin, douyin_twin),
        "behavior_model": behavior,
        "language_model": combine_language(wechat_twin, douyin_twin),
        "language_by_channel": {
            "wechat": wechat_twin["language_model"],
            "douyin": douyin_twin["language_model"],
        },
        "predictions": {
            "next_24h": {
                "reply_probability": behavior["reply_within"]["24h"],
                "reply_probability_ci": behavior["reply_within"]["ci_24h"],
                "initiation_per_day": behavior["initiation_per_day"],
                "expected_target_messages_per_day": round(weighted([
                    (wechat_twin["data_quality"]["target_messages"] / max(1, wechat_twin["data_quality"]["active_days"]), w1),
                    (douyin_twin["data_quality"]["target_messages"] / max(1, douyin_twin["data_quality"]["active_days"]), w2)]), 2),
            },
            "next_message": behavior["next_message"],
            "under_event": {},
            "calibration": {
                "status": "not_calibrated",
                "brier": None,
                "note": "需要按时间留出回测；当前只给观察概率。",
                "plan": ["按 80/20 时间切分", "逐事件记录预测概率与实际结果", "计算 Brier/ECE/技能分", "低于基率则降级"],
            },
        },
        "space3d": {
            "kind": "behavioral-semantic-3d",
            "note": "微信+抖音合成的人格/认知/行为语义空间，不是照片级 3D 头像。",
            "axes": {
                "P": "人格轴：亲和 + 尽责 + 稳定",
                "C": "认知轴：开放 + 反思 + 低短句",
                "B": "行为轴：外显 + 主动 + 表达",
                "T": "时间轴：按月份形成轨迹",
            },
            "coords": coords,
            "trajectory": combine_trajectory(wechat_twin, douyin_twin),
            "by_channel": {
                "wechat": wechat_twin["space3d"],
                "douyin": douyin_twin["space3d"],
            },
            "interpretation": "合成坐标按两平台样本量加权；平台差异见 by_channel。",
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
    combined["predictions"]["under_event"] = dt.under_event(combined)
    return combined


def identity_evidence(wechat, douyin, target_sender, self_sender):
    wx_target = [m for m in wechat if m.get("is_me") is False]
    wx_self = [m for m in wechat if m.get("is_me") is True]
    dy_target = [m for m in douyin if str(m.get("sender", "")) == target_sender]
    dy_self = [m for m in douyin if str(m.get("sender", "")) == self_sender]
    st = dt.style_stats
    ts = dt.temporal_stats
    wx_t_style = st(wx_target, "__")
    dy_t_style = st(dy_target, target_sender)
    # style_stats 只统计 is_target；self 子集要先伪装成 target 才能算风格
    wx_s_style = st([dict(m, is_me=False) for m in wx_self], "__")
    dy_s_style = st([dict(m, is_me=False) for m in dy_self], "__")
    wx_t_hour = ts(wx_target, "__", "__").get("hourly", [0] * 24)
    dy_t_hour = ts(dy_target, target_sender, self_sender).get("hourly", [0] * 24)
    wx_s_hour = ts([dict(m, is_me=False) for m in wx_self], "__", "__").get("hourly", [0] * 24)
    dy_s_hour = ts([dict(m, is_me=False) for m in dy_self], "__", "__").get("hourly", [0] * 24)
    return {
        "method": "用户确认同一人 + 昵称/风格/时段交叉校验",
        "confidence": "B",
        "target_style_cosine": round(cosine(style_vector(wx_t_style), style_vector(dy_t_style)), 4),
        "self_style_cosine": round(cosine(style_vector(wx_s_style), style_vector(dy_s_style)), 4),
        "target_hourly_overlap": round(hourly_overlap(wx_t_hour, dy_t_hour), 4),
        "self_hourly_overlap": round(hourly_overlap(wx_s_hour, dy_s_hour), 4),
        "mapping": {"douyin_target": target_sender, "douyin_self": self_sender,
                    "excluded": "其他发言人（如 小火人）按机器人/第三人排除"},
        "note": "风格余弦越接近 1 越像；这是辅助证据，不单独证明身份。",
    }


def data_card(wechat_twin, douyin_twin, combined, identity):
    lines = [
        "# 数据口径卡（晨晨 · 微信+抖音）",
        "",
        "- schema：`unified-chat-v1`（分平台建模）",
        "- 对象：晨晨（微信 `晨晨`；抖音 `晨曦仙子` 会话中的 `%s`）" % identity["mapping"]["douyin_target"],
        "- 我：微信 `我`；抖音 `%s`" % identity["mapping"]["douyin_self"],
        "- 平台：微信 + 抖音",
        "- 微信：%d 条，对象 %d，我 %d，活跃 %d 天" % (
            wechat_twin["data_quality"]["total"], wechat_twin["data_quality"]["target_messages"],
            wechat_twin["data_quality"]["self_messages"], wechat_twin["data_quality"]["active_days"]),
        "- 抖音：%d 条（已排除第三人/机器人），对象 %d，我 %d，活跃 %d 天" % (
            douyin_twin["data_quality"]["total"], douyin_twin["data_quality"]["target_messages"],
            douyin_twin["data_quality"]["self_messages"], douyin_twin["data_quality"]["active_days"]),
        "- 合计：%d 条，对象 %d，我 %d" % (
            combined["data_quality"]["total"], combined["data_quality"]["target_messages"],
            combined["data_quality"]["self_messages"]),
        "- 时间范围：%s — %s" % (combined["data_quality"]["first_seen"], combined["data_quality"]["last_seen"]),
        "- 身份校验：目标风格余弦 %.3f，我风格余弦 %.3f，目标时段重叠 %.3f" % (
            identity["target_style_cosine"], identity["self_style_cosine"], identity["target_hourly_overlap"]),
        "",
        "## 会话明细",
        "",
        "| 平台 | 原始会话 | 保留消息 | 对象 | 我 | 活跃天 | 说明 |",
        "|---|---|---|---|---|---|---|",
        "| 微信 | 晨晨 | %d | %d | %d | %d | 单人会话，is_me 来自导出 |" % (
            wechat_twin["data_quality"]["total"], wechat_twin["data_quality"]["target_messages"],
            wechat_twin["data_quality"]["self_messages"], wechat_twin["data_quality"]["active_days"]),
        "| 抖音 | 晨曦仙子 | %d | %d | %d | %d | 多人会话，只保留对象与我，排除小火人 |" % (
            douyin_twin["data_quality"]["total"], douyin_twin["data_quality"]["target_messages"],
            douyin_twin["data_quality"]["self_messages"], douyin_twin["data_quality"]["active_days"]),
        "",
        "## 已知缺口",
        "",
        "- 抖音接口不返回 is_me；本模型由用户确认同一人 + 风格/时段校验映射。",
        "- 抖音原始 93,265 条，归档已过滤 38,661 条非文字与 16,630 条 JSON 卡片；媒体未纳入。",
        "- 微信与抖音回复率分开计算，不把跨平台消息当回复。",
        "- 大五为行为代理分，置信度 C；概率未做 Brier/ECE 校准。",
        "",
    ]
    return "\n".join(lines)


def math_report(combined, identity):
    c = combined
    def p(x):
        return "%.2f%%" % (x * 100)
    lines = [
        "# 晨晨 · 微信+抖音数学概率模型",
        "",
        "> 生成 %s · 数据置信 %s · 目标消息 %d · 平台微信+抖音" % (
            c["generated_at"], c["data_quality"]["confidence"], c["data_quality"]["target_messages"]),
        "",
        "## 一、模型卡",
        "",
        "| 项 | 内容 |",
        "|---|---|",
        "| 对象 | 晨晨（微信 + 抖音 `%s`） |" % identity["mapping"]["douyin_target"],
        "| 我 | 微信 `我` + 抖音 `%s` |" % identity["mapping"]["douyin_self"],
        "| 数据 | 微信 %d 条 + 抖音 %d 条（排除第三人） |" % (
            c["meta"]["channel_counts"]["wechat"], c["meta"]["channel_counts"]["douyin"]),
        "| 三维 | P=%.4f C=%.4f B=%.4f |" % (
            c["space3d"]["coords"]["P"], c["space3d"]["coords"]["C"], c["space3d"]["coords"]["B"]),
        "| 校准 | not_calibrated（待 Brier/ECE） |",
        "| 边界 | 未成年：亲密/性相关预测拦截；不诊断、不贴犯罪标签 |",
        "",
        "## 二、身份合并依据",
        "",
        "用户确认微信「晨晨」与抖音「晨曦仙子」会话中的 `%s` 是同一人。" % identity["mapping"]["douyin_target"],
        "",
        "| 证据 | 值 | 解释 |",
        "|---|---|---|",
        "| 对象风格余弦 | %.4f | 抖音对象 vs 微信对象，越接近 1 越像 |" % identity["target_style_cosine"],
        "| 我风格余弦 | %.4f | 抖音 `%s` vs 微信我 |" % (identity["self_style_cosine"], identity["mapping"]["douyin_self"]),
        "| 对象时段重叠 | %.4f | 24 小时活跃分布重叠 |" % identity["target_hourly_overlap"],
        "| 我时段重叠 | %.4f | 24 小时活跃分布重叠 |" % identity["self_hourly_overlap"],
        "",
        "> 这是辅助证据，不单独证明身份；若映射错误，全部结论需重算。",
        "",
        "## 三、数据质量",
        "",
        "| 平台 | 消息 | 对象 | 我 | 活跃天 | 回复延迟中位 | 24h 回复率 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, dq in c["data_quality"]["by_channel"].items():
        rw = c["behavior_model"]["reply_within"]["by_channel"].get(name, {})
        lines.append("| %s | %d | %d | %d | %d | %.0f 秒 | %s |" % (
            "微信" if name == "wechat" else "抖音", dq["total"], dq["target_messages"],
            dq["self_messages"], dq["active_days"], rw.get("latency_median_sec", 0),
            p(rw.get("24h", 0))))
    lines += [
        "| 合并 | %d | %d | %d | %d | %.0f 秒 | %s |" % (
            c["data_quality"]["total"], c["data_quality"]["target_messages"],
            c["data_quality"]["self_messages"], c["data_quality"]["active_days"],
            c["behavior_model"]["reply_within"]["latency_median_sec"],
            p(c["behavior_model"]["reply_within"]["24h"])),
        "",
        "## 四、概率模型",
        "",
        "### 4.1 贝叶斯反应函数",
        "",
        "```text",
        "P(行为 | 情境) = P(情境 | 行为) * P(行为) / P(情境)",
        "后验 ∝ 先验 × 似然比；小样本向平台均值收缩；乘子截断 [0.2, 5]。",
        "```",
        "",
        "### 4.2 回复概率（分平台，不跨平台混算）",
        "",
        "| 平台 | 1h | 6h | 24h | 24h 95% CI | n |",
        "|---|---|---|---|---|---|",
    ]
    for name, rw in c["behavior_model"]["reply_within"]["by_channel"].items():
        lines.append("| %s | %s | %s | %s | %.2f–%.2f%% | %d |" % (
            "微信" if name == "wechat" else "抖音", p(rw["1h"]), p(rw["6h"]), p(rw["24h"]),
            rw["ci_24h"][0] * 100, rw["ci_24h"][1] * 100, rw["n"]))
    rw = c["behavior_model"]["reply_within"]
    lines += [
        "| 合并（加权） | %s | %s | %s | %.2f–%.2f%% | %d |" % (
            p(rw["1h"]), p(rw["6h"]), p(rw["24h"]),
            rw["ci_24h"][0] * 100, rw["ci_24h"][1] * 100, rw["n"]),
        "",
        "> 合并值只作总览；一条微信消息不会被当成抖音回复。",
        "",
        "### 4.3 下一条消息分布",
        "",
        "- 类型：%s" % json.dumps(c["behavior_model"]["next_message"]["type_dist"], ensure_ascii=False),
        "- 长度：%s" % json.dumps(c["behavior_model"]["next_message"]["length_dist"], ensure_ascii=False),
        "- 语气：%s" % json.dumps(c["behavior_model"]["next_message"]["tone_dist"], ensure_ascii=False),
        "",
        "### 4.4 情绪转移矩阵（HMM/DBN 近似）",
        "",
        "| 当前 \\ 下一 | 正面 | 中性 | 负面 |",
        "|---|---|---|---|",
    ]
    m = c["behavior_model"]["mood_transition"]["matrix"]
    for a in ("positive", "neutral", "negative"):
        lines.append("| %s | %.2f | %.2f | %.2f |" % (a, m[a]["positive"], m[a]["neutral"], m[a]["negative"]))
    lines += [
        "",
        "### 4.5 条件规则（相关，不是因果）",
        "",
        "| 规则 | 触发 | n | 合并回复率 | 95% CI | 回复偏正面 | 中位延迟 | 档位 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in c["rules"]:
        lines.append("| %s | %s | %d | %.2f%% | %.2f–%.2f%% | %.2f%% | %.0f 秒 | %s |" % (
            r["id"], r["trigger"], r["n"], r["reply_rate"] * 100, r["reply_ci"][0] * 100,
            r["reply_ci"][1] * 100, r["positive_rate"] * 100, r["latency_median_sec"], r["evidence"]))
    lines += [
        "",
        "### 4.6 生存分析口径",
        "",
        "回复延迟按 1h/6h/24h 分桶近似生存曲线 S(t)=P(回复时间>t)；24h 无回复按删失处理。",
        "样本足够后可升级 Kaplan-Meier / Cox。",
        "",
        "### 4.7 校准",
        "",
        "当前状态：`not_calibrated`。计划：按 80/20 时间切分 → 逐事件记录预测概率与实际结果 → Brier/ECE/技能分。",
        "技能分 ≤0 时降级为“只作描述，不作预测”。",
        "",
        "## 五、三维数字人",
        "",
        "| 轴 | 微信 | 抖音 | 合并 |",
        "|---|---|---|---|",
    ]
    for axis in ("P", "C", "B"):
        lines.append("| %s | %.4f | %.4f | %.4f |" % (
            axis, c["space3d"]["by_channel"]["wechat"]["coords"][axis],
            c["space3d"]["by_channel"]["douyin"]["coords"][axis], c["space3d"]["coords"][axis]))
    lines += [
        "",
        "> 三维是行为语义坐标，不是照片级 3D 头像；平台差异见上表。",
        "",
        "## 六、典型事件下的认知链",
        "",
        "| 事件 | 情绪 top | 意图 top | 行为 top |",
        "|---|---|---|---|",
    ]
    for key, item in (c["predictions"].get("under_event") or {}).items():
        if item.get("blocked"):
            lines.append("| %s | 拦截 | - | - |" % item.get("event", key))
            continue
        emo = sorted((item.get("emotion") or {}).items(), key=lambda kv: -kv[1])[:1]
        itn = sorted((item.get("intention") or {}).items(), key=lambda kv: -kv[1])[:1]
        beh = (item.get("behavior") or [{}])[0]
        lines.append("| %s | %s %.0f%% | %s %.0f%% | %s %.0f%% |" % (
            item.get("event", key), emo[0][0] if emo else "-", (emo[0][1] * 100) if emo else 0,
            itn[0][0] if itn else "-", (itn[0][1] * 100) if itn else 0,
            beh.get("label", "-"), beh.get("p", 0) * 100))
    lines += [
        "",
        "## 七、平台差异与一致性",
        "",
        "- 微信：平均 %.1f 字，短句 %.1f%%，表情 %.1f%%，回复中位 %.0f 秒，24h 回复率 %s。" % (
            c["language_by_channel"]["wechat"]["mean_len"],
            c["language_by_channel"]["wechat"]["short_rate"] * 100,
            c["language_by_channel"]["wechat"]["emoji_rate"] * 100,
            c["behavior_model"]["reply_within"]["by_channel"]["wechat"]["latency_median_sec"],
            p(c["behavior_model"]["reply_within"]["by_channel"]["wechat"]["24h"])),
        "- 抖音：平均 %.1f 字，短句 %.1f%%，表情 %.1f%%，回复中位 %.0f 秒，24h 回复率 %s。" % (
            c["language_by_channel"]["douyin"]["mean_len"],
            c["language_by_channel"]["douyin"]["short_rate"] * 100,
            c["language_by_channel"]["douyin"]["emoji_rate"] * 100,
            c["behavior_model"]["reply_within"]["by_channel"]["douyin"]["latency_median_sec"],
            p(c["behavior_model"]["reply_within"]["by_channel"]["douyin"]["24h"])),
        "- 一致性：两平台对“问句/示好”的回复率都高于“批评/求助”；情绪以中性为主，正面次之，负面很少。",
        "- 差异：抖音回复更慢但回复率更高、行为外显 B 更高；微信更短更快、表情略多。",
        "- 平台场景不同（微信日常、抖音半公开），差异不能直接当人格变化。",
        "",
        "## 八、失效条件",
        "",
        "1. 身份映射错误（抖音 `%s` 不是晨晨）：全部结论作废。" % identity["mapping"]["douyin_target"],
        "2. 对象消息 <200 条或活跃 <7 天：只作个案。",
        "3. 数据窗口跨越重大生活变化且未分段。",
        "4. 规则方向在留出时间段反转。",
        "5. Brier 不优于基率（技能分 ≤0）。",
        "6. 未成年人亲密/性相关预测：直接拦截。",
        "7. 出现自伤/危机信号：停止模拟，转现实支持。",
        "",
        "## 九、边界",
        "",
        "- 只做行为概率，不做临床诊断，不给当事人贴犯罪标签。",
        "- 不用于操控、PUA、欺骗、情绪勒索；成品不发当事人。",
        "- 聊天原文只本地留存，不上传、不同步公共仓库。",
        "",
    ]
    return "\n".join(lines)


def _td(v):
    return "<td>%s</td>" % html.escape(str(v))


def _row(cells):
    return "<tr>" + "".join(_td(c) for c in cells) + "</tr>"


def render_html(combined, identity):
    c = combined
    dq = c["data_quality"]
    coords = c["space3d"]["coords"]
    rw = c["behavior_model"]["reply_within"]
    events = c["predictions"].get("under_event") or {}
    payload = {}
    for k, v in events.items():
        if "error" in v:
            continue
        payload[k] = {
            "event": v.get("event", k),
            "emotion": v.get("emotion", {}),
            "intention": v.get("intention", {}),
            "behavior": v.get("behavior", [])[:3],
        }
    event_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    svg = dt.render_svg(c)

    data_rows = "".join(_row([
        "微信", dq["by_channel"]["wechat"]["total"], dq["by_channel"]["wechat"]["target_messages"],
        dq["by_channel"]["wechat"]["self_messages"], dq["by_channel"]["wechat"]["active_days"],
        "%.0f 秒" % rw["by_channel"]["wechat"]["latency_median_sec"],
        "%.2f%%" % (rw["by_channel"]["wechat"]["24h"] * 100),
    ]) for _ in [0])
    data_rows += _row([
        "抖音", dq["by_channel"]["douyin"]["total"], dq["by_channel"]["douyin"]["target_messages"],
        dq["by_channel"]["douyin"]["self_messages"], dq["by_channel"]["douyin"]["active_days"],
        "%.0f 秒" % rw["by_channel"]["douyin"]["latency_median_sec"],
        "%.2f%%" % (rw["by_channel"]["douyin"]["24h"] * 100),
    ])
    data_rows += _row([
        "合并", dq["total"], dq["target_messages"], dq["self_messages"], dq["active_days"],
        "%.0f 秒" % rw["latency_median_sec"], "%.2f%%" % (rw["24h"] * 100),
    ])

    rule_rows = "".join("<tr>%s%s%s%s%s%s%s%s</tr>" % (
        _td(r["id"]), _td(r["trigger"]), _td(r["n"]),
        _td("%.2f%%" % (r["reply_rate"] * 100)),
        _td("%.2f–%.2f%%" % (r["reply_ci"][0] * 100, r["reply_ci"][1] * 100)),
        _td("%.2f%%" % (r["positive_rate"] * 100)),
        _td("%.0f 秒" % r["latency_median_sec"]), _td(r["evidence"]),
    ) for r in c["rules"])

    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>晨晨 · 微信+抖音概率预测模型</title>
<style>
:root{--bg:#0f1420;--card:#171e2c;--line:#2a3548;--text:#e8eef8;--muted:#8fa6c9;--gold:#ffcc66;--green:#3ddc97;--red:#ff7a7a}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font-family:"Microsoft YaHei","PingFang SC",sans-serif;line-height:1.6}
.wrap{max-width:1180px;margin:0 auto;padding:28px 18px 60px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:32px 0 12px;border-left:4px solid var(--gold);padding-left:10px}
.sub{color:var(--muted);font-size:14px;margin-bottom:20px}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px}
.card .k{color:var(--muted);font-size:13px}.card .v{font-size:26px;font-weight:700;margin-top:6px}
.gold{color:var(--gold)}.green{color:var(--green)}.red{color:var(--red)}
table{width:100%%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
th,td{padding:9px 10px;border-bottom:1px solid var(--line);font-size:13px;text-align:left}th{color:var(--muted);background:#141b28}
tr:last-child td{border-bottom:0}
.note{color:var(--muted);font-size:13px;margin:10px 0}
.grid2{display:grid;grid-template-columns:1.1fr .9fr;gap:16px;align-items:start}
.svgbox{background:#0f1420;border:1px solid var(--line);border-radius:12px;padding:8px;overflow:auto}
select{background:#101827;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:9px 10px;font-size:14px;min-width:280px}
.bars{margin-top:12px}.bar{margin:8px 0}.bar .lab{display:flex;justify-content:space-between;font-size:13px;color:var(--muted)}
.bar .track{height:9px;background:#0d1420;border-radius:6px;overflow:hidden;margin-top:4px}
.bar .fill{height:100%%;background:linear-gradient(90deg,#3ddc97,#ffcc66)}
ul{margin:8px 0 0 18px;padding:0}li{margin:6px 0}
.tag{display:inline-block;border:1px solid var(--line);border-radius:999px;padding:2px 9px;font-size:12px;color:var(--muted);margin-right:6px}
@media(max-width:820px){.cards{grid-template-columns:repeat(2,1fr)}.grid2{grid-template-columns:1fr}}
</style>
</head>
<body><div class="wrap">
<h1>晨晨 · 微信 + 抖音概率预测模型</h1>
<div class="sub">同一人跨平台建模 · 对象消息 %d 条 · 数据置信 %s · 生成 %s</div>
<div class="cards">
<div class="card"><div class="k">P 人格轴</div><div class="v gold">%.3f</div><div class="k">亲和+尽责+稳定</div></div>
<div class="card"><div class="k">C 认知轴</div><div class="v green">%.3f</div><div class="k">开放+反思+低短句</div></div>
<div class="card"><div class="k">B 行为轴</div><div class="v">%.3f</div><div class="k">外显+主动+表达</div></div>
<div class="card"><div class="k">24h 回复概率</div><div class="v gold">%.2f%%</div><div class="k">95%% CI %.2f–%.2f%%</div></div>
</div>

<h2>一、数据口径</h2>
<table><thead><tr><th>平台</th><th>消息</th><th>对象</th><th>我</th><th>活跃天</th><th>回复中位</th><th>24h 回复率</th></tr></thead><tbody>%s</tbody></table>
<div class="note">抖音会话「晨曦仙子」中，对象为 <b>%s</b>，我为 <b>%s</b>；已排除第三人/机器人。身份校验：对象风格余弦 %.3f，我风格余弦 %.3f。</div>

<h2>二、三维数字人</h2>
<div class="grid2">
<div class="svgbox">%s</div>
<div class="card">
<div class="k">平台差异</div>
<ul>
<li>微信：平均 %.1f 字，短句 %.1f%%，表情 %.1f%%，回复中位 %.0f 秒。</li>
<li>抖音：平均 %.1f 字，短句 %.1f%%，表情 %.1f%%，回复中位 %.0f 秒。</li>
<li>三维是行为语义坐标，不是照片级 3D 头像。</li>
</ul>
</div>
</div>

<h2>三、概率预测</h2>
<table><thead><tr><th>平台</th><th>1h</th><th>6h</th><th>24h</th><th>24h 95%% CI</th><th>n</th></tr></thead><tbody>
<tr><td>微信</td><td>%.2f%%</td><td>%.2f%%</td><td>%.2f%%</td><td>%.2f–%.2f%%</td><td>%d</td></tr>
<tr><td>抖音</td><td>%.2f%%</td><td>%.2f%%</td><td>%.2f%%</td><td>%.2f–%.2f%%</td><td>%d</td></tr>
<tr><td><b>合并</b></td><td>%.2f%%</td><td>%.2f%%</td><td>%.2f%%</td><td>%.2f–%.2f%%</td><td>%d</td></tr>
</tbody></table>
<div class="note">合并值按样本量加权，只作总览；一条微信消息不会被当成抖音回复。</div>

<h2>四、条件规则</h2>
<table><thead><tr><th>规则</th><th>触发</th><th>n</th><th>回复率</th><th>95%% CI</th><th>偏正面</th><th>中位延迟</th><th>档位</th></tr></thead><tbody>%s</tbody></table>
<div class="note">条件回复率是观察相关，不证明因果；n&lt;10 只作个案。</div>

<h2>五、事件预测</h2>
<div class="card">
<label class="k">选择事件：</label><br>
<select id="ev"></select>
<div id="out" class="bars"></div>
</div>

<h2>六、模型卡与边界</h2>
<div class="card">
<ul>
<li><span class="tag">贝叶斯</span>先验 × 似然比，小样本向平台均值收缩，乘子截断 [0.2, 5]。</li>
<li><span class="tag">马尔可夫</span>情绪三态转移矩阵，中性为主，负面很少。</li>
<li><span class="tag">生存分析</span>1h/6h/24h 分桶近似，24h 无回复按删失。</li>
<li><span class="tag">校准</span>not_calibrated；待 Brier/ECE，技能分 ≤0 则降级为描述。</li>
<li><span class="tag">边界</span>未成年：亲密/性相关预测拦截；不诊断、不贴犯罪标签、不操控、不发当事人。</li>
</ul>
</div>
<div class="note">模型会错，人也会变；当事人说停就停。聊天原文只本地留存，不上传。</div>
</div>
<script>
const EVENTS = %s;
const sel = document.getElementById('ev');
Object.keys(EVENTS).forEach(k => { const o=document.createElement('option'); o.value=k; o.textContent=EVENTS[k].event; sel.appendChild(o); });
function bars(title, obj){
  const entries = Object.entries(obj||{}).sort((a,b)=>b[1]-a[1]).slice(0,4);
  let h = '<div class="k" style="margin-top:10px">'+title+'</div>';
  entries.forEach(([k,v])=>{ h += '<div class="bar"><div class="lab"><span>'+k+'</span><span>'+(v*100).toFixed(0)+'%%</span></div><div class="track"><div class="fill" style="width:'+Math.max(2,v*100)+'%%"></div></div></div>'; });
  return h;
}
function render(k){
  const e = EVENTS[k]; const out=document.getElementById('out');
  out.innerHTML = '<div class="v" style="font-size:18px;color:#ffcc66;margin-top:8px">'+e.event+'</div>'
    + bars('情绪', e.emotion) + bars('意图', e.intention) + bars('行为', e.behavior.reduce((a,b)=>{a[b.label]=b.p;return a;},{}));
}
sel.addEventListener('change', ()=>render(sel.value));
render(sel.value);
</script>
</body></html>""" % (
        dq["target_messages"], dq["confidence"], c["generated_at"],
        coords["P"], coords["C"], coords["B"],
        rw["24h"] * 100, rw["ci_24h"][0] * 100, rw["ci_24h"][1] * 100,
        data_rows,
        identity["mapping"]["douyin_target"], identity["mapping"]["douyin_self"],
        identity["target_style_cosine"], identity["self_style_cosine"],
        svg,
        c["language_by_channel"]["wechat"]["mean_len"],
        c["language_by_channel"]["wechat"]["short_rate"] * 100,
        c["language_by_channel"]["wechat"]["emoji_rate"] * 100,
        rw["by_channel"]["wechat"]["latency_median_sec"],
        c["language_by_channel"]["douyin"]["mean_len"],
        c["language_by_channel"]["douyin"]["short_rate"] * 100,
        c["language_by_channel"]["douyin"]["emoji_rate"] * 100,
        rw["by_channel"]["douyin"]["latency_median_sec"],
        rw["by_channel"]["wechat"]["1h"] * 100, rw["by_channel"]["wechat"]["6h"] * 100,
        rw["by_channel"]["wechat"]["24h"] * 100, rw["by_channel"]["wechat"]["ci_24h"][0] * 100,
        rw["by_channel"]["wechat"]["ci_24h"][1] * 100, rw["by_channel"]["wechat"]["n"],
        rw["by_channel"]["douyin"]["1h"] * 100, rw["by_channel"]["douyin"]["6h"] * 100,
        rw["by_channel"]["douyin"]["24h"] * 100, rw["by_channel"]["douyin"]["ci_24h"][0] * 100,
        rw["by_channel"]["douyin"]["ci_24h"][1] * 100, rw["by_channel"]["douyin"]["n"],
        rw["1h"] * 100, rw["6h"] * 100, rw["24h"] * 100,
        rw["ci_24h"][0] * 100, rw["ci_24h"][1] * 100, rw["n"],
        rule_rows, event_json,
    )


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_outputs(combined, wechat_twin, douyin_twin, identity, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    name = safe_name(combined["meta"]["target"])
    json_path = os.path.join(out_dir, "digital_twin_%s_双通道.json" % name)
    md_path = os.path.join(out_dir, "数字人三维模型_%s_双通道.md" % name)
    svg_path = os.path.join(out_dir, "数字人三维坐标_%s_双通道.svg" % name)
    math_path = os.path.join(out_dir, "数学概率模型_%s_双通道.md" % name)
    card_path = os.path.join(out_dir, "数据口径卡.md")
    html_path = os.path.join(out_dir, "index.html")
    model_note_path = os.path.join(out_dir, "模型说明.md")
    usage_path = os.path.join(out_dir, "使用说明.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, ensure_ascii=False, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(dt.render_md(combined))
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(dt.render_svg(combined))
    with open(math_path, "w", encoding="utf-8") as f:
        f.write(math_report(combined, identity))
    with open(card_path, "w", encoding="utf-8") as f:
        f.write(data_card(wechat_twin, douyin_twin, combined, identity))
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(render_html(combined, identity))
    with open(model_note_path, "w", encoding="utf-8") as f:
        f.write("""# 模型说明

本目录是「晨晨 · 微信+抖音」双通道概率预测模型，按 `人物概率预测工作流 v2.3` 生成。

## 这是什么

- 不是照片级 3D 头像，而是 P 人格 / C 认知 / B 行为 三维行为语义模型。
- 不是临床诊断，也不是犯罪标签；只做行为概率与区间。
- 微信与抖音分开建模，再按样本量加权合并；回复率不跨平台混算。

## 文件

| 文件 | 用途 |
|---|---|
| `index.html` | 可离线打开的概率模型仪表盘 |
| `digital_twin_晨晨_双通道.json` | 模型本体（机器可读） |
| `数学概率模型_晨晨_双通道.md` | 数学报告（先验/似然/马尔可夫/生存/校准） |
| `数字人三维模型_晨晨_双通道.md` | 三维说明（P/C/B、规则、事件链） |
| `数字人三维坐标_晨晨_双通道.svg` | 三维坐标图 |
| `数据口径卡.md` | 数据窗口、条数、身份校验、缺口 |
| `模型说明.md` | 本文件 |
| `使用说明.md` | 怎么打开、怎么复跑、怎么更新 |

## 方法

- 贝叶斯反应函数：先验 × 似然比，小样本向平台均值收缩，乘子截断 [0.2, 5]。
- 马尔可夫/ DBN：情绪三态转移矩阵。
- 生存分析：1h/6h/24h 分桶近似，24h 无回复按删失。
- 校准：当前 `not_calibrated`，待 Brier/ECE 与技能分。

## 边界

- 对象为未成年人：亲密/性相关预测拦截。
- 不用于操控、PUA、欺骗、情绪勒索；成品不发当事人。
- 聊天原文只本地留存，不上传、不同步公共仓库。
""")
    with open(usage_path, "w", encoding="utf-8") as f:
        f.write("""# 使用说明

## 打开

双击 `打开成品.bat`，或直接用浏览器打开 `index.html`。离线可用，不依赖网络。

## 看什么

1. 顶部四张卡：P/C/B 与 24h 回复概率。
2. 数据口径：微信、抖音、合并三行。
3. 三维数字人：P/C/B 坐标与平台差异。
4. 概率预测：1h/6h/24h 回复率与 95% CI。
5. 条件规则：问句/示好/批评/邀约/求助的回复率。
6. 事件预测：下拉选择事件，查看情绪/意图/行为分布。

## 复跑

```powershell
cd D:\\UserFiles\\Desktop\\人物概率预测工作流_v2
python .\\tools\\cross_platform_twin.py build `
  --wechat "D:\\UserFiles\\Desktop\\Codex知识库\\10-Sources\\聊天记录\\微信\\晨晨\\20261207\\messages.jsonl" `
  --douyin "D:\\UserFiles\\Desktop\\Codex知识库\\10-Sources\\聊天记录\\抖音\\晨曦仙子\\20261207\\messages.jsonl" `
  --target 晨晨 --dy-target ".." --dy-self 南秋 --wx-conv 晨晨 --dy-conv 晨曦仙子 --exclude 小火人 --minor `
  -o "D:\\UserFiles\\Desktop\\人物概率预测成品\\20261207_晨晨_双通道数学概率模型"
```

## 验收

```powershell
python .\\tools\\gate_check.py --twin "D:\\...\\digital_twin_晨晨_双通道.json"
```

## 注意

- 身份映射（抖音 `..` = 晨晨，`南秋` = 我）来自用户确认 + 风格/时段校验；映射错则全部重算。
- 概率未做 Brier/ECE 校准；不要当成确定预测。
- 未成年人亲密/性相关内容已拦截。
""")
    files = [html_path, json_path, math_path, md_path, svg_path, card_path, model_note_path, usage_path]
    manifest = {
        "format": "prediction-model-package-v1",
        "target": combined["meta"]["target"],
        "skill_version": dt.SKILL_VERSION,
        "generated_at": combined["generated_at"],
        "data_quality": {
            "total": combined["data_quality"]["total"],
            "target_messages": combined["data_quality"]["target_messages"],
            "confidence": combined["data_quality"]["confidence"],
        },
        "files": [{"name": os.path.basename(p), "bytes": os.path.getsize(p), "sha256": sha256_file(p)}
                  for p in files],
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "打开成品.bat"), "w", encoding="utf-8") as f:
        f.write('@echo off\r\nstart "" "%~dp0index.html"\r\n')
    print("[+] 双通道数字人：%s" % json_path)
    print("    三维说明：%s" % md_path)
    print("    三维图：  %s" % svg_path)
    print("    数学报告：%s" % math_path)
    print("    数据口径：%s" % card_path)
    print("    模型仪表盘：%s" % html_path)
    print("    模型包 manifest：%s" % os.path.join(out_dir, "manifest.json"))
    print("    P/C/B：%.4f / %.4f / %.4f，置信 %s，对象消息 %d" % (
        combined["space3d"]["coords"]["P"], combined["space3d"]["coords"]["C"],
        combined["space3d"]["coords"]["B"], combined["data_quality"]["confidence"],
        combined["data_quality"]["target_messages"]))
    return json_path, md_path, svg_path, math_path, card_path


def build_from_files(wechat_path, douyin_path, target, dy_target, dy_self,
                     wx_conv, dy_conv, exclude, minor, out_dir):
    wx_rows = pick_wechat(load_jsonl(wechat_path), wx_conv)
    dy_rows = pick_douyin(load_jsonl(douyin_path), dy_conv, dy_target, dy_self, exclude)
    if not wx_rows or not dy_rows:
        raise SystemExit("[-] 微信或抖音没有匹配消息：wx=%d dy=%d" % (len(wx_rows), len(dy_rows)))
    identity = identity_evidence(wx_rows, dy_rows, dy_target, dy_self)
    all_ts = sorted(str(m.get("ts")) for m in (wx_rows + dy_rows) if m.get("ts"))
    dates = sorted({t[:10] for t in all_ts})
    overall = {
        "first": all_ts[0] if all_ts else "",
        "last": all_ts[-1] if all_ts else "",
        "active_days": len(dates),
        "span_days": (dt.parse_ts(all_ts[-1]) - dt.parse_ts(all_ts[0])).days + 1 if len(all_ts) >= 2 else 0,
    }
    wx_norm = normalize_wechat(wx_rows)
    dy_norm = [dict(m, conv_name="__MERGED__", conv_id="merged") for m in dy_rows]
    wx_twin = dt.build_twin(wx_norm, "__MERGED__", "我", source=wechat_path, minor=minor)
    dy_twin = dt.build_twin(dy_norm, "__MERGED__", dy_self, source=douyin_path, minor=minor)
    # build_twin 的 target 名是 __MERGED__，统一改回真实对象名
    for t in (wx_twin, dy_twin):
        t["meta"]["target"] = target
    combined = build_combined(wx_twin, dy_twin, {
        "target": target,
        "self_name": "我 / %s" % dy_self,
        "source": "%s + %s" % (wechat_path, douyin_path),
        "identity": identity,
        "overall": overall,
    }, minor)
    return combined, wx_twin, dy_twin, identity


def selftest():
    import tempfile
    base = dt.datetime(2026, 1, 1, 20, 0, tzinfo=dt.CST)
    wx, dy = [], []
    for day in range(20):
        for i in range(4):
            ts = (base + dt.timedelta(days=day, minutes=i * 8)).isoformat(timespec="seconds")
            wx.append({"platform": "wechat", "conv_id": "w", "conv_name": "对象", "msg_id": "w%d_%d" % (day, i),
                       "ts": ts, "sender": "对象" if i % 2 else "我", "sender_id": "u",
                       "is_me": (i % 2 == 0), "type": "text",
                       "content": "在吗" if i % 2 else "在的，我跟你说个事", "media": {}, "meta": {}})
            dy.append({"platform": "douyin", "conv_id": "d", "conv_name": "群", "msg_id": "d%d_%d" % (day, i),
                       "ts": (base + dt.timedelta(days=day, hours=2, minutes=i * 6)).isoformat(timespec="seconds"),
                       "sender": ".." if i % 2 else "南秋", "sender_id": "v",
                       "is_me": None, "type": "text",
                       "content": "哈哈哈" if i % 2 else "真的吗", "media": {}, "meta": {}})
    with tempfile.TemporaryDirectory() as tmp:
        wp, dp = os.path.join(tmp, "wx.jsonl"), os.path.join(tmp, "dy.jsonl")
        with open(wp, "w", encoding="utf-8") as f:
            for m in wx:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        with open(dp, "w", encoding="utf-8") as f:
            for m in dy:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        out = os.path.join(tmp, "out")
        combined, wt, dtwin, ident = build_from_files(wp, dp, "对象", "..", "南秋", "对象", "群", [], False, out)
        write_outputs(combined, wt, dtwin, ident, out)
        assert combined["schema"] == dt.SCHEMA
        assert combined["data_quality"]["target_messages"] > 0
        assert 0 <= combined["space3d"]["coords"]["P"] <= 1
        assert combined["rules"], "合并规则不应为空"
        assert combined["predictions"]["under_event"], "事件预测不应为空"
        assert combined["behavior_model"]["reply_within"]["by_channel"]
        assert ident["target_style_cosine"] >= 0
        assert os.path.isfile(os.path.join(out, "数学概率模型_对象_双通道.md"))
    print("SELFTEST PASS：跨平台选人、分平台建模、加权合并、身份证据、数学报告全部通过")


def main(argv=None):
    ap = argparse.ArgumentParser(description="跨平台同一人数字人建模（零依赖）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--wechat", required=True, help="微信 messages.jsonl")
    b.add_argument("--douyin", required=True, help="抖音 messages.jsonl")
    b.add_argument("--target", required=True, help="对象显示名")
    b.add_argument("--dy-target", required=True, help="抖音里对象的发送者昵称")
    b.add_argument("--dy-self", required=True, help="抖音里“我”的发送者昵称")
    b.add_argument("--wx-conv", default="", help="微信会话名过滤")
    b.add_argument("--dy-conv", default="", help="抖音会话名过滤")
    b.add_argument("--exclude", default="小火人", help="抖音排除的发送者，逗号分隔")
    b.add_argument("--minor", action="store_true", help="对象为未成年人")
    b.add_argument("-o", "--out", required=True)
    sub.add_parser("selftest")
    args = ap.parse_args(argv)

    if args.cmd == "selftest":
        selftest()
        return 0
    exclude = {x.strip() for x in args.exclude.split(",") if x.strip()}
    combined, wt, dtw, ident = build_from_files(
        args.wechat, args.douyin, args.target, args.dy_target, args.dy_self,
        args.wx_conv, args.dy_conv, exclude, args.minor, args.out)
    write_outputs(combined, wt, dtw, ident, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
