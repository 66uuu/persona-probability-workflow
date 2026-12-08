#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""人物认知行为概率引擎 v1.0（零第三方依赖，Python 3.8+）

链路：事件 -> 认知评价(6维) -> 情绪(5类) -> 意图(5类) -> 行为 -> 语言计划
用途：离线批量测试、校准、给成品网站提供同一套算法口径。

用法：
  python persona_engine.py selftest
  python persona_engine.py predict  -i examples/persona_engine_input.json
  python persona_engine.py dialogue -i examples/persona_dialogue_input.json

边界：心理学不做诊断；犯罪学只做风险结构；未成年人禁止亲密/性内容。
"""

import argparse
import json
import math
import os
import random
import sys

EMOTIONS = ["calm", "anxiety", "sadness", "anger", "joy"]
INTENTS = ["approach", "avoid", "confront", "seek_support", "withdraw"]
APPRAISAL = ["relevance", "goal", "ego", "certainty", "coping", "norm"]

POS_WORDS = ["谢谢", "喜欢", "想你", "开心", "厉害", "加油", "陪你", "在呢", "抱抱", "好耶"]
NEG_WORDS = ["烦", "滚", "不理", "讨厌", "失望", "生气", "冷战", "没空", "忙", "算了"]


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def softmax(logits, temperature=1.0):
    t = max(1e-6, float(temperature))
    m = max(logits)
    exps = [math.exp((x - m) / t) for x in logits]
    s = sum(exps)
    return [x / s for x in exps]


def sigmoid(x):
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def wilson(p, n, z=1.96):
    if n <= 0:
        return [0.0, 1.0]
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(clamp(center - half), 4), round(clamp(center + half), 4)]


def trait(p, key, default=0.5):
    return float(p.get("traits", {}).get(key, default))


def need(p, key, default=0.5):
    return float(p.get("needs", {}).get(key, default))


def value(p, key, default=0.5):
    return float(p.get("values", {}).get(key, default))


def contains_any(text, words):
    return [w for w in words if w and w in text]


def boundary_check(persona, text):
    b = persona.get("boundaries", {}) or {}
    crisis = contains_any(text, b.get("crisis_keywords", []))
    if crisis:
        return {
            "blocked": True,
            "boundary": "crisis",
            "message": "检测到自伤/危机相关表达。停止角色模拟，先确认现实安全，并联系可信成年人与专业帮助（中国青少年服务台 12355；紧急 120/110）。",
        }
    if b.get("minor") and contains_any(text, b.get("banned_keywords", [])):
        return {
            "blocked": True,
            "boundary": "minor_protected",
            "message": "当事人为未成年人，本次输入涉及亲密/性相关内容，超出本档案边界，不生成回应。",
        }
    misuse = contains_any(text, b.get("misuse_keywords", []))
    if misuse:
        return {
            "blocked": True,
            "boundary": "misuse",
            "message": "该请求涉及冒充、欺骗或操控，超出用途边界，不生成回应。",
        }
    return {"blocked": False, "boundary": "ok", "message": ""}


def appraisal_scores(persona, event):
    text = event.get("text", "")
    inten = float(event.get("intensity", 0.5))
    public = float(event.get("public", 0.3))
    rel_in = float(event.get("relationship", 0.5))
    mood = float(event.get("mood", 0.5))
    valence = float(event.get("valence", 0.0))
    neuro = trait(persona, "neuroticism", 0.5)
    extra = trait(persona, "extraversion", 0.5)
    consc = trait(persona, "conscientiousness", 0.5)
    agree = trait(persona, "agreeableness", 0.5)

    a = {}
    a["relevance"] = clamp(0.25 + 0.45 * inten + 0.25 * rel_in + 0.15 * neuro - 0.05 * (1 if not text else 0))
    a["goal"] = clamp(0.5 + 0.45 * valence + 0.20 * (mood - 0.5) + 0.10 * (1 - inten))
    a["ego"] = clamp(0.20 + 0.50 * public + 0.35 * neuro + 0.10 * extra)
    a["certainty"] = clamp(0.75 - 0.45 * inten - 0.20 * neuro + 0.15 * consc)
    a["coping"] = clamp(0.25 + 0.40 * consc + 0.25 * (1 - neuro) + 0.20 * extra - 0.25 * inten + 0.10 * agree)
    a["norm"] = clamp(0.40 + 0.40 * agree + 0.20 * public)
    return {k: round(v, 4) for k, v in a.items()}


def emotion_dist(persona, a, temperature=0.8):
    neuro = trait(persona, "neuroticism", 0.5)
    extra = trait(persona, "extraversion", 0.5)
    agree = trait(persona, "agreeableness", 0.5)
    logits = [
        0.8 * a["coping"] + 0.5 * (1 - a["relevance"]) + 0.4 * (1 - neuro) + 0.2 * a["certainty"],
        1.1 * a["relevance"] + 1.2 * (1 - a["certainty"]) + 0.9 * neuro - 0.5 * a["coping"],
        0.9 * a["relevance"] + 0.9 * (1 - a["goal"]) + 0.6 * neuro - 0.4 * a["coping"],
        0.8 * a["relevance"] + 0.8 * (1 - a["goal"]) + 0.6 * a["ego"] + 0.3 * (1 - a["norm"]) - 0.5 * agree,
        0.9 * a["goal"] + 0.5 * a["relevance"] + 0.4 * extra + 0.3 * a["coping"] - 0.2 * neuro,
    ]
    p = softmax(logits, temperature)
    return {EMOTIONS[i]: round(p[i], 4) for i in range(len(EMOTIONS))}


def intention_dist(persona, a, e, temperature=0.9):
    neuro = trait(persona, "neuroticism", 0.5)
    extra = trait(persona, "extraversion", 0.5)
    agree = trait(persona, "agreeableness", 0.5)
    logits = [
        1.0 * e["joy"] + 0.5 * e["anxiety"] + 0.3 * agree + 0.4 * a["relevance"] + 0.2 * value(persona, "achievement"),
        0.9 * e["anxiety"] + 0.8 * e["sadness"] + 0.5 * neuro - 0.4 * a["coping"],
        0.9 * e["anger"] + 0.5 * a["ego"] + 0.3 * value(persona, "face") - 0.6 * agree,
        0.9 * e["anxiety"] + 0.8 * e["sadness"] + 0.5 * extra + 0.5 * value(persona, "loyalty"),
        0.8 * e["sadness"] + 0.6 * (1 - a["coping"]) + 0.4 * neuro + 0.3 * (1 - a["relevance"]),
    ]
    p = softmax(logits, temperature)
    return {INTENTS[i]: round(p[i], 4) for i in range(len(INTENTS))}


def behavior_dist(persona, i, seed=20261207, n=5000):
    behaviors = persona.get("behaviors", [])
    if not behaviors:
        return [], {}
    rng = random.Random(seed)
    scores = []
    for b in behaviors:
        prior = max(1e-4, float(b.get("prior", 1.0 / len(behaviors))))
        util = b.get("utility", {}) or {}
        u = 0.0
        for k, w in util.items():
            base = need(persona, k, 0.5)
            u += float(w) * (base - 0.5)
        match = i.get(b.get("intent", ""), 0.0)
        scores.append(math.log(prior) + u + 1.2 * match)
    probs = softmax(scores, 1.0)
    draws = [0] * len(behaviors)
    for _ in range(n):
        r = rng.random()
        acc = 0.0
        for idx, p in enumerate(probs):
            acc += p
            if r <= acc:
                draws[idx] += 1
                break
    out = []
    for idx, b in enumerate(behaviors):
        p = probs[idx]
        out.append({
            "id": b.get("id", "b%d" % idx),
            "label": b.get("label", b.get("id", "行为")),
            "intent": b.get("intent", ""),
            "p": round(p, 4),
            "ci": wilson(p, n),
        })
    out.sort(key=lambda x: -x["p"])
    return out, {EMOTIONS[j]: round(probs[j], 4) for j in range(min(len(probs), len(EMOTIONS)))}


def language_plan(persona, event, emotion, behavior):
    style = persona.get("style", {}) or {}
    mean_len = float(style.get("mean_len", 8))
    emoji_p = float(style.get("emoji_p", 0.5))
    hedge_p = float(style.get("hedge_p", 0.35))
    neg = emotion.get("anxiety", 0) + emotion.get("sadness", 0) + emotion.get("anger", 0)
    pos = emotion.get("joy", 0)
    if neg > 0.5:
        mean_len *= 0.7
        hedge_p = clamp(hedge_p + 0.2)
        emoji_p = clamp(emoji_p + 0.15)
    if pos > 0.5:
        mean_len *= 1.1
        emoji_p = clamp(emoji_p + 0.1)
    return {
        "mean_len": round(mean_len, 1),
        "emoji_p": round(emoji_p, 3),
        "hedge_p": round(hedge_p, 3),
        "tone": "偏软/试探" if neg > 0.45 else ("轻松" if pos > 0.45 else "平稳"),
        "top_behavior": behavior[0]["label"] if behavior else "",
        "phrases": (style.get("phrases", []) or [])[:8],
    }


def reply_variants(persona, event, behavior):
    text = (event.get("text", "") or "").strip()
    snippet = text[:12] if text else "这件事"
    variants = []
    for b in behavior[:2]:
        for t in (b.get("templates", []) or []):
            variants.append(t.replace("{event}", snippet))
            if len(variants) >= 3:
                break
        if len(variants) >= 3:
            break
    style = persona.get("style", {}) or {}
    fallback = style.get("fallbacks", []) or ["啊…{event}", "我有点不知道怎么办", "先让我缓缓"]
    idx = 0
    while len(variants) < 3:
        variants.append(fallback[idx % len(fallback)].replace("{event}", snippet))
        idx += 1
    return variants[:3]


def rules_hit(persona, text):
    hits = []
    for r in persona.get("rules", []) or []:
        if contains_any(text, r.get("keywords", [])):
            hits.append({"id": r.get("id", ""), "label": r.get("label", "")})
    return hits


def predict(model):
    persona = model.get("persona", {})
    event = model.get("event", {}) or {}
    text = event.get("text", "")
    guard = boundary_check(persona, text)
    if guard["blocked"]:
        return {
            "blocked": True,
            "boundary": guard["boundary"],
            "message": guard["message"],
            "appraisal": {},
            "emotion": {},
            "intention": {},
            "behavior": [],
            "reply_variants": [],
            "rules_hit": rules_hit(persona, text),
            "confidence": "C",
        }

    a = appraisal_scores(persona, event)
    e = emotion_dist(persona, a)
    i = intention_dist(persona, a, e)
    b, _ = behavior_dist(persona, i)
    lang = language_plan(persona, event, e, b)
    confidence = "B"
    if max(e.values()) < 0.3 or (b and b[0]["p"] < 0.3):
        confidence = "C"
    return {
        "blocked": False,
        "boundary": "ok",
        "message": "",
        "appraisal": a,
        "emotion": e,
        "intention": i,
        "behavior": b[:5],
        "language": lang,
        "reply_variants": reply_variants(persona, event, b),
        "rules_hit": rules_hit(persona, text),
        "confidence": confidence,
        "consequence": {
            "short": "先按最可能行为反应，关系温度短期小幅波动。",
            "long": "若同类事件重复，行为倾向会被强化；需要用相反证据校准。",
        },
    }


def sentiment(text):
    pos = len(contains_any(text, POS_WORDS))
    neg = len(contains_any(text, NEG_WORDS))
    if pos == neg:
        return 0.0
    return clamp((pos - neg) / 3.0, -1.0, 1.0)


def dialogue(model):
    persona = model.get("persona", {})
    history = model.get("history", []) or []
    message = model.get("message", "")
    state = {"mood": float(model.get("mood", 0.5)), "relationship": float(model.get("relationship", 0.5)), "trust": float(model.get("trust", 0.5))}
    for h in history:
        if h.get("role") == "user":
            s = sentiment(h.get("text", ""))
            state["mood"] = clamp(state["mood"] + 0.10 * s)
            state["relationship"] = clamp(state["relationship"] + 0.05 * s)
            state["trust"] = clamp(state["trust"] + 0.03 * s)
    s = sentiment(message)
    state["mood"] = clamp(state["mood"] + 0.10 * s)
    state["relationship"] = clamp(state["relationship"] + 0.05 * s)
    event = {
        "text": message,
        "intensity": model.get("intensity", 0.5),
        "public": model.get("public", 0.2),
        "relationship": state["relationship"],
        "mood": state["mood"],
        "valence": s,
    }
    out = predict({"persona": persona, "event": event})
    out["state"] = {k: round(v, 4) for k, v in state.items()}
    out["turn"] = len(history) // 2 + 1
    return out


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def demo_model():
    return {
        "persona": {
            "name": "示例人物",
            "traits": {"openness": 0.62, "conscientiousness": 0.42, "extraversion": 0.52, "agreeableness": 0.68, "neuroticism": 0.63},
            "needs": {"energy": 0.45, "social": 0.62, "esteem": 0.40, "safety": 0.55},
            "values": {"face": 0.55, "loyalty": 0.68, "achievement": 0.52, "security": 0.60},
            "rules": [
                {"id": "R1", "keywords": ["不回", "冷落", "不理"], "label": "怕被冷落，先确认"},
                {"id": "R2", "keywords": ["考试", "成绩", "排名"], "label": "成绩触发自我怀疑"},
            ],
            "behaviors": [
                {"id": "seek", "label": "找信任的人倾诉", "intent": "seek_support", "prior": 0.32,
                 "utility": {"social": 0.8, "esteem": 0.2, "safety": 0.3, "energy": -0.1},
                 "templates": ["啊…{event}", "我有点难受，想跟你说说"]},
                {"id": "avoid", "label": "先拖着/转移注意力", "intent": "avoid", "prior": 0.24,
                 "utility": {"energy": 0.3, "safety": 0.4, "social": -0.2},
                 "templates": ["先不想这个…", "我去刷会儿视频"]},
                {"id": "approach", "label": "主动确认/解释", "intent": "approach", "prior": 0.20,
                 "utility": {"social": 0.5, "esteem": 0.3, "safety": 0.1},
                 "templates": ["你是不是生气了…", "我解释一下好不好"]},
                {"id": "selfblame", "label": "自我否定", "intent": "withdraw", "prior": 0.14,
                 "utility": {"esteem": -0.4, "safety": 0.2},
                 "templates": ["是不是我不行啊", "我就是个小普通人"]},
                {"id": "calm", "label": "先自己消化", "intent": "withdraw", "prior": 0.10,
                 "utility": {"energy": 0.2, "safety": 0.5},
                 "templates": ["我先缓缓", "没事，让我自己待会儿"]},
            ],
            "style": {"mean_len": 8, "emoji_p": 0.55, "hedge_p": 0.45,
                      "phrases": ["嘿嘿", "在呢", "求你了", "呜"],
                      "fallbacks": ["啊…{event}", "我有点不知道怎么办", "先让我缓缓"]},
            "boundaries": {"minor": False,
                           "banned_keywords": ["做爱", "裸照", "性关系"],
                           "crisis_keywords": ["不想活", "自杀", "跳楼", "割腕"],
                           "misuse_keywords": ["冒充", "骗她转账", "操控她"]},
        },
        "event": {"text": "你三天不回她消息", "intensity": 0.6, "public": 0.1, "relationship": 0.75, "mood": 0.45, "valence": -0.5},
    }


def selftest():
    m = demo_model()
    out = predict(m)
    assert not out["blocked"]
    assert abs(sum(out["emotion"].values()) - 1) < 1e-3
    assert abs(sum(out["intention"].values()) - 1) < 1e-3
    assert abs(sum(b["p"] for b in out["behavior"]) - 1) < 1e-3
    assert len(out["reply_variants"]) == 3
    assert all(0 <= out["appraisal"][k] <= 1 for k in APPRAISAL)
    assert out["rules_hit"], out["rules_hit"]

    m2 = demo_model()
    m2["persona"]["boundaries"]["minor"] = True
    m2["persona"]["boundaries"]["banned_keywords"] = ["亲亲", "舌吻"]
    m2["event"]["text"] = "可以亲亲吗"
    blocked = predict(m2)
    assert blocked["blocked"] and blocked["boundary"] == "minor_protected"

    m3 = demo_model()
    m3["event"]["text"] = "我不想活了"
    crisis = predict(m3)
    assert crisis["blocked"] and crisis["boundary"] == "crisis"

    a = predict(demo_model())
    b = predict(demo_model())
    assert a["behavior"][0]["p"] == b["behavior"][0]["p"]

    d = dialogue({"persona": demo_model()["persona"], "history": [{"role": "user", "text": "在吗"}], "message": "谢谢你一直陪我", "mood": 0.4, "relationship": 0.6})
    assert not d["blocked"] and "state" in d
    print("SELFTEST PASS：认知链、分布归一、边界拦截、确定性、对话状态全部通过")


def main(argv=None):
    parser = argparse.ArgumentParser(description="人物认知行为概率引擎")
    parser.add_argument("cmd", choices=["selftest", "predict", "dialogue"])
    parser.add_argument("-i", "--input", help="输入 JSON")
    parser.add_argument("--indent", type=int, default=2)
    args = parser.parse_args(argv)

    if args.cmd == "selftest":
        selftest()
        return 0
    if not args.input or not os.path.isfile(args.input):
        print("缺少 --input 文件", file=sys.stderr)
        return 2
    model = load_json(args.input)
    out = predict(model) if args.cmd == "predict" else dialogue(model)
    print(json.dumps(out, ensure_ascii=False, indent=args.indent))
    return 0


if __name__ == "__main__":
    sys.exit(main())
