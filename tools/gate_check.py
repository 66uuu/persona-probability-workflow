#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""技能包验收检查：成品、文档、AC 表。
零第三方依赖，Python 3.8+。
"""

import argparse
import glob
import json
import os
import re
import sys
import tempfile
from datetime import datetime

SECRET_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)\bapi[_-]?key\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{8,}"),
    re.compile(r"(?i)\bpassword\s*[:=]\s*['\"]?\S{4,}"),
    re.compile(r"(?i)\bcookie\s*[:=]\s*['\"]?\S{8,}"),
]
TEXT_EXT = {".html", ".css", ".js", ".json", ".md", ".txt", ".bat", ".py"}
PLACEHOLDERS = ["（未填写）", "TODO", "TBD", "占位", "示例值"]
AC_COLUMNS = ["用例", "验收标准", "判据类型", "阈值", "证据位置", "结果"]
AC_RESULTS = {"PASS", "CONCERNS", "FAIL", "待检"}

VALID_PLATFORMS = {"wechat", "douyin"}
VALID_TYPES = {"text", "image", "voice", "video", "emoji", "location", "contact", "system", "other"}
DATA_FIELDS = {"platform", "conv_id", "conv_name", "msg_id", "ts", "sender",
               "sender_id", "is_me", "type", "content", "media", "meta"}
TWIN_FIELDS = {"schema", "meta", "data_quality", "traits", "states", "rules",
               "behavior_model", "language_model", "predictions", "space3d", "boundaries"}


def add(results, level, code, message):
    results.append({"level": level, "code": code, "message": message})


def scan_secrets(root):
    hits = []
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            path = os.path.join(dirpath, name)
            ext = os.path.splitext(name)[1].lower()
            if ext not in TEXT_EXT:
                continue
            try:
                if os.path.getsize(path) > 5 * 1024 * 1024:
                    continue
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
            except OSError:
                continue
            for pattern in SECRET_PATTERNS:
                if pattern.search(text):
                    hits.append(os.path.relpath(path, root))
                    break
    return sorted(set(hits))


def check_product(root):
    results = []
    if not os.path.isdir(root):
        add(results, "FAIL", "P0", "成品目录不存在：%s" % root)
        return results

    required = ["index.html", "styles.css"]
    for name in required:
        if not os.path.isfile(os.path.join(root, name)):
            add(results, "FAIL", "P1", "缺少必需文件：%s" % name)
        else:
            add(results, "PASS", "P1", "存在：%s" % name)

    js_files = glob.glob(os.path.join(root, "app_*.js")) + glob.glob(os.path.join(root, "data_*.js"))
    if js_files:
        add(results, "PASS", "P2", "脚本文件 %d 个" % len(js_files))
    else:
        add(results, "FAIL", "P2", "缺少 app_*.js / data_*.js")

    model_docs = glob.glob(os.path.join(root, "模型说明*.md"))
    guide_docs = glob.glob(os.path.join(root, "使用说明*.md"))
    if model_docs:
        add(results, "PASS", "P3", "存在模型说明")
    else:
        add(results, "CONCERNS", "P3", "缺少模型说明.md")
    if guide_docs:
        add(results, "PASS", "P4", "存在使用说明")
    else:
        add(results, "CONCERNS", "P4", "缺少使用说明.md")

    manifest = os.path.join(root, "manifest.json")
    if os.path.isfile(manifest):
        try:
            with open(manifest, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not data.get("files"):
                add(results, "CONCERNS", "P5", "manifest.json 没有 files 列表")
            else:
                add(results, "PASS", "P5", "manifest.json 有效（%d 文件）" % len(data["files"]))
        except (OSError, ValueError) as exc:
            add(results, "FAIL", "P5", "manifest.json 无法解析：%s" % exc)
    else:
        add(results, "CONCERNS", "P5", "缺少 manifest.json")

    hits = scan_secrets(root)
    if hits:
        add(results, "FAIL", "P6", "疑似敏感信息：%s" % ", ".join(hits))
    else:
        add(results, "PASS", "P6", "未发现密钥/密码/Cookie 特征")

    check_artifacts(results, root)

    if not any(r["level"] == "FAIL" for r in results):
        add(results, "PASS", "P0", "成品结构检查通过")
    return results


def check_artifacts(results, root):
    """v2.1：人物全档案与完整蒸馏提示词是强制交付物。"""
    specs = [
        ("P7", "人物全档案", "人物全档案*.md", 3000,
         ["生平", "性格", "价值观", "语言", "关系", "反例", "未来", "婚姻", "边界"]),
        ("P8", "蒸馏提示词", "蒸馏提示词*.md", 2500,
         ["身份", "人格", "语言", "场景", "示例对话", "禁止", "边界"]),
    ]
    for code, label, pattern, min_len, keywords in specs:
        paths = glob.glob(os.path.join(root, pattern))
        if not paths:
            add(results, "FAIL", code, "缺少%s：%s" % (label, pattern))
            continue
        path = sorted(paths)[0]
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        except OSError as exc:
            add(results, "FAIL", code, "%s无法读取：%s" % (label, exc))
            continue
        if len(text) < min_len:
            add(results, "CONCERNS", code, "%s过短（%d 字，建议 ≥%d）" % (label, len(text), min_len))
        else:
            add(results, "PASS", code, "%s %d 字" % (label, len(text)))
        missing = [k for k in keywords if k not in text]
        if missing:
            add(results, "CONCERNS", code, "%s缺少关键词：%s" % (label, "、".join(missing)))
        else:
            add(results, "PASS", code, "%s关键词齐全" % label)

    manifest = os.path.join(root, "manifest.json")
    if os.path.isfile(manifest):
        try:
            with open(manifest, "r", encoding="utf-8") as f:
                data = json.load(f)
            names = []
            for item in data.get("files", []):
                names.append(str(item.get("name") or item.get("path") or ""))
            missing = []
            if not any("人物全档案" in n for n in names):
                missing.append("人物全档案")
            if not any("蒸馏提示词" in n for n in names):
                missing.append("蒸馏提示词")
            if missing:
                add(results, "CONCERNS", "P9", "manifest 未包含：%s" % "、".join(missing))
            else:
                add(results, "PASS", "P9", "manifest 已包含全档案与蒸馏提示词")
        except (OSError, ValueError):
            pass

    # P10（v2.2）：成品网站必须含「人物对话」栏目与前端引擎
    index = os.path.join(root, "index.html")
    workflow = ""
    try:
        with open(manifest, "r", encoding="utf-8") as f:
            workflow = str(json.load(f).get("workflow", ""))
    except (OSError, ValueError):
        pass
    has_tab = False
    if os.path.isfile(index):
        try:
            with open(index, "r", encoding="utf-8", errors="ignore") as f:
                html = f.read()
            has_tab = ('data-tab="dialogue"' in html) and ('id="tab-dialogue"' in html)
        except OSError:
            has_tab = False
    has_js = bool(glob.glob(os.path.join(root, "app_dialogue*.js")) or glob.glob(os.path.join(root, "data_dialogue*.js")))
    if has_tab and has_js:
        add(results, "PASS", "P10", "人物对话栏目与前端引擎齐全")
    elif "v2.2" in workflow:
        add(results, "FAIL", "P10", "v2.2 成品缺少人物对话栏目或 app_dialogue*.js")
    else:
        add(results, "CONCERNS", "P10", "未包含人物对话栏目（v2.2 起为强制项）")

    # P11/P12（v2.3）：数字人模型与数据口径卡
    is_v23 = "v2.3" in workflow
    twin_json = glob.glob(os.path.join(root, "digital_twin_*.json")) + \
        glob.glob(os.path.join(root, "数字人模型*.json"))
    twin_md = glob.glob(os.path.join(root, "数字人三维模型*.md"))
    if twin_json and twin_md:
        ok = True
        try:
            with open(sorted(twin_json)[0], "r", encoding="utf-8") as f:
                twin = json.load(f)
            missing = [k for k in TWIN_FIELDS if k not in twin]
            if missing:
                ok = False
                add(results, "FAIL", "P11", "数字人模型缺字段：%s" % "、".join(missing))
        except (OSError, ValueError) as exc:
            ok = False
            add(results, "FAIL", "P11", "数字人模型无法解析：%s" % exc)
        if ok:
            add(results, "PASS", "P11", "数字人模型 JSON + 三维说明齐全")
    elif is_v23:
        add(results, "FAIL", "P11", "v2.3 成品缺少 digital_twin_*.json 或 数字人三维模型*.md")
    else:
        add(results, "CONCERNS", "P11", "未包含数字人模型（v2.3 起为强制项）")

    card = glob.glob(os.path.join(root, "数据口径卡*.md"))
    if card:
        add(results, "PASS", "P12", "存在数据口径卡")
    elif is_v23:
        add(results, "FAIL", "P12", "v2.3 成品缺少 数据口径卡*.md")
    else:
        add(results, "CONCERNS", "P12", "缺少数据口径卡（v2.3 起为强制项）")

    # P13（v2.3.3）：网站必须结论先行、有叙事与分析，不是数字堆砌
    is_v233 = "v2.3.3" in workflow
    narrative_ok = False
    detail = []
    html_text = ""
    if os.path.isfile(index):
        try:
            with open(index, "r", encoding="utf-8", errors="ignore") as f:
                html_text = f.read()
        except OSError:
            html_text = ""
    data_files = glob.glob(os.path.join(root, "data_main*.js"))
    data_text = ""
    if data_files:
        try:
            with open(sorted(data_files)[0], "r", encoding="utf-8", errors="ignore") as f:
                data_text = f.read()
        except OSError:
            data_text = ""

    tabs = html_text.count('data-tab="')
    zh = len(re.findall(r"[\u4e00-\u9fff]", data_text))
    one_line = re.search(r'oneLine\s*:\s*"([^"]{20,})"', data_text, re.S)
    evidence_n = data_text.count("evidence:")
    dont_n = data_text.count("dont:")
    narrative_head = any(k in html_text for k in ("结论", "先看", "大白话", "她是谁"))
    checks = [
        (tabs >= 7, "标签数 %d≥7" % tabs),
        (zh >= 6000, "叙事中文字数 %d≥6000" % zh),
        (bool(one_line), "含 oneLine 结论"),
        (evidence_n >= 8, "evidence 字段 %d≥8" % evidence_n),
        (dont_n >= 8, "dont 字段 %d≥8" % dont_n),
        (narrative_head, "含结论型标题"),
    ]
    detail = [msg for ok, msg in checks]
    narrative_ok = all(ok for ok, _ in checks)
    if narrative_ok:
        add(results, "PASS", "P13", "叙事与结论齐全：" + "；".join(detail))
    elif is_v233:
        add(results, "FAIL", "P13", "v2.3.3 成品缺少叙事/结论（不允许只堆数字）：" + "；".join(detail))
    else:
        add(results, "CONCERNS", "P13", "叙事/结论不足（v2.3.3 起为 FAIL）：" + "；".join(detail))


def check_data(path):
    """D1-D8：双通道统一语料检查。"""
    results = []
    if not os.path.isfile(path):
        add(results, "FAIL", "D1", "语料文件不存在：%s" % path)
        return results
    rows, bad = [], 0
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    bad += 1
    except OSError as exc:
        add(results, "FAIL", "D1", "无法读取语料：%s" % exc)
        return results
    if bad:
        add(results, "FAIL", "D2", "%d 行 JSON 无法解析" % bad)
    else:
        add(results, "PASS", "D2", "JSONL 逐行可解析（%d 条）" % len(rows))
    if not rows:
        add(results, "FAIL", "D1", "语料为空")
        return results

    missing = [i + 1 for i, r in enumerate(rows) if not DATA_FIELDS <= set(r)]
    if missing:
        add(results, "FAIL", "D3", "必填字段缺失，首例第 %d 行" % missing[0])
    else:
        add(results, "PASS", "D3", "12 个统一字段齐全")

    bad_enum = [i + 1 for i, r in enumerate(rows)
                if r.get("platform") not in VALID_PLATFORMS or r.get("type") not in VALID_TYPES]
    if bad_enum:
        add(results, "FAIL", "D4", "平台/类型枚举非法，首例第 %d 行" % bad_enum[0])
    else:
        add(results, "PASS", "D4", "平台/类型枚举合法")

    bad_ts = []
    for i, r in enumerate(rows):
        ts = str(r.get("ts") or "")
        if not ts:
            continue
        try:
            if datetime.fromisoformat(ts.replace("Z", "+00:00")).tzinfo is None:
                bad_ts.append(i + 1)
        except ValueError:
            bad_ts.append(i + 1)
    if bad_ts:
        add(results, "FAIL", "D5", "ts 非 ISO 8601 带时区，首例第 %d 行" % bad_ts[0])
    else:
        add(results, "PASS", "D5", "ts 全部可解析（空值跳过）")

    seen, dup = set(), 0
    for r in rows:
        key = (r.get("platform"), r.get("conv_id"), r.get("msg_id"))
        if key in seen:
            dup += 1
        seen.add(key)
    if dup:
        add(results, "FAIL", "D6", "主键重复 %d 条（platform+conv_id+msg_id）" % dup)
    else:
        add(results, "PASS", "D6", "主键唯一")

    empty_text = [i + 1 for i, r in enumerate(rows)
                  if r.get("type") == "text" and not str(r.get("content") or "").strip()]
    if empty_text and len(empty_text) == len([r for r in rows if r.get("type") == "text"]):
        add(results, "FAIL", "D7", "文字消息 content 全为空")
    elif empty_text:
        add(results, "CONCERNS", "D7", "%d 条文字消息 content 为空" % len(empty_text))
    else:
        add(results, "PASS", "D7", "文字消息内容非空")

    leaks = 0
    for r in rows:
        blob = str(r.get("content") or "")
        for pattern in SECRET_PATTERNS:
            if pattern.search(blob):
                leaks += 1
                break
    if leaks:
        add(results, "FAIL", "D8", "%d 条消息含密钥/密码特征，先脱敏" % leaks)
    else:
        add(results, "PASS", "D8", "未发现密钥/密码特征")
    return results


def check_twin(path):
    """G13-G15 + M12-M15：数字人模型检查。"""
    results = []
    if not os.path.isfile(path):
        add(results, "FAIL", "G13", "数字人模型不存在：%s" % path)
        return results
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            twin = json.load(f)
    except (OSError, ValueError) as exc:
        add(results, "FAIL", "G13", "数字人模型无法解析：%s" % exc)
        return results

    missing = [k for k in TWIN_FIELDS if k not in twin]
    if missing:
        add(results, "FAIL", "G13", "缺顶层字段：%s" % "、".join(missing))
    else:
        add(results, "PASS", "G13", "11 个顶层字段齐全")

    space = twin.get("space3d") or {}
    coords = space.get("coords") or {}
    axes = space.get("axes") or {}
    bad_axis = [k for k in ("P", "C", "B")
                if k not in coords or not isinstance(coords.get(k), (int, float))
                or not 0.0 <= float(coords.get(k)) <= 1.0]
    if bad_axis:
        add(results, "FAIL", "G14", "P/C/B 坐标缺失或越界：%s" % "、".join(bad_axis))
    elif not all(k in axes for k in ("P", "C", "B")):
        add(results, "CONCERNS", "G14", "三维轴定义不完整")
    else:
        add(results, "PASS", "G14", "P/C/B 坐标在 [0,1]，轴定义齐全")

    rules = twin.get("rules") or []
    no_evidence = [r.get("id", "?") for r in rules
                   if not isinstance(r.get("n"), int) or not r.get("reply_ci")]
    if not rules:
        add(results, "CONCERNS", "G15", "没有条件规则（样本可能太少）")
    elif no_evidence:
        add(results, "FAIL", "G15", "规则缺 n/CI：%s" % "、".join(no_evidence[:5]))
    else:
        add(results, "PASS", "G15", "规则均有 n 与 95% CI")

    bm = twin.get("behavior_model") or {}
    nxt = bm.get("next_message") or {}
    for name in ("length_dist", "tone_dist", "type_dist"):
        dist = nxt.get(name) or {}
        if dist:
            total = sum(float(v) for v in dist.values())
            if abs(total - 1.0) > 0.02:
                add(results, "FAIL", "M12", "%s 之和不等于 1（%.4f）" % (name, total))
                break
    else:
        add(results, "PASS", "M12", "下一条消息分布归一")

    rw = bm.get("reply_within") or {}
    if rw.get("ci_24h"):
        add(results, "PASS", "M13", "24h 回复概率带 Wilson CI")
    else:
        add(results, "CONCERNS", "M13", "回复概率缺 95% 区间")

    cal = (twin.get("predictions") or {}).get("calibration") or {}
    status = str(cal.get("status") or "")
    if status in ("calibrated", "not_calibrated"):
        add(results, "PASS", "M14", "校准状态已声明：%s" % status)
    else:
        add(results, "CONCERNS", "M14", "未声明校准状态")

    bounds = twin.get("boundaries") or {}
    if bounds.get("usage") and bounds.get("crisis_protocol"):
        add(results, "PASS", "M15", "用途边界与危机协议齐全")
    else:
        add(results, "CONCERNS", "M15", "边界/危机协议不完整")
    return results


def check_doc(path):
    results = []
    if not os.path.isfile(path):
        add(results, "FAIL", "D0", "文档不存在：%s" % path)
        return results
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    required = ["证据", "反例", "边界", "质量门"]
    for word in required:
        if word in text:
            add(results, "PASS", "D1", "包含关键词：%s" % word)
        else:
            add(results, "CONCERNS", "D1", "缺少关键词：%s" % word)

    found = [p for p in PLACEHOLDERS if p in text]
    if found:
        add(results, "CONCERNS", "D2", "存在占位内容：%s" % ", ".join(found))
    else:
        add(results, "PASS", "D2", "无占位内容")

    if len(text) < 800:
        add(results, "CONCERNS", "D3", "文档过短（%d 字），可能不完整" % len(text))
    else:
        add(results, "PASS", "D3", "文档长度 %d 字" % len(text))
    return results


def check_ac(path):
    results = []
    if not os.path.isfile(path):
        add(results, "FAIL", "A0", "AC 文件不存在：%s" % path)
        return results
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = [line.strip() for line in f if line.strip().startswith("|")]

    header_index = -1
    for i, line in enumerate(lines):
        if all(col in line for col in AC_COLUMNS):
            header_index = i
            break
    if header_index < 0:
        add(results, "FAIL", "A1", "找不到六列表头：%s" % " / ".join(AC_COLUMNS))
        return results

    add(results, "PASS", "A1", "找到六列表头")
    data_rows = []
    for line in lines[header_index + 1:]:
        if set(line.replace("|", "").replace("-", "").replace(":", "").strip()) == set():
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 6 and cells[0] and cells[1]:
            data_rows.append(cells)

    if not data_rows:
        add(results, "FAIL", "A2", "没有有效用例行")
        return results
    add(results, "PASS", "A2", "有效用例 %d 条" % len(data_rows))

    for i, cells in enumerate(data_rows, 1):
        if len(cells) != 6:
            add(results, "FAIL", "A3", "第 %d 行列数不是 6" % i)
            continue
        if cells[5] not in AC_RESULTS:
            add(results, "FAIL", "A3", "第 %d 行结果非法：%s" % (i, cells[5]))
        if cells[4] in ("", "-", "无"):
            add(results, "CONCERNS", "A4", "第 %d 行证据位置为空" % i)
    return results


def emit(results):
    for item in results:
        print("[{level}] {code} {message}".format(**item))
    has_fail = any(item["level"] == "FAIL" for item in results)
    has_concern = any(item["level"] == "CONCERNS" for item in results)
    if has_fail:
        print("RESULT: FAIL")
        return 1
    if has_concern:
        print("RESULT: CONCERNS")
        return 0
    print("RESULT: PASS")
    return 0


def selftest():
    with tempfile.TemporaryDirectory() as tmp:
        root = os.path.join(tmp, "product")
        os.makedirs(root)
        for name in ["index.html", "styles.css", "app_core.js", "data_profile.js",
                     "模型说明_v1.md", "使用说明.md"]:
            with open(os.path.join(root, name), "w", encoding="utf-8") as f:
                f.write("ok")
        with open(os.path.join(root, "人物全档案_测试.md"), "w", encoding="utf-8") as f:
            f.write("# 人物全档案\n\n生平 性格 价值观 语言 关系 反例 未来 婚姻 边界\n" + "内容" * 2000)
        with open(os.path.join(root, "蒸馏提示词_测试.md"), "w", encoding="utf-8") as f:
            f.write("# 蒸馏提示词\n\n身份 人格 语言 场景 示例对话 禁止 边界\n" + "内容" * 1500)
        with open(os.path.join(root, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump({"files": [
                {"name": "index.html", "sha256": "x"},
                {"name": "人物全档案_测试.md", "sha256": "x"},
                {"name": "蒸馏提示词_测试.md", "sha256": "x"},
            ]}, f)
        results = check_product(root)
        assert not any(r["level"] == "FAIL" for r in results), results

        with open(os.path.join(root, "leak.js"), "w", encoding="utf-8") as f:
            f.write("const api_key = 'sk-1234567890abcdef';")
        results = check_product(root)
        assert any(r["code"] == "P6" and r["level"] == "FAIL" for r in results)

        doc = os.path.join(tmp, "doc.md")
        with open(doc, "w", encoding="utf-8") as f:
            f.write("# 文档\n\n证据 反例 边界 质量门\n" + "内容" * 500)
        assert not any(r["level"] == "FAIL" for r in check_doc(doc))

        ac = os.path.join(tmp, "ac.md")
        with open(ac, "w", encoding="utf-8") as f:
            f.write("| 用例 | 验收标准 | 判据类型 | 阈值 | 证据位置 | 结果 |\n")
            f.write("|---|---|---|---|---|---|\n")
            f.write("| T1 | 首页可打开 | 功能 | 0 error | 人工记录: 浏览器 | PASS |\n")
        assert not any(r["level"] == "FAIL" for r in check_ac(ac))

        data = os.path.join(tmp, "chat_unified.jsonl")
        with open(data, "w", encoding="utf-8") as f:
            for i in range(2):
                f.write(json.dumps({
                    "platform": "wechat", "conv_id": "c1", "conv_name": "测试",
                    "msg_id": "m%d" % i, "ts": "2026-01-01T12:00:00+08:00",
                    "sender": "测试", "sender_id": "u1", "is_me": False,
                    "type": "text", "content": "你好", "media": {}, "meta": {},
                }, ensure_ascii=False) + "\n")
        assert not any(r["level"] == "FAIL" for r in check_data(data))
        bad = os.path.join(tmp, "bad.jsonl")
        with open(bad, "w", encoding="utf-8") as f:
            f.write('{"platform":"qq","conv_id":"c","conv_name":"x","msg_id":"1",'
                    '"ts":"2026-01-01 12:00:00","sender":"x","sender_id":"","is_me":false,'
                    '"type":"text","content":"x","media":{},"meta":{}}\n')
        assert any(r["code"] in ("D4", "D5") and r["level"] == "FAIL" for r in check_data(bad))

        twin = {
            "schema": "digital-twin-v1",
            "meta": {"target": "测试"},
            "data_quality": {"target_messages": 100},
            "traits": {"big5": {}},
            "states": {},
            "rules": [{"id": "R1", "n": 10, "reply_ci": [0.2, 0.5]}],
            "behavior_model": {
                "reply_within": {"ci_24h": [0.1, 0.3]},
                "next_message": {"type_dist": {"text": 1.0}, "length_dist": {"short": 1.0},
                                 "tone_dist": {"neutral": 1.0}},
            },
            "language_model": {},
            "predictions": {"calibration": {"status": "not_calibrated"}},
            "space3d": {"axes": {"P": "人格", "C": "认知", "B": "行为"},
                        "coords": {"P": 0.5, "C": 0.5, "B": 0.5}},
            "boundaries": {"usage": "local-only", "crisis_protocol": "12355"},
        }
        twin_path = os.path.join(tmp, "twin.json")
        with open(twin_path, "w", encoding="utf-8") as f:
            json.dump(twin, f, ensure_ascii=False)
        assert not any(r["level"] == "FAIL" for r in check_twin(twin_path))

    print("SELFTEST PASS：成品/文档/AC/双通道语料/数字人模型检查全部通过")


def main(argv=None):
    parser = argparse.ArgumentParser(description="技能包验收检查")
    parser.add_argument("--product", help="成品目录")
    parser.add_argument("--doc", action="append", help="待检查文档，可重复")
    parser.add_argument("--ac", help="AC 验收表")
    parser.add_argument("--data", help="unified-chat-v1 JSONL")
    parser.add_argument("--twin", help="digital-twin-v1 JSON")
    parser.add_argument("--selftest", action="store_true", help="运行内置自检")
    args = parser.parse_args(argv)

    if args.selftest:
        selftest()
        return 0

    results = []
    if args.product:
        results += check_product(args.product)
    if args.doc:
        for doc in args.doc:
            results += check_doc(doc)
    if args.ac:
        results += check_ac(args.ac)
    if args.data:
        results += check_data(args.data)
    if args.twin:
        results += check_twin(args.twin)
    if not results:
        parser.print_help()
        return 2
    return emit(results)


if __name__ == "__main__":
    sys.exit(main())
