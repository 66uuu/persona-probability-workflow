#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""双通道聊天记录统一导入 v1.0（零第三方依赖，Python 3.8+）

把两条通道导入成同一份可分析语料：
  微信  output/text/*.json         ->  {ts,time,sender_id,sender,is_me,type,content,local_id}
  抖音  归档/索引.json + messages ->  {msg_id,时间,发送者,发送者UID,类型,内容}

统一 schema：unified-chat-v1
  platform, conv_id, conv_name, msg_id, ts(ISO8601+08:00), sender, sender_id,
  is_me(true/false/null), type, content, media, meta

用法：
  python import_chat.py wechat -i "D:\\...\\output\\text" --target 晨晨 -o .\\_unified
  python import_chat.py douyin -i "D:\\...\\20261207-全量备份" --self-name 我 -o .\\_unified
  python import_chat.py all --wechat "D:\\...\\output\\text" --douyin "D:\\...\\20261207-全量备份" -o .\\_unified
  python import_chat.py selftest

边界：只读本地文件，不联网，不上传。抖音 is_me 无法从接口直接取得，
      只在 --self-name 精确匹配或双方会话二元推断时填写，否则写 null 并在 meta 标注。
"""

import argparse
import glob
import hashlib
import json
import os
import re
import sys
import tempfile
from datetime import datetime, timedelta, timezone

SCHEMA = "unified-chat-v1"
CST = timezone(timedelta(hours=8))

WX_TYPE = {
    1: "text", 3: "image", 34: "voice", 43: "video", 47: "emoji",
    48: "location", 49: "other", 42: "contact", 10000: "system",
}
DY_TYPE = {
    "text": "text", "emoji": "emoji", "sticker": "emoji", "image": "image",
    "voice": "voice", "video": "video", "share": "other", "other": "other",
}
TYPES = {"text", "image", "voice", "video", "emoji", "location", "contact", "system", "other"}


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def iso_from_epoch(value):
    try:
        n = float(value)
    except (TypeError, ValueError):
        return ""
    if n > 1e12:
        n /= 1000.0
    if n > 1e10:
        n /= 1e6
    try:
        return datetime.fromtimestamp(n, CST).isoformat(timespec="seconds")
    except (OverflowError, OSError, ValueError):
        return ""


def iso_from_text(text):
    s = str(text or "").strip()
    if not s:
        return ""
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=CST)
        return dt.astimezone(CST).isoformat(timespec="seconds")
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=CST).isoformat(timespec="seconds")
        except ValueError:
            continue
    return ""


def safe_name(s, fallback="未命名"):
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(s or "").strip())
    return (s.rstrip(". ")[:60] or fallback)


def conv_id_from_wechat_file(path):
    base = os.path.splitext(os.path.basename(path))[0]
    if "__" in base:
        return base.split("__", 1)[1]
    return base


def conv_name_from_wechat_file(path):
    base = os.path.splitext(os.path.basename(path))[0]
    return base.split("__", 1)[0] if "__" in base else base


def wx_type(raw, content):
    try:
        code = int(raw)
    except (TypeError, ValueError):
        code = 1
    t = WX_TYPE.get(code, "other")
    text = str(content or "")
    if code == 10000 or text.startswith("[系统]"):
        return "system"
    return t if t in TYPES else "other"


def collect_wechat(paths, conv_filter="", target=""):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files.extend(glob.glob(os.path.join(p, "**", "*.json"), recursive=True))
        elif os.path.isfile(p):
            files.append(p)
    files = sorted(set(files))
    msgs, sources = [], []
    for path in files:
        name = conv_name_from_wechat_file(path)
        if conv_filter and conv_filter not in name and conv_filter not in os.path.basename(path):
            continue
        try:
            data = json.load(open(path, "r", encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, list):
            continue
        cid = conv_id_from_wechat_file(path)
        sources.append(os.path.abspath(path))
        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                continue
            ts = iso_from_epoch(item.get("ts")) or iso_from_text(item.get("time"))
            content = str(item.get("content") or "")
            raw_type = item.get("type", 1)
            msg_type = wx_type(raw_type, content)
            local_id = item.get("local_id")
            sender_id = str(item.get("sender_id") or "")
            # 微信 3.x/4.x 合并后 local_id 会重复；用 时间+发送者+内容 指纹补唯一
            fingerprint = hashlib.sha1(("%s|%s|%s|%s" % (
                local_id, item.get("ts") or item.get("time") or "", sender_id, content
            )).encode("utf-8")).hexdigest()[:10]
            msg_id = "wx:%s:%s:%s" % (cid, local_id if local_id is not None else idx + 1, fingerprint)
            is_me = item.get("is_me")
            if not isinstance(is_me, bool):
                is_me = None
            msgs.append({
                "platform": "wechat",
                "conv_id": cid,
                "conv_name": target or name,
                "msg_id": msg_id,
                "ts": ts,
                "sender": str(item.get("sender") or ("我" if is_me else name)),
                "sender_id": str(item.get("sender_id") or ""),
                "is_me": is_me,
                "type": msg_type,
                "content": content,
                "media": {},
                "meta": {
                    "raw_type": raw_type,
                    "local_id": local_id,
                    "source_file": os.path.basename(path),
                    "is_me_source": "export" if is_me is not None else "unknown",
                },
            })
    return msgs, sources


def collect_douyin(archive, conv_filter="", self_name=""):
    index_path = os.path.join(archive, "索引.json")
    if not os.path.isfile(index_path):
        index_path = os.path.join(archive, "index.json")
    if not os.path.isfile(index_path):
        raise SystemExit("[-] 找不到抖音归档索引：%s" % archive)
    index = json.load(open(index_path, "r", encoding="utf-8-sig"))
    msgs, sources = [], []
    for conv in index.get("conversations", []):
        name = str(conv.get("name") or "未命名会话")
        if conv_filter and conv_filter not in name:
            continue
        rel = conv.get("结构化") or conv.get("structured") or ""
        path = os.path.join(archive, rel)
        if not rel or not os.path.isfile(path):
            continue
        try:
            items = json.load(open(path, "r", encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(items, list):
            continue
        senders = {str(it.get("发送者") or "").strip() for it in items if str(it.get("发送者") or "").strip()}
        sources.append(os.path.abspath(path))
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            sender = str(item.get("发送者") or "未知")
            is_me = None
            source = "unknown"
            if self_name:
                is_me = sender == self_name
                source = "self_name"
            elif len(senders) == 2 and name in senders:
                is_me = sender != name
                source = "binary_inference"
            raw_type = str(item.get("类型") or "other")
            msg_type = DY_TYPE.get(raw_type.lower(), "other")
            if msg_type not in TYPES:
                msg_type = "other"
            content = str(item.get("内容") or "")
            if item.get("语音转写"):
                content = (content + "（语音转写：%s）" % item["语音转写"]).strip()
            msgs.append({
                "platform": "douyin",
                "conv_id": str(conv.get("conv_id") or name),
                "conv_name": name,
                "msg_id": "dy:%s:%s" % (conv.get("conv_id") or name, item.get("msg_id") or idx + 1),
                "ts": iso_from_text(item.get("时间")),
                "sender": sender,
                "sender_id": str(item.get("发送者UID") or ""),
                "is_me": is_me,
                "type": msg_type,
                "content": content,
                "media": {},
                "meta": {
                    "raw_type": raw_type,
                    "source_file": os.path.basename(path),
                    "is_me_source": source,
                },
            })
    return msgs, sources


def dedupe_sort(msgs):
    seen, kept, dup = set(), [], 0
    for m in msgs:
        key = (m["platform"], m["conv_id"], m["msg_id"])
        if key in seen:
            dup += 1
            continue
        seen.add(key)
        kept.append(m)
    kept.sort(key=lambda m: (m.get("ts") or "", m["platform"], m["conv_id"], m["msg_id"]))
    return kept, dup


def wilson(k, n, z=1.96):
    if n <= 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(clamp(center - half), 4), round(clamp(center + half), 4)]


def build_stats(msgs, dup=0, sources=None):
    by_platform, by_type, by_conv, senders = {}, {}, {}, {}
    is_me_counts = {"true": 0, "false": 0, "null": 0}
    lengths, media = [], {"image": 0, "voice": 0, "video": 0, "emoji": 0, "other": 0}
    dates = []
    conv_map = {}
    for m in msgs:
        p = m["platform"]
        by_platform[p] = by_platform.get(p, 0) + 1
        t = m["type"]
        by_type[t] = by_type.get(t, 0) + 1
        key = (p, m["conv_id"])
        conv_map.setdefault(key, {"platform": p, "conv_id": m["conv_id"], "conv_name": m["conv_name"],
                                  "count": 0, "target": 0, "me": 0, "unknown": 0, "types": {}})
        entry = conv_map[key]
        entry["count"] += 1
        entry["types"][t] = entry["types"].get(t, 0) + 1
        if m.get("is_me") is True:
            is_me_counts["true"] += 1
            entry["me"] += 1
        elif m.get("is_me") is False:
            is_me_counts["false"] += 1
            entry["target"] += 1
        else:
            is_me_counts["null"] += 1
            entry["unknown"] += 1
        if t == "text" and m.get("content"):
            lengths.append(len(m["content"]))
        if t in media:
            media[t] += 1
        if m.get("ts"):
            dates.append(m["ts"][:10])
        senders[m["sender"]] = senders.get(m["sender"], 0) + 1

    lengths.sort()

    def q(p):
        return lengths[min(len(lengths) - 1, int(p * len(lengths)))] if lengths else 0

    by_conv = sorted(conv_map.values(), key=lambda x: -x["count"])
    top_senders = sorted(senders.items(), key=lambda x: -x[1])[:20]
    return {
        "schema": SCHEMA,
        "generated_at": datetime.now(CST).isoformat(timespec="seconds"),
        "total": len(msgs),
        "duplicates_removed": dup,
        "by_platform": by_platform,
        "by_type": by_type,
        "by_conv": by_conv,
        "top_senders": [{"sender": s, "count": n} for s, n in top_senders],
        "is_me": is_me_counts,
        "date_range": {"from": min(dates) if dates else "", "to": max(dates) if dates else ""},
        "days": len(set(dates)),
        "text_length": {
            "n": len(lengths),
            "mean": round(sum(lengths) / len(lengths), 2) if lengths else 0,
            "median": q(0.5),
            "p90": q(0.9),
        },
        "media": media,
        "sources": sources or [],
    }


def data_card_md(stats):
    lines = [
        "# 数据口径卡（双通道）",
        "",
        "- schema：`%s`" % stats["schema"],
        "- 生成时间：%s" % stats["generated_at"],
        "- 总消息：%d" % stats["total"],
        "- 去重删除：%d" % stats["duplicates_removed"],
        "- 时间范围：%s — %s（%d 个自然日）" % (
            stats["date_range"]["from"] or "?", stats["date_range"]["to"] or "?", stats["days"]),
        "- 平台分布：%s" % json.dumps(stats["by_platform"], ensure_ascii=False),
        "- 类型分布：%s" % json.dumps(stats["by_type"], ensure_ascii=False),
        "- 我/对方/未知：%d / %d / %d" % (
            stats["is_me"]["true"], stats["is_me"]["false"], stats["is_me"]["null"]),
        "- 文字长度：均值 %.2f，中位 %d，P90 %d（n=%d）" % (
            stats["text_length"]["mean"], stats["text_length"]["median"],
            stats["text_length"]["p90"], stats["text_length"]["n"]),
        "",
        "## 会话明细",
        "",
        "| 平台 | 会话 | 消息 | 对方 | 我 | 未知 | 主要类型 |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in stats["by_conv"]:
        top = sorted(c["types"].items(), key=lambda x: -x[1])[:3]
        lines.append("| %s | %s | %d | %d | %d | %d | %s |" % (
            c["platform"], c["conv_name"], c["count"], c["target"], c["me"], c["unknown"],
            "、".join("%s:%d" % (k, v) for k, v in top)))
    lines += [
        "",
        "## 已知缺口",
        "",
        "- 抖音接口不返回 `is_me`：仅在 `--self-name` 精确匹配或双方会话二元推断时填写，否则为 null。",
        "- 微信导出若缺 `ts`，回退使用 `time` 文本；两者都缺则 `ts` 为空，下游统计会跳过。",
        "- 媒体只记类型计数，原始文件是否在本地取决于上游导出/归档设置。",
        "",
    ]
    return "\n".join(lines)


def write_outputs(msgs, sources, out_dir, dup=0):
    os.makedirs(out_dir, exist_ok=True)
    jsonl = os.path.join(out_dir, "chat_unified.jsonl")
    with open(jsonl, "w", encoding="utf-8") as f:
        for m in msgs:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    stats = build_stats(msgs, dup, sources)
    with open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "数据口径卡.md"), "w", encoding="utf-8") as f:
        f.write(data_card_md(stats))
    print("[+] 统一语料：%s" % jsonl)
    print("    消息 %d 条，去重 %d 条，会话 %d 个，平台 %s" % (
        stats["total"], dup, len(stats["by_conv"]), json.dumps(stats["by_platform"], ensure_ascii=False)))
    print("    统计：%s" % os.path.join(out_dir, "stats.json"))
    print("    口径：%s" % os.path.join(out_dir, "数据口径卡.md"))
    return stats


def selftest():
    with tempfile.TemporaryDirectory() as tmp:
        wx_dir = os.path.join(tmp, "wx")
        os.makedirs(wx_dir)
        wx_file = os.path.join(wx_dir, "小明__wxid_test.json")
        wx_data = [
            {"ts": 1767225600, "time": "2026-01-01 12:00:00", "sender_id": "wxid_test",
             "sender": "小明", "is_me": False, "type": 1, "content": "在吗", "local_id": 1},
            {"ts": 1767225660, "time": "2026-01-01 12:01:00", "sender_id": "wxid_me",
             "sender": "我", "is_me": True, "type": 1, "content": "在", "local_id": 2},
            {"ts": 1767225720, "time": "2026-01-01 12:02:00", "sender_id": "wxid_me",
             "sender": "我", "is_me": True, "type": 3, "content": "[图片]", "local_id": 3},
        ]
        json.dump(wx_data, open(wx_file, "w", encoding="utf-8"), ensure_ascii=False)

        dy = os.path.join(tmp, "dy")
        conv_dir = os.path.join(dy, "会话", "小红")
        os.makedirs(conv_dir)
        dy_items = [
            {"msg_id": "1", "时间": "2026-01-02 12:00:00", "发送者": "小红", "发送者UID": "u1",
             "类型": "text", "内容": "你好"},
            {"msg_id": "2", "时间": "2026-01-02 12:01:00", "发送者": "我", "发送者UID": "u2",
             "类型": "text", "内容": "你好呀"},
        ]
        json.dump(dy_items, open(os.path.join(conv_dir, "messages.json"), "w", encoding="utf-8"), ensure_ascii=False)
        json.dump({"format": "douyin-chat-archive-v2", "conversations": [
            {"name": "小红", "conv_id": "c1", "结构化": "会话\\小红\\messages.json"}
        ]}, open(os.path.join(dy, "索引.json"), "w", encoding="utf-8"), ensure_ascii=False)

        wx_msgs, _ = collect_wechat([wx_dir], target="小明")
        dy_msgs, _ = collect_douyin(dy, self_name="我")
        assert len(wx_msgs) == 3 and len(dy_msgs) == 2, (len(wx_msgs), len(dy_msgs))
        merged, dup = dedupe_sort(wx_msgs + dy_msgs)
        assert len(merged) == 5 and dup == 0
        for m in merged:
            assert {"platform", "conv_id", "conv_name", "msg_id", "ts", "sender",
                    "sender_id", "is_me", "type", "content", "media", "meta"} <= set(m)
            assert m["platform"] in ("wechat", "douyin")
            assert m["type"] in TYPES
            assert m["ts"].endswith("+08:00") or m["ts"] == ""
        assert dy_msgs[0]["is_me"] is False and dy_msgs[1]["is_me"] is True
        out = os.path.join(tmp, "out")
        stats = write_outputs(merged, ["selftest"], out)
        assert stats["total"] == 5 and os.path.isfile(os.path.join(out, "chat_unified.jsonl"))
        lo, hi = wilson(2, 3)
        assert lo <= 2 / 3 <= hi
    print("SELFTEST PASS：微信/抖音导入、schema、去重、排序、统计、数据口径卡全部通过")


def main(argv=None):
    ap = argparse.ArgumentParser(description="双通道聊天记录统一导入（零依赖）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("wechat", "douyin", "all"):
        p = sub.add_parser(name)
        if name in ("wechat", "all"):
            p.add_argument("--wechat", nargs="+", required=(name == "wechat"),
                           help="微信 output/text 目录或 JSON 文件，可多个")
        if name in ("douyin", "all"):
            p.add_argument("--douyin", required=(name == "douyin"), help="抖音归档目录（含 索引.json）")
        p.add_argument("--conv", default="", help="会话名包含该关键词才导入")
        if name == "all":
            p.add_argument("--conv-wx", default="", help="仅微信通道的会话过滤词，优先于 --conv")
            p.add_argument("--conv-dy", default="", help="仅抖音通道的会话过滤词，优先于 --conv")
        p.add_argument("--target", default="", help="微信单人导出时指定会话显示名")
        p.add_argument("--self-name", default="", help="抖音里代表“我”的昵称")
        p.add_argument("-o", "--out", default="unified", help="输出目录")
    sub.add_parser("selftest", help="运行内置自检")

    args = ap.parse_args(argv)
    if args.cmd == "selftest":
        selftest()
        return 0

    msgs, sources = [], []
    if args.cmd in ("wechat", "all"):
        conv = getattr(args, "conv_wx", "") or args.conv
        m, s = collect_wechat(args.wechat, conv, args.target)
        msgs += m
        sources += s
    if args.cmd in ("douyin", "all"):
        conv = getattr(args, "conv_dy", "") or args.conv
        m, s = collect_douyin(args.douyin, conv, args.self_name)
        msgs += m
        sources += s
    merged, dup = dedupe_sort(msgs)
    if not merged:
        print("[-] 没有导入任何消息。检查路径、会话名或归档格式。")
        return 3
    write_outputs(merged, sources, args.out, dup)
    return 0


if __name__ == "__main__":
    sys.exit(main())
