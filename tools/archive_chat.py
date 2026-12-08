#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""聊天记录归档到知识库 v1.0（零第三方依赖，Python 3.8+）

输入 unified-chat-v1 的 chat_unified.jsonl，按 平台/会话/日期 归档到：
  <kb-root>\\10-Sources\\聊天记录\\<微信|抖音>\\<会话>\\<tag>\\
      messages.jsonl
      文字稿.txt
      manifest.json（SHA-256、条数、时间范围、脱敏计数）
  并维护 <dest>\\_索引.json 与 README.md。

用法：
  python archive_chat.py -i .\\unified\\chat_unified.jsonl --tag 20261207
  python archive_chat.py -i .\\unified\\chat_unified.jsonl --dest "D:\\...\\10-Sources\\聊天记录"
  python archive_chat.py selftest

隐私：默认脱敏手机号、身份证号、私钥、api_key/token/password/cookie 赋值；
      原文仍含私人对话，目录内 README 与 .gitignore 明确禁止上传/同步。
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from datetime import datetime, timedelta, timezone

CST = timezone(timedelta(hours=8))
DEFAULT_DEST = r"D:\UserFiles\Desktop\Codex知识库\10-Sources\聊天记录"
PLATFORM_CN = {"wechat": "微信", "douyin": "抖音"}

MASK_RULES = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
     "[已脱敏:私钥]"),
    (re.compile(r"(?i)\b(api[_-]?key|access[_-]?token|password|passwd|pwd|cookie)\s*[:=]\s*\S+"),
     r"\1=[已脱敏]"),
    (re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"), "[已脱敏:身份证]"),
    (re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "[已脱敏:手机号]"),
]


def now_iso():
    return datetime.now(CST).isoformat(timespec="seconds")


def safe_name(s, fallback="未命名"):
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(s or "").strip())
    return (s.rstrip(". ")[:60] or fallback)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mask_text(text):
    hits = 0
    out = str(text or "")
    for pattern, repl in MASK_RULES:
        out, n = pattern.subn(repl, out)
        hits += n
    return out, hits


def load_jsonl(path):
    msgs = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                msgs.append(json.loads(line))
            except ValueError:
                continue
    return msgs


def group_messages(msgs):
    groups = {}
    for m in msgs:
        key = (m.get("platform", "wechat"), m.get("conv_id", ""), m.get("conv_name", "未命名"))
        groups.setdefault(key, []).append(m)
    return groups


def archive_group(msgs, dest, tag, mask=True):
    platform = msgs[0].get("platform", "wechat")
    conv_name = msgs[0].get("conv_name", "未命名")
    conv_id = msgs[0].get("conv_id", "")
    root = os.path.join(dest, PLATFORM_CN.get(platform, platform), safe_name(conv_name), tag)
    os.makedirs(root, exist_ok=True)

    masked_hits = 0
    cleaned = []
    lines = []
    for m in sorted(msgs, key=lambda x: x.get("ts") or ""):
        item = dict(m)
        if mask:
            content, hits = mask_text(item.get("content", ""))
            item["content"] = content
            masked_hits += hits
        cleaned.append(item)
        lines.append("[%s] %s：%s" % (
            item.get("ts", ""), item.get("sender", ""), item.get("content", "")))

    msg_path = os.path.join(root, "messages.jsonl")
    with open(msg_path, "w", encoding="utf-8") as f:
        for m in cleaned:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    txt_path = os.path.join(root, "文字稿.txt")
    head = [
        "会话：%s" % conv_name,
        "会话ID：%s" % conv_id,
        "平台：%s" % PLATFORM_CN.get(platform, platform),
        "归档时间：%s" % now_iso(),
        "消息条数：%d" % len(cleaned),
        "脱敏替换：%d 处" % masked_hits,
        "说明：本目录含私人聊天，仅本地留存，禁止上传/同步/转发。",
        "-" * 50,
        "",
    ]
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(head + lines))

    ts_list = [m.get("ts") for m in cleaned if m.get("ts")]
    manifest = {
        "format": "chat-archive-v1",
        "platform": platform,
        "conv_name": conv_name,
        "conv_id": conv_id,
        "tag": tag,
        "archived_at": now_iso(),
        "message_count": len(cleaned),
        "date_range": {"from": min(ts_list) if ts_list else "", "to": max(ts_list) if ts_list else ""},
        "masked_hits": masked_hits,
        "privacy": "local-only; do not upload/sync/forward",
        "files": [],
    }
    for path in (msg_path, txt_path):
        manifest["files"].append({
            "name": os.path.basename(path),
            "bytes": os.path.getsize(path),
            "sha256": sha256_file(path),
        })
    manifest_path = os.path.join(root, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return {
        "platform": platform,
        "conv_name": conv_name,
        "conv_id": conv_id,
        "tag": tag,
        "path": os.path.relpath(root, dest),
        "message_count": len(cleaned),
        "date_range": manifest["date_range"],
        "masked_hits": masked_hits,
        "manifest_sha256": sha256_file(manifest_path),
    }


def update_index(dest, entries):
    index_path = os.path.join(dest, "_索引.json")
    data = {"format": "chat-archive-index-v1", "updated_at": now_iso(), "root": dest, "archives": []}
    if os.path.isfile(index_path):
        try:
            old = json.load(open(index_path, "r", encoding="utf-8-sig"))
            if isinstance(old.get("archives"), list):
                data["archives"] = old["archives"]
        except (OSError, ValueError):
            pass
    keys = {(e["platform"], e["conv_id"], e["tag"]) for e in entries}
    data["archives"] = [a for a in data["archives"]
                        if (a.get("platform"), a.get("conv_id"), a.get("tag")) not in keys]
    data["archives"].extend(entries)
    data["archives"].sort(key=lambda a: (a.get("platform", ""), a.get("conv_name", ""), a.get("tag", "")))
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def ensure_readme(dest):
    readme = os.path.join(dest, "README.md")
    if os.path.isfile(readme):
        return
    os.makedirs(dest, exist_ok=True)
    text = """# 聊天记录专区（双通道）

本目录存放人物概率预测工作流从微信、抖音两条通道导入并归档的聊天记录。

## 结构

```
10-Sources\\聊天记录\\
├─ 微信\\<会话>\\<YYYYMMDD>\\messages.jsonl / 文字稿.txt / manifest.json
├─ 抖音\\<会话>\\<YYYYMMDD>\\messages.jsonl / 文字稿.txt / manifest.json
├─ _索引.json
└─ README.md
```

- `messages.jsonl`：统一 schema `unified-chat-v1`，每行一条消息。
- `文字稿.txt`：人可读版本，便于快速核对。
- `manifest.json`：条数、时间范围、文件 SHA-256、脱敏替换计数。

## 隐私边界

- 本目录含私人聊天原文，**仅本地留存**，禁止上传、同步到公共仓库、转发给当事人或第三方。
- 默认脱敏手机号、身份证号、私钥与 `api_key/token/password/cookie` 赋值；仍可能有其他敏感信息。
- `.gitignore` 已排除原文，只保留 README、索引与 .gitignore 自身。
- 分析结论写 `04-Daily`、`02-Projects` 或成品目录，不在本目录堆结论。

## 重建索引

```powershell
python "D:\\UserFiles\\Desktop\\人物概率预测工作流_v2\\tools\\archive_chat.py" -i .\\unified\\chat_unified.jsonl --tag YYYYMMDD
```
"""
    with open(readme, "w", encoding="utf-8") as f:
        f.write(text)
    gitignore = os.path.join(dest, ".gitignore")
    if not os.path.isfile(gitignore):
        with open(gitignore, "w", encoding="utf-8") as f:
            f.write("# 聊天原文仅本地留存，禁止提交/同步\n*\n!.gitignore\n!README.md\n!_索引.json\n")


def archive(msgs, dest, tag, mask=True):
    os.makedirs(dest, exist_ok=True)
    ensure_readme(dest)
    entries = []
    for _, group in group_messages(msgs).items():
        entries.append(archive_group(group, dest, tag, mask))
    update_index(dest, entries)
    for e in entries:
        print("    - %s/%s：%d 条 -> %s（脱敏 %d 处）" % (
            PLATFORM_CN.get(e["platform"], e["platform"]), e["conv_name"],
            e["message_count"], e["path"], e["masked_hits"]))
    print("[+] 归档完成：%s（%d 个会话包）" % (dest, len(entries)))
    return entries


def selftest():
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "chat_unified.jsonl")
        msgs = [
            {"platform": "wechat", "conv_id": "c1", "conv_name": "小明", "msg_id": "wx:1",
             "ts": "2026-01-01T12:00:00+08:00", "sender": "小明", "sender_id": "u1",
             "is_me": False, "type": "text", "content": "我电话 13800138000，身份证 110101199001011234",
             "media": {}, "meta": {}},
            {"platform": "douyin", "conv_id": "c2", "conv_name": "小红", "msg_id": "dy:1",
             "ts": "2026-01-02T12:00:00+08:00", "sender": "小红", "sender_id": "u2",
             "is_me": False, "type": "text", "content": "在吗", "media": {}, "meta": {}},
        ]
        with open(src, "w", encoding="utf-8") as f:
            for m in msgs:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        dest = os.path.join(tmp, "kb", "10-Sources", "聊天记录")
        entries = archive(load_jsonl(src), dest, "20261207")
        assert len(entries) == 2
        assert os.path.isfile(os.path.join(dest, "_索引.json"))
        assert os.path.isfile(os.path.join(dest, "README.md"))
        assert os.path.isfile(os.path.join(dest, ".gitignore"))
        first = os.path.join(dest, entries[0]["path"], "messages.jsonl")
        assert os.path.isfile(first)
        text = open(first, "r", encoding="utf-8").read()
        assert "13800138000" not in text and "110101199001011234" not in text
        manifest = json.load(open(os.path.join(dest, entries[0]["path"], "manifest.json"), encoding="utf-8"))
        assert manifest["message_count"] == 1 and manifest["masked_hits"] >= 2
    print("SELFTEST PASS：双平台归档、脱敏、manifest、索引、README、.gitignore 全部通过")


def main(argv=None):
    ap = argparse.ArgumentParser(description="聊天记录归档到知识库（零依赖）")
    ap.add_argument("cmd", nargs="?", default="archive", choices=["archive", "selftest"])
    ap.add_argument("-i", "--input", help="chat_unified.jsonl")
    ap.add_argument("--dest", default=DEFAULT_DEST, help="归档根目录")
    ap.add_argument("--tag", default=datetime.now(CST).strftime("%Y%m%d"))
    ap.add_argument("--no-mask", action="store_true", help="关闭默认脱敏")
    args = ap.parse_args(argv)

    if args.cmd == "selftest":
        selftest()
        return 0
    if not args.input or not os.path.isfile(args.input):
        print("[-] 缺少 -i chat_unified.jsonl")
        return 2
    return 0 if archive(load_jsonl(args.input), args.dest, args.tag, not args.no_mask) else 1


if __name__ == "__main__":
    sys.exit(main())
