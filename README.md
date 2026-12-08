# 人物概率预测工作流

把聊天记录转成可计算的数字人模型：数据接入 → 证据分级 → 数字人建模 → 概率预测 → 对话模拟 → 交付验收。

## 仓库内容

| 路径 | 说明 |
|---|---|
| `00_技能包规范_产物分离.md` ~ `10_数字人建模与预测规范.md` | 11 份分层规范（数据层 / 分析层 / 管控层 / 模型层 / 交付层） |
| `SKILL.md` / `README.md` / `CHANGELOG.md` | 技能定义、总说明、变更记录 |
| `tools/` | 8 个核心脚本（导入、归档、数字人、概率模型、对话引擎、质量门） |
| `examples/` | 3 份输入示例 |
| `一键开工.bat` | 一键开工入口 |

## 未包含的内容

| 目录 | 原因 |
|---|---|
| `_self_work/` | 本人聊天数据与数字人产物（隐私，不公开） |
| `_work_cyh/` | 他人数据、虚拟环境与模型缓存（隐私 + 体积） |

请用**自己的**聊天导出数据按 `01_数据层_微信与抖音双通道.md` 生成同类目录。

## 安装

```bash
pip install -r requirements.txt
```

## 使用

```bash
python tools/import_chat.py --help      # 导入聊天记录
python tools/archive_chat.py --help     # 归档并脱敏
python tools/digital_twin.py --help     # 生成数字人档案
python tools/prob_model.py --help       # 概率预测
python tools/persona_engine.py --help   # 对话模拟
python tools/gate_check.py              # 质量门自检
```

示例输入见 `examples/`。

## 隐私与合规

- 本仓库**不含任何真实聊天记录**；`_self_work`、`_work_cyh` 已在 `.gitignore` 中忽略。
- `tools/archive_chat.py` 默认脱敏手机号、身份证号、私钥与 `api_key / token / password / cookie`。
- 请只处理本人数据，遵守相关法律法规与平台条款。

## 许可证

MIT，见 [LICENSE](LICENSE)。
