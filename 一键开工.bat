@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================================
echo        人物概率预测工作流 v2
echo ============================================================
echo.
echo  五层：数据 -^> 分析 -^> 管控 -^> 模型 -^> 交付
echo.
echo  正在打开三个上游工作流、成品目录与本技能包说明...
echo.

start "" "D:\UserFiles\Desktop\微信聊天提取工作流"
start "" "D:\UserFiles\Desktop\智囊团"
start "" "D:\UserFiles\Desktop\通用办公任务工作流_最终融合版"
start "" "D:\UserFiles\Desktop\人物概率预测成品"
start "" notepad "%~dp0README.md"

echo  已打开：
echo   1. 微信聊天提取工作流
echo   2. 智囊团
echo   3. 通用办公任务工作流_最终融合版
echo   4. 人物概率预测成品
echo   5. 本技能包 README
echo.
echo  下一步：按 README 第四节顺序执行。
echo  自检：python tools\prob_model.py selftest
echo        python tools\gate_check.py --selftest
echo.
pause
