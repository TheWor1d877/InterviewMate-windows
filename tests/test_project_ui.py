"""项目模式复用主界面的 UI 测试。

覆盖《3-文本输入与流式回答》终端界面一节的项目模式形态：

- 项目模式隐藏输入框、在同一位置显示按钮条；
- 点「查看上下文」在内容区显示上下文视图，点「返回」回到两栏；
- 上下文视图只渲染模型上下文，不出现已确认日志与轮次；
- 上下文视图在挂着待发送截图时先画尺寸与半块字符缩略图，图片被消费后消失；
- F10 开始/结束本题不影响上下文视图；
- 按钮把动作接到装配层给的回调上。

测试用 Textual 的 ``run_test()`` 无头驱动，配置在文件内显式构造。
"""

from __future__ import annotations

import base64
from io import BytesIO
from typing import Any

from PIL import Image
from textual.widgets import Button

from app.inputs.project_controller import ProjectCoreAdapter, ProjectModeController
from app.ui.app import InterviewMateApp
from app.ui.panels.input_panel import QuestionInputPanel
from app.ui.panels.project_mode import (
    ProjectActionBar,
    ProjectContextView,
    ProjectTranscriptPanel,
)
from tests.test_ui_skeleton import NARROW_WIDTH, WIDE_WIDTH, make_config


def _png_data_url(width: int, height: int) -> str:
    """现生成一张左深右浅的 PNG，转成 data URL 供缩略图用。"""
    image = Image.new("RGB", (width, height), (10, 20, 30))
    image.paste((200, 150, 40), (width // 2, 0, width, height))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")



async def _settle(pilot: Any) -> None:
    """让事件总线的快照发布与后台动作跑完，不引入固定等待。"""
    for _ in range(3):
        await pilot.pause()


async def _enter_project_mode(app: InterviewMateApp, pilot: Any) -> None:
    """进入项目模式并等界面刷到新形态。"""
    app.project.toggle_project_mode()
    await _settle(pilot)


async def test_project_mode_shows_action_bar_and_hides_input() -> None:
    """项目模式隐藏输入框、显示两个按钮，退出后还原。"""
    app = InterviewMateApp(config=make_config())
    async with app.run_test(size=(WIDE_WIDTH, 30)) as pilot:
        await _settle(pilot)
        assert app.query_one(QuestionInputPanel).display is True
        assert app.query_one(ProjectActionBar).display is False

        await _enter_project_mode(app, pilot)
        assert app.query_one(QuestionInputPanel).display is False
        assert app.query_one(ProjectActionBar).display is True
        labels = [
            str(button.label)
            for button in app.query_one(ProjectActionBar).query(Button)
        ]
        assert labels == ["清空上下文", "查看上下文"]
        assert [button.id for button in app.query_one(ProjectActionBar).query(Button)] == [
            "project-clear-context",
            "project-context-toggle",
        ]
        # 临时转写只有状态栏下方那一处，项目模式不新增第二处
        assert app.query_one("#status-bar").query_one("#voice-text") is not None

        app.project.toggle_project_mode()
        await _settle(pilot)
        assert app.query_one(QuestionInputPanel).display is True
        assert app.query_one(ProjectActionBar).display is False


async def test_context_view_replaces_content_columns() -> None:
    """点「查看当前上下文」显示上下文视图，点「返回」回到两栏。"""
    app = InterviewMateApp(config=make_config())
    async with app.run_test(size=(WIDE_WIDTH, 30)) as pilot:
        await _enter_project_mode(app, pilot)
        assert app.query_one("#content-columns").display is True
        assert app.query_one(ProjectContextView).display is False

        await pilot.click("#project-context-toggle")
        await _settle(pilot)
        assert app.project.context_view is True
        assert app.query_one("#content-columns").display is False
        assert app.query_one(ProjectContextView).display is True
        heading = app.query_one("#project-context-heading")
        assert [button.id for button in heading.query(Button)] == ["project-context-back"]
        assert heading.query_one("#project-context-back").region.right >= (
            heading.region.right - heading.region.width // 2
        )

        await pilot.click("#project-context-back")
        await _settle(pilot)
        assert app.project.context_view is False
        assert app.query_one("#content-columns").display is True
        assert app.query_one(ProjectContextView).display is False


async def test_context_view_renders_model_context_only() -> None:
    """上下文视图只显示模型上下文，不出现轮次与已确认日志。"""
    app = InterviewMateApp(config=make_config())
    async with app.run_test(size=(WIDE_WIDTH, 30)) as pilot:
        app.project.set_adapter(
            ProjectCoreAdapter(context_text=lambda: "项目上下文内容")
        )
        app.project.commit_transcript("question", "什么是闭包？")
        app.project.show_partial("answer", "临时回答")
        await _enter_project_mode(app, pilot)
        app.project.toggle_context_view()
        await _settle(pilot)

        plain = app.query_one(ProjectTranscriptPanel).render().plain
        assert "项目上下文内容" in plain
        assert "已确认日志" not in plain
        assert "第 1 轮" not in plain
        assert "什么是闭包？" not in plain
        assert "临时回答" not in plain


async def test_context_view_shows_placeholder_without_context() -> None:
    """没有上下文时只给一句占位。"""
    app = InterviewMateApp(config=make_config())
    async with app.run_test(size=(WIDE_WIDTH, 30)) as pilot:
        await _enter_project_mode(app, pilot)
        app.project.toggle_context_view()
        await _settle(pilot)

        plain = app.query_one(ProjectTranscriptPanel).render().plain
        assert plain == "暂无项目上下文"


async def test_context_view_shows_pending_screenshot_thumbnail() -> None:
    """挂着待发送截图时顶部给尺寸行与 40 列半块字符缩略图，其后才是上下文。

    用例跑在 80 字宽窗口里，顺带证明 40 列缩略图在窄窗口也放得下。
    """
    app = InterviewMateApp(config=make_config())
    async with app.run_test(size=(NARROW_WIDTH, 30)) as pilot:
        app.project.set_adapter(
            ProjectCoreAdapter(context_text=lambda: "项目上下文内容")
        )
        await _enter_project_mode(app, pilot)
        app.project.toggle_context_view()
        await _settle(pilot)
        app.project.set_pending_image(_png_data_url(80, 40))
        await _settle(pilot)

        panel = app.query_one(ProjectTranscriptPanel)
        rendered = panel.render()
        plain = rendered.plain

        assert "待发送截图" in plain
        assert "80×40" in plain
        assert "PNG" in plain
        assert "▀" in plain
        assert "项目上下文内容" in plain
        # 缩略图在上下文文本上方，中间空一行
        assert plain.index("▀") < plain.index("项目上下文内容")
        assert "\n\n项目上下文内容" in plain
        # 固定 40 列，80×40 的图按比例是 10 个字符行
        rows = [line for line in plain.splitlines() if "▀" in line]
        assert len(rows) == 10
        assert all(line.count("▀") == 40 for line in rows)
        # 80 字宽窗口里能放下 40 列，不折行
        assert panel.content_size.width >= 40
        # 每格用 fg on bg 的两色样式，颜色来自图片像素
        assert any("#" in span.style for span in rendered.spans)


async def test_context_view_drops_thumbnail_after_image_cleared() -> None:
    """图片被消费后区块消失，只剩上下文文本。"""
    app = InterviewMateApp(config=make_config())
    async with app.run_test(size=(WIDE_WIDTH, 30)) as pilot:
        app.project.set_adapter(
            ProjectCoreAdapter(context_text=lambda: "项目上下文内容")
        )
        await _enter_project_mode(app, pilot)
        app.project.toggle_context_view()
        app.project.set_pending_image(_png_data_url(80, 40))
        await _settle(pilot)
        assert "待发送截图" in app.query_one(ProjectTranscriptPanel).render().plain

        app.project.clear_pending_image()
        await _settle(pilot)

        plain = app.query_one(ProjectTranscriptPanel).render().plain
        assert "待发送截图" not in plain
        assert "▀" not in plain
        assert plain == "项目上下文内容"


async def test_pending_screenshot_falls_back_when_image_broken() -> None:
    """图片解不出来时降级成一行提示，上下文照常显示。"""
    app = InterviewMateApp(config=make_config())
    async with app.run_test(size=(WIDE_WIDTH, 30)) as pilot:
        app.project.set_adapter(
            ProjectCoreAdapter(context_text=lambda: "项目上下文内容")
        )
        await _enter_project_mode(app, pilot)
        app.project.toggle_context_view()
        app.project.set_pending_image("data:image/png;base64,bm90LWFuLWltYWdl")
        await _settle(pilot)

        plain = app.query_one(ProjectTranscriptPanel).render().plain
        assert "[截图] 已挂到待发送项" in plain
        assert "▀" not in plain
        assert "项目上下文内容" in plain


def test_pending_image_travels_in_snapshot() -> None:
    """控制器把待发送截图带进快照，清掉后回到空串。"""
    controller = ProjectModeController()
    assert controller.snapshot().pending_image == ""

    controller.set_pending_image("data:image/png;base64,AAAA")
    assert controller.snapshot().pending_image == "data:image/png;base64,AAAA"

    controller.clear_pending_image()
    assert controller.snapshot().pending_image == ""


async def test_mic_toggle_keeps_context_view() -> None:
    """F10 开始/结束本题不碰上下文视图。"""
    app = InterviewMateApp(config=make_config())
    async with app.run_test(size=(WIDE_WIDTH, 30)) as pilot:
        await _enter_project_mode(app, pilot)
        await pilot.click("#project-context-toggle")
        await _settle(pilot)
        assert app.project.context_view is True

        app.action_project_mic_toggle()
        await _settle(pilot)

        assert app.project.context_view is True
        assert app.query_one(ProjectContextView).display is True


async def test_project_mode_button_path_ignores_global_ownership() -> None:
    """按钮路径不受全局热键短路，Textual F9 路径仍被短路。"""
    app = InterviewMateApp(config=make_config())
    calls: list[str] = []

    async def toggle_mode() -> dict[str, Any]:
        calls.append("toggle")
        return app.project.toggle_project_mode()

    async with app.run_test(size=(WIDE_WIDTH, 30)) as pilot:
        app.attach_project_actions(
            toggle_mode,
            lambda: None,
            lambda: None,
        )
        await _enter_project_mode(app, pilot)
        app.mark_global_hotkeys_active()
        app.action_project_mode_toggle()
        await _settle(pilot)
        assert calls == []
        app.action_project_mode_toggle(check_global=False)
        await _settle(pilot)

    assert calls == ["toggle"]
    assert app.project.project_mode is False


async def test_clear_context_button_clears_entries_and_context() -> None:
    """点「清空上下文」把转写、临时转写与上下文一起清掉。"""
    app = InterviewMateApp(config=make_config())
    calls: list[str] = []
    original_clear = app.project.clear_all

    async def clear_all() -> dict[str, Any]:
        calls.append("clear-all")
        return await original_clear()

    app.project.clear_all = clear_all
    context = {"text": "项目上下文内容"}

    async def clear_context() -> dict[str, Any]:
        context["text"] = ""
        return {"result": "ok"}

    async with app.run_test(size=(WIDE_WIDTH, 30)) as pilot:
        await _enter_project_mode(app, pilot)
        app.project.set_adapter(
            ProjectCoreAdapter(
                context_text=lambda: context["text"],
                clear_context=clear_context,
            )
        )
        app.project.commit_transcript("question", "这一题的问题")
        app.project.show_partial("answer", "临时回答")
        await _settle(pilot)

        await pilot.click("#project-clear-context")
        await _settle(pilot)

        assert calls == ["clear-all"]
        snapshot = app.project.snapshot()
        assert snapshot.entries == []
        assert snapshot.partials == {"question": "", "answer": ""}
        assert snapshot.context == ""


async def test_voice_line_follows_partial_and_clears() -> None:
    """临时转写只落在状态栏下方一行：有临时结果时显示，清空上下文后一起清掉。"""
    app = InterviewMateApp(config=make_config())
    async with app.run_test(size=(WIDE_WIDTH, 30)) as pilot:
        await _enter_project_mode(app, pilot)
        panel = app.query_one("#status-bar").query_one("#voice-text")

        app.project.show_partial("question", "面试官正在说")
        await _settle(pilot)
        assert panel.display is True
        assert panel.text == "面试官正在说"

        await app.project.clear_all()
        await _settle(pilot)
        assert panel.display is False
        assert panel.text == ""


async def test_screenshot_in_project_mode_delegates_to_main_state() -> None:
    """项目模式下的 F7 交给主进程统一入口，界面不在这里直接提交截图。"""
    app = InterviewMateApp(config=make_config())
    async with app.run_test(size=(WIDE_WIDTH, 30)) as pilot:
        await _enter_project_mode(app, pilot)
        calls: list[str] = []

        async def screenshot() -> None:
            calls.append("screenshot")

        app.attach_project_actions(
            lambda: None, lambda: None, lambda: None, screenshot
        )
        app.action_screenshot()
        await _settle(pilot)
        assert calls == ["screenshot"]
