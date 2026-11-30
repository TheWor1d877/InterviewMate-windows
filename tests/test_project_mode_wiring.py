"""M4/M5 主进程接线的 fake 后端集成测试。

Windows 侧 F9/F10/F11 由 AutoHotkey 经 socket 送到主进程，所以这里直接调
:meth:`MainState.project_action`，与 AHK 走同一条路：F9 只预加载两路引擎，
F10 只启停采集，F11 把对话上下文整体连同挂着的截图一起提交。
"""

from __future__ import annotations

import asyncio
from typing import Any

from app.core.event_bus import DialoguePartial, DialogueSentence, EventBus, now_ts
from app.dialogue.dialogue_log import ROLE_INTERVIEWER, ROLE_SELF, DialogueLog
from app.inputs.global_command import (
    ACTION_CONTEXT_CLEAR,
    ACTION_CONTEXT_VIEW_TOGGLE,
    ACTION_PROJECT_MIC_TOGGLE,
    ACTION_PROJECT_MODE_TOGGLE,
    ACTION_PROJECT_SEND_QUESTION,
)
from app.inputs.input_router import InputRouter
from app.main import MainState, assemble_project
from tests.test_ui_skeleton import make_config


class FakeApp:
    def __init__(self, bus: EventBus) -> None:
        self.bus = bus
        self.manager: Any = None
        self.acks: list[str] = []
        self.questions: list[str] = []
        self.screenshot_questions = 0
        self.statuses: list[dict[str, Any]] = []
        self.hints: list[str] = []

    def attach_project_controller(self, controller: Any) -> None:
        self.project = controller

    def attach_project_actions(
        self,
        toggle_mode: Any,
        mic_toggle: Any,
        send_question: Any,
        screenshot: Any = None,
    ) -> None:
        self.toggle_mode = toggle_mode
        self.mic_toggle = mic_toggle
        self.send_question = send_question
        self.screenshot = screenshot

    def acknowledge_action(self, action: str) -> None:
        self.acks.append(action)

    def show_question(self, text: str) -> None:
        self.questions.append(text)

    def show_screenshot_question(self) -> None:
        self.screenshot_questions += 1

    async def publish_status(self, **fields: Any) -> None:
        self.statuses.append(dict(fields))

    async def publish_hint(self, hint: str) -> None:
        self.hints.append(hint)


class FakeManager:
    def __init__(self) -> None:
        self.submissions: list[tuple[str, str]] = []
        self.images: list[str | None] = []
        self.query_texts: list[str] = []
        self.project_modes: list[bool] = []

    def set_project_mode(self, enabled: bool) -> None:
        self.project_modes.append(bool(enabled))

    async def submit_text(
        self,
        text: str,
        image_data_url: str | None = None,
        *,
        dialogue_context: str | None = None,
        query_text: str | None = None,
    ) -> None:
        self.submissions.append((text, dialogue_context or ""))
        self.images.append(image_data_url)
        self.query_texts.append(query_text or "")

    async def reanalyze(self) -> None:
        self.submissions.append(("reanalyze", ""))


class FakeDualStreamCore:
    """可控制预加载与双流启停的后端。"""

    def __init__(self) -> None:
        self.preloaded = False
        self.running = False
        self.starts = 0
        self.stops = 0

    def is_preloaded(self) -> bool:
        return self.preloaded

    def is_running(self) -> bool:
        return self.running

    async def preload(self) -> None:
        self.preloaded = True

    async def start(self) -> None:
        self.starts += 1
        self.running = True

    async def stop(self) -> str:
        self.stops += 1
        self.running = False
        return ""


async def _spin() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


def _assemble(
    tmp_path: Any,
) -> tuple[MainState, FakeApp, FakeManager, FakeDualStreamCore, DialogueLog, EventBus]:
    bus = EventBus()
    app = FakeApp(bus)
    manager = FakeManager()
    core = FakeDualStreamCore()
    log = DialogueLog(tmp_path / "dialogues")
    state = MainState()
    state.attach_app(app)
    assemble_project(
        make_config(), app, manager, state=state, bus=bus, core=core, dialogue_log=log
    )
    return state, app, manager, core, log, bus


async def test_f9_preload_then_f10_starts_and_stops_capture(tmp_path: Any) -> None:
    """F9 只预加载，F10 第一次开始采集、第二次只停采集，不提交。"""
    state, app, manager, core, log, bus = _assemble(tmp_path)

    await state.project_action(ACTION_PROJECT_MODE_TOGGLE)
    assert state.project.project_mode
    assert core.preloaded and not core.running
    assert not state.audio_on
    assert state.status_payload()["audio"] == "off"
    assert app.statuses[-1]["hint"] == "项目模式：按 F10 开始采集"

    first = await state.project_action(ACTION_PROJECT_MIC_TOGGLE)
    assert first["result"] == "started"
    assert core.running
    assert state.audio_on
    assert state.status_payload()["audio"] == "on"
    assert manager.submissions == []
    assert app.statuses[-1]["hint"] == "采集中，再按 F10 结束，F11 发送"

    log.append(ROLE_INTERVIEWER, "先介绍项目背景。")
    log.append(ROLE_SELF, "项目使用分区存储。")
    await bus.publish(
        DialoguePartial(ts=now_ts(), role=ROLE_INTERVIEWER, text="临时问题")
    )
    await _spin()
    assert state.project.snapshot().partials["question"] == "临时问题"
    await bus.publish(
        DialogueSentence(ts=now_ts(), role=ROLE_INTERVIEWER, text="先介绍项目背景。")
    )
    await bus.publish(
        DialogueSentence(ts=now_ts(), role=ROLE_SELF, text="项目使用分区存储。")
    )
    await _spin()

    snapshot = state.project.snapshot()
    assert [entry.role for entry in snapshot.entries] == ["question", "answer"]

    second = await state.project_action(ACTION_PROJECT_MIC_TOGGLE)
    assert second["result"] == "stopped"
    assert not core.running
    assert not state.audio_on
    assert state.status_payload()["audio"] == "off"
    assert manager.submissions == []
    assert app.statuses[-1]["hint"] == "已停止采集，按 F11 发送"

    await state.project_action(ACTION_PROJECT_MODE_TOGGLE)
    assert not state.project.project_mode and not core.running


async def test_context_clear_resets_logs_and_context(tmp_path: Any) -> None:
    """清空上下文：转写清空、日志封存重开、上下文缓存清掉。"""
    state, _app, _manager, _core, log, _bus = _assemble(tmp_path)
    await state.project_action(ACTION_PROJECT_MODE_TOGGLE)
    state.project.commit_transcript("answer", "要清掉的转写")
    log.append(ROLE_SELF, "日志也要封存")
    first_session = log.session_id
    await state.project_action(ACTION_CONTEXT_CLEAR)
    assert "日志也要封存" in (
        tmp_path / "dialogues" / f"{first_session}.md"
    ).read_text(encoding="utf-8")
    assert log.session_id != first_session
    assert (tmp_path / "dialogues" / f"{first_session}.md").exists()

    snapshot = state.project.snapshot()
    assert snapshot.entries == []
    assert snapshot.context == ""


async def test_f10_reanalyzes_outside_project_mode(tmp_path: Any) -> None:
    state, app, manager, _core, _log, _bus = _assemble(tmp_path)
    app.manager = manager
    result = await state.project_action(ACTION_CONTEXT_VIEW_TOGGLE)
    assert result["action"] == "reanalyze"
    assert manager.submissions[-1][0] == "reanalyze"

    # F10 在普通模式下也走重新分析
    result = await state.project_action(ACTION_PROJECT_MIC_TOGGLE)
    assert result["action"] == "reanalyze"
    assert manager.submissions[-1][0] == "reanalyze"


async def test_project_mic_toggle_stop_submits_nothing_without_sentences(
    tmp_path: Any,
) -> None:
    """没有句子时 F10 第二次按下也只停采集，不提交、不写空提示。"""
    state, app, manager, core, _log, _bus = _assemble(tmp_path)
    await state.project_action(ACTION_PROJECT_MODE_TOGGLE)

    first = await state.project_action(ACTION_PROJECT_MIC_TOGGLE)
    assert first["result"] == "started"
    result = await state.project_action(ACTION_PROJECT_MIC_TOGGLE)

    assert result["result"] == "stopped"
    assert manager.submissions == []
    assert not core.running
    assert not state.audio_on
    assert app.statuses[-1]["hint"] == "已停止采集，按 F11 发送"


async def test_project_send_question_submits_full_context(tmp_path: Any) -> None:
    """F11 整体提交对话上下文：无问题文本、不补问题标记行。"""
    state, app, manager, _core, log, _bus = _assemble(tmp_path)
    await state.project_action(ACTION_PROJECT_MODE_TOGGLE)
    log.append(ROLE_INTERVIEWER, "上一句面试官的话。")

    result = await state.project_action(ACTION_PROJECT_SEND_QUESTION)

    assert result["result"] == "ok"
    # 问题字段为空：没有单独的问题文本
    assert manager.submissions[0][0] == ""
    # 上下文整体进对话上下文，按段渲染带角色标签与段时间戳
    context = manager.submissions[0][1]
    assert "[面试官] 上一句面试官的话。" in context

    # 取材 query 是面试官发言拼接
    assert manager.query_texts[0] == "上一句面试官的话。"
    # 右栏题面显示取材文本
    assert app.questions[-1] == "上一句面试官的话。"
    # 不再补 **[问题]** 标记行
    assert log.full_text.count("**[问题]**") == 0


async def test_project_send_question_query_excludes_self_lines(tmp_path: Any) -> None:
    """取材 query 只含面试官发言，我的话不进分类与检索取材。"""
    state, _app, manager, _core, log, _bus = _assemble(tmp_path)
    await state.project_action(ACTION_PROJECT_MODE_TOGGLE)
    log.append(ROLE_INTERVIEWER, "先说一句面试官的话。")
    log.append(ROLE_SELF, "我自己的话不算取材。")

    result = await state.project_action(ACTION_PROJECT_SEND_QUESTION)

    assert result["result"] == "ok"
    assert manager.submissions[0][0] == ""
    context = manager.submissions[0][1]
    # 上下文整体提交，两段话都在
    assert "[面试官] 先说一句面试官的话。" in context
    assert "[我] 我自己的话不算取材。" in context
    # 取材只有面试官的话
    assert manager.query_texts[0] == "先说一句面试官的话。"
    assert log.full_text.count("**[问题]**") == 0


async def test_project_send_question_resets_query_after_submit(
    tmp_path: Any,
) -> None:
    """F11 提交发出即重置取材起点：下一轮只取新发言。"""
    state, _app, manager, _core, log, _bus = _assemble(tmp_path)
    await state.project_action(ACTION_PROJECT_MODE_TOGGLE)
    log.append(ROLE_INTERVIEWER, "第一道题是什么？")
    log.append(ROLE_INTERVIEWER, "第一道题的补充。")

    await state.project_action(ACTION_PROJECT_SEND_QUESTION)
    assert manager.query_texts[0] == "第一道题是什么？第一道题的补充。"

    log.append(ROLE_INTERVIEWER, "第二道题怎么答？")
    await state.project_action(ACTION_PROJECT_SEND_QUESTION)

    assert manager.query_texts[1] == "第二道题怎么答？"
    assert len(manager.submissions) == 2


async def test_project_send_question_stops_capture_first(tmp_path: Any) -> None:
    """采集中按 F11 先停采集并冲刷，再整体提交上下文。"""
    state, _app, manager, core, log, _bus = _assemble(tmp_path)
    await state.project_action(ACTION_PROJECT_MODE_TOGGLE)
    await state.project_action(ACTION_PROJECT_MIC_TOGGLE)
    assert core.running and state.audio_on
    log.append(ROLE_INTERVIEWER, "采集中说出的一句。")

    result = await state.project_action(ACTION_PROJECT_SEND_QUESTION)

    assert result["result"] == "ok"
    assert not core.running
    assert core.stops == 1
    assert not state.audio_on
    assert manager.submissions[0][0] == ""
    assert "[面试官] 采集中说出的一句。" in manager.submissions[0][1]


async def test_project_send_question_unavailable_without_sentence_or_image(
    tmp_path: Any,
) -> None:
    """日志里没有句子也没有图时 F11 返回 unavailable，不写提示位。"""
    state, app, manager, _core, _log, _bus = _assemble(tmp_path)
    await state.project_action(ACTION_PROJECT_MODE_TOGGLE)
    hints_before = len(app.hints)

    result = await state.project_action(ACTION_PROJECT_SEND_QUESTION)

    assert result == {"result": "unavailable", "text": "", "source": "log"}
    assert manager.submissions == []
    assert len(app.hints) == hints_before


async def test_project_send_question_unavailable_outside_project_mode(
    tmp_path: Any,
) -> None:
    """普通模式下 F11 不可用，不提交任何东西。"""
    state, _app, manager, _core, log, _bus = _assemble(tmp_path)
    log.append(ROLE_INTERVIEWER, "普通模式下的一句面试官的话。")

    result = await state.project_action(ACTION_PROJECT_SEND_QUESTION)

    assert result["result"] == "unavailable"
    assert manager.submissions == []


async def test_project_action_acknowledges_before_running(tmp_path: Any) -> None:
    """触发项目动作时先记 ACK，界面据此提示已接受。"""
    state, app, _manager, _core, _log, _bus = _assemble(tmp_path)

    await state.project_action(ACTION_PROJECT_MODE_TOGGLE)

    assert app.acks == [ACTION_PROJECT_MODE_TOGGLE]


async def test_screenshot_and_voice_final_text_merge_once() -> None:
    submissions: list[tuple[str, str | None]] = []

    async def submit(text: str, image: str | None) -> None:
        submissions.append((text, image))

    router = InputRouter(submit)
    router.voice_session_started()
    await router.route_screenshot("data:image/png;base64,AAAA")
    await router.route_voice("最终录音文本")
    assert submissions == [("最终录音文本", "data:image/png;base64,AAAA")]


async def test_project_start_exception_rolls_back_ui(tmp_path: Any) -> None:
    state, app, manager, core, log, bus = _assemble(tmp_path)
    core.preload = lambda: _raise_preload()
    state.audio_on = False
    try:
        await state.project_action(ACTION_PROJECT_MODE_TOGGLE)
    except RuntimeError:
        pass
    else:
        raise AssertionError("preload 异常应向上报告")
    assert not state.project.project_mode
    assert not state.audio_on and not core.running


async def _raise_preload() -> None:
    raise RuntimeError("boom")


async def _no_preload() -> None:
    """预加载什么都没做：模拟两路引擎都没起来。"""
    return None


async def test_project_two_stream_failure_restores_ui(tmp_path: Any) -> None:
    state, app, manager, core, log, bus = _assemble(tmp_path)
    core.preload = lambda: _no_preload()
    result = await state.project_action(ACTION_PROJECT_MODE_TOGGLE)
    assert result["result"] == "error"
    assert not state.project.project_mode and not state.audio_on
    assert state.asr_state == "error"
    assert state.status_payload()["audio"] == "off"


async def test_project_mode_toggles_manager_through_enter_and_exit(tmp_path: Any) -> None:
    """进项目模式同步 True 给问题管理器，退出再同步 False。"""
    state, _app, manager, _core, _log, _bus = _assemble(tmp_path)
    assert manager.project_modes == [False]

    await state.project_action(ACTION_PROJECT_MODE_TOGGLE)
    assert state.project.project_mode
    assert manager.project_modes[-1] is True

    await state.project_action(ACTION_PROJECT_MODE_TOGGLE)
    assert not state.project.project_mode
    assert manager.project_modes[-1] is False


async def test_project_mode_failure_syncs_manager_back_to_normal(tmp_path: Any) -> None:
    """两路引擎没起来要回滚项目模式，问题管理器也跟着回到普通模式。"""
    state, _app, manager, core, _log, _bus = _assemble(tmp_path)
    core.preload = lambda: _no_preload()

    result = await state.project_action(ACTION_PROJECT_MODE_TOGGLE)

    assert result["result"] == "error"
    assert not state.project.project_mode
    assert manager.project_modes[-1] is False


async def test_project_mode_skips_manager_without_setter(tmp_path: Any) -> None:
    """问题管理器没有同步接口时按防御式跳过，不影响进入项目模式。"""
    bus = EventBus()
    app = FakeApp(bus)
    core = FakeDualStreamCore()
    log = DialogueLog(tmp_path / "dialogues")
    state = MainState()
    state.attach_app(app)
    assemble_project(
        make_config(), app, object(), state=state, bus=bus, core=core, dialogue_log=log
    )

    result = await state.project_action(ACTION_PROJECT_MODE_TOGGLE)

    assert result["result"] == "ok"
    assert state.project.project_mode


# ----------------------------------------------------------------------
# 项目模式截图：一律挂到待发送项，F11 一起提交；普通模式立即提交
# ----------------------------------------------------------------------
IMAGE_DATA_URL = "data:image/png;base64,BBBB"


class FakeScreenshotManager:
    """假截图管理器：挂图走 capture_image，独立提交走 capture_and_submit。"""

    backend_name = "fake"

    def __init__(self, image: str | None = IMAGE_DATA_URL) -> None:
        self.image = image
        self.capture_image_calls = 0
        self.submit_calls = 0

    async def capture_image(self) -> str | None:
        self.capture_image_calls += 1
        return self.image

    async def capture_and_submit(self) -> bool:
        self.submit_calls += 1
        return True


async def test_project_screenshot_attaches_and_sends_on_f11(tmp_path: Any) -> None:
    """F7 只挂图不提交，F11 提交最后一句时把图一起带上。"""
    state, app, manager, _core, log, _bus = _assemble(tmp_path)
    shots = FakeScreenshotManager()
    state.set_screenshot_manager(shots)  # type: ignore[arg-type]
    await state.project_action(ACTION_PROJECT_MODE_TOGGLE)
    log.append(ROLE_INTERVIEWER, "这个项目如何保证一致性？")

    result = await state.capture_screenshot()

    assert result["captured"] is True
    # Windows 侧截图后端名照旧回给调用方
    assert result["provider"] == "fake"
    assert shots.capture_image_calls == 1
    assert shots.submit_calls == 0
    assert manager.submissions == []
    assert app.statuses[-1]["hint"] == "截图已挂上，按 F11 发送"
    assert app.screenshot_questions == 0
    # 快照里带着待发送的图，上下文视图据此画缩略图
    assert state.project.snapshot().pending_image == IMAGE_DATA_URL

    await state.project_action(ACTION_PROJECT_SEND_QUESTION)

    assert manager.submissions[0][0] == ""
    assert manager.images[0] == IMAGE_DATA_URL
    assert manager.query_texts[0] == "这个项目如何保证一致性？"
    assert app.questions[-1] == "这个项目如何保证一致性？"
    assert state._project_chain.question_image == ""
    # 图被消费后快照里不再挂着
    assert state.project.snapshot().pending_image == ""


async def test_project_screenshot_only_submits_on_f11_without_sentence(
    tmp_path: Any,
) -> None:
    """只有图没有文字时 F11 按纯截图提交，结果为 ok 而不是 unavailable。"""
    state, app, manager, _core, _log, _bus = _assemble(tmp_path)
    state.set_screenshot_manager(FakeScreenshotManager())  # type: ignore[arg-type]
    await state.project_action(ACTION_PROJECT_MODE_TOGGLE)

    await state.capture_screenshot()
    result = await state.project_action(ACTION_PROJECT_SEND_QUESTION)

    assert result["result"] == "ok"
    assert manager.submissions[0][0] == ""
    assert manager.images[0] == IMAGE_DATA_URL
    assert app.screenshot_questions == 1
    assert state.project.snapshot().pending_image == ""


async def test_screenshot_submits_immediately_outside_project_mode(
    tmp_path: Any,
) -> None:
    """普通模式 F7 保持独立提交，不挂到待发送项。"""
    state, app, manager, _core, _log, _bus = _assemble(tmp_path)
    shots = FakeScreenshotManager()
    state.set_screenshot_manager(shots)  # type: ignore[arg-type]

    result = await state.capture_screenshot()

    assert result["captured"] is True
    assert shots.submit_calls == 1
    assert shots.capture_image_calls == 0
    assert manager.submissions == []
    assert state.project.snapshot().pending_image == ""
    assert app.screenshot_questions == 1


async def test_stopping_project_drops_attached_screenshot(tmp_path: Any) -> None:
    """退出项目模式与清空上下文都丢弃未提交的图。"""
    state, _app, manager, core, _log, _bus = _assemble(tmp_path)
    state.set_screenshot_manager(FakeScreenshotManager())  # type: ignore[arg-type]
    await state.project_action(ACTION_PROJECT_MODE_TOGGLE)
    await state.capture_screenshot()
    assert state._project_chain.question_image == IMAGE_DATA_URL
    assert state.project.snapshot().pending_image == IMAGE_DATA_URL

    await state.project_action(ACTION_PROJECT_MODE_TOGGLE)

    assert state._project_chain.question_image == ""
    assert state.project.snapshot().pending_image == ""
    assert manager.submissions == []
    assert not core.running

    await state.project_action(ACTION_PROJECT_MODE_TOGGLE)
    await state.capture_screenshot()
    assert state.project.snapshot().pending_image == IMAGE_DATA_URL
    await state.project_action(ACTION_CONTEXT_CLEAR)

    assert state._project_chain.question_image == ""
    assert state.project.snapshot().pending_image == ""
    assert manager.submissions == []
