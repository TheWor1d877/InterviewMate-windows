"""M5 项目模式的界面侧控制器。

控制器只负责模式、双角色临时转写、上下文视图与一次性清空，不实现 M4 的
项目核心。M4 通过 :class:`ProjectCoreAdapter` 注入四个可选能力：

- ``capture_question`` / ``capture_answer``：项目模式的采集启停（F10 开始/结束采集）；
- ``context_text`` / ``clear_context``：读取与清空 M4 维护的项目上下文。

没有适配器时模式切换、上下文视图照样工作，捕获动作返回 ``unavailable``。
所有动作都是同步改状态、发布完整快照；耗时代理在调用方的后台任务里执行。
"""

from __future__ import annotations

import inspect
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from app.core.event_bus import EventBus
from app.core.project_events import (
    PROJECT_CHANGED_EVENT,
    ProjectChanged,
    ProjectSnapshot,
    TranscriptEntry,
    TranscriptRole,
)

__all__ = [
    "ProjectCoreAdapter",
    "ProjectModeController",
    "RESULT_UNAVAILABLE",
    "RESULT_OK",
]


RESULT_OK = "ok"
RESULT_UNAVAILABLE = "unavailable"

AsyncAction = Callable[[], Awaitable[Any]]


@dataclass(frozen=True)
class ProjectCoreAdapter:
    """M4 项目核心的可选接入点。

    回调可以是同步函数或协程函数。M4 只需实现自己的窗口捕获与上下文管理，
    不需要依赖 Textual、socket 或本控制器。
    """

    capture_question: AsyncAction | None = None
    capture_answer: AsyncAction | None = None
    context_text: Callable[[], Any] | None = None
    clear_context: AsyncAction | None = None


class ProjectModeController:
    """项目模式状态机与 M4 核心适配器。"""

    def __init__(
        self,
        bus: EventBus | None = None,
        adapter: ProjectCoreAdapter | None = None,
    ) -> None:
        self._bus = bus
        self._adapter = adapter
        self._project_mode = False
        self._context_view = False
        self._entries: list[TranscriptEntry] = []
        self._partials: dict[str, str] = {"question": "", "answer": ""}
        self._context = ""
        self._pending_image = ""

    @property
    def project_mode(self) -> bool:
        """当前是否处于项目模式。"""
        return self._project_mode

    @property
    def context_view(self) -> bool:
        """当前是否显示上下文视图。"""
        return self._context_view

    def snapshot(self) -> ProjectSnapshot:
        """返回完整状态快照。"""
        context = self._context
        if self._adapter is not None and self._adapter.context_text is not None:
            try:
                value = self._adapter.context_text()
                if inspect.isawaitable(value):
                    # 读取上下文可能是异步的，由 refresh_context 负责；这里只展示缓存。
                    value = None
                if isinstance(value, str):
                    context = value
            except Exception:
                context = self._context
        return ProjectSnapshot(
            project_mode=self._project_mode,
            context_view=self._context_view,
            entries=list(self._entries),
            partials=dict(self._partials),
            context=context,
            pending_image=self._pending_image,
        )

    def set_event_bus(self, bus: EventBus | None) -> None:
        """接入界面事件总线，不重置已有日志。"""
        self._bus = bus

    def set_adapter(self, adapter: ProjectCoreAdapter | None) -> None:
        """挂载或替换 M4 适配器，不重置已有日志。"""
        self._adapter = adapter

    def toggle_project_mode(self) -> dict[str, Any]:
        """F9：切换项目模式。"""
        self._project_mode = not self._project_mode
        self._changed("project-mode-toggle")
        return {"result": RESULT_OK, "project_mode": self._project_mode}

    def toggle_context_view(self) -> dict[str, Any]:
        """开关上下文视图，只由界面的「查看当前上下文」按钮触发。"""
        self._context_view = not self._context_view
        self._changed("context-view-toggle")
        return {"result": RESULT_OK, "context_view": self._context_view}

    def clear_context(self) -> dict[str, Any]:
        """清空当前上下文视图与缓存，不删除历史转写日志。"""
        self._context = ""
        self._changed("context-clear")
        return {"result": RESULT_OK, "context_cleared": True}

    def set_pending_image(self, data_url: str) -> None:
        """记下待发送的截图，上下文视图按它显示尺寸与缩略图。

        :param data_url: 图片的 data URL。
        """
        self._pending_image = data_url
        self._changed("pending-image-set")

    def clear_pending_image(self) -> None:
        """清掉待发送的截图，提交、退出项目模式与清空上下文都走这里。"""
        if not self._pending_image:
            return
        self._pending_image = ""
        self._changed("pending-image-clear")

    def show_partial(self, role: TranscriptRole, text: str) -> None:
        """更新双角色临时转写；空文本清空该角色。"""
        if role not in ("question", "answer"):
            raise ValueError("role 必须是 question 或 answer")
        self._partials[role] = text.strip()
        self._changed(f"partial:{role}")

    def commit_transcript(self, role: TranscriptRole, text: str) -> bool:
        """确认一条转写并记进本次对话。"""
        stripped = text.strip()
        if role not in ("question", "answer") or not stripped:
            return False
        self._entries.append(
            TranscriptEntry(
                role=role,
                text=stripped,
                ts=time.time(),
            )
        )
        self._partials[role] = ""
        self._changed(f"transcript:{role}")
        return True

    async def capture(self, role: TranscriptRole) -> dict[str, Any]:
        """项目模式下捕获问题或回答窗口。"""
        callback = None
        if self._adapter is not None:
            callback = (
                self._adapter.capture_question
                if role == "question"
                else self._adapter.capture_answer
            )
        if callback is None:
            return {"result": RESULT_UNAVAILABLE, "role": role}
        result = callback()
        if inspect.isawaitable(result):
            result = await result
        return {"result": RESULT_OK, "role": role, "detail": result}

    async def clear_all(self) -> dict[str, Any]:
        """一次性清空：双角色转写、临时转写与项目上下文一起清掉。

        对话日志会话与 M4 维护的上下文由适配器的 ``clear_context`` 负责，
        清完只发布一次快照。
        """
        self._entries = []
        self._partials = {"question": "", "answer": ""}
        self._context = ""
        self._pending_image = ""
        detail: Any = None
        callback = self._adapter.clear_context if self._adapter is not None else None
        if callback is not None:
            detail = callback()
            if inspect.isawaitable(detail):
                detail = await detail
        self._changed("context-clear")
        return {"result": RESULT_OK, "detail": detail}

    async def refresh_context(self) -> None:
        """从 M4 刷新上下文文本并通知面板。"""
        if self._adapter is None or self._adapter.context_text is None:
            return
        value = self._adapter.context_text()
        if inspect.isawaitable(value):
            value = await value
        self._context = value if isinstance(value, str) else ""
        self._changed("context-refresh")

    def _changed(self, action: str) -> None:
        """同步发布完整快照；没有总线时只保留内部状态。"""
        if self._bus is None:
            return
        import asyncio

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        loop.create_task(
            self._bus.publish(
                ProjectChanged(ts=time.time(), snapshot=self.snapshot(), action=action)
            )
        )
