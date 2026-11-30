"""M5 项目模式的事件契约。

界面、全局热键与 M4 项目核心只通过这些快照事件交换状态。事件由
:class:`app.inputs.project_controller.ProjectModeController` 发布，M4 核心可以
订阅 ``project.changed`` 更新自己的会话，也可以直接调用控制器提供的动作。
本模块不放项目检索或转写算法，避免与 M4 核心重复实现。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.event_bus import Event

__all__ = [
    "PROJECT_CHANGED_EVENT",
    "TranscriptRole",
    "TranscriptEntry",
    "ProjectSnapshot",
    "ProjectChanged",
]


PROJECT_CHANGED_EVENT = "project.changed"
TranscriptRole = Literal["question", "answer"]


class TranscriptEntry(BaseModel):
    """一条已确认的双角色转写。"""

    model_config = {"extra": "forbid"}

    role: TranscriptRole
    text: str = Field(min_length=1)
    ts: float


class ProjectSnapshot(BaseModel):
    """项目模式面板与上下文视图需要的完整状态。"""

    model_config = {"extra": "forbid"}

    project_mode: bool = False
    context_view: bool = False
    entries: list[TranscriptEntry] = Field(default_factory=list)
    partials: dict[TranscriptRole, str] = Field(default_factory=dict)
    context: str = ""
    # 挂着还没发送的截图 data URL，上下文视图按它画缩略图，提交后置空
    pending_image: str = ""


class ProjectChanged(Event):
    """项目模式状态变化；``snapshot`` 始终是完整快照。"""

    type: str = PROJECT_CHANGED_EVENT
    snapshot: ProjectSnapshot
    action: str = ""


def entry_dict(entry: TranscriptEntry) -> dict[str, Any]:
    """转成普通字典，供响应与测试使用。"""
    return entry.model_dump()
