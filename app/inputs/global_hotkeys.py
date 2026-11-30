"""全局热键的提供者接口与按键分发。

Textual 的按键绑定只在终端有焦点时生效。Windows 侧的全局热键由
``scripts/windows/hotkeys.ahk`` 的 AutoHotkey v2 脚本捕获，脚本调
``python -m app.cli hotkey voice-toggle|screenshot`` 通知主进程。
这一层保留进程内提供者的抽象：提供者通过
:meth:`GlobalHotkeyProvider.start` 给的回调送来按下与松开，
:class:`HotkeyListener` 负责归一键名、按「当前按住集合」去重，再把动作
投递到事件循环上的回调。AHK 脚本是另一条触发链路，不经过这里。

约定：

- 提供者只在 :meth:`GlobalHotkeyProvider.available` 为真时启动；
- ``emit`` 从后台线程调用，第二个参数 True 是按下、False 是松开；
- 多台键盘同时上报同一个键时，靠 :class:`HotkeyListener` 的按住集合与
  短时间窗去重；
- Windows 门面本轮用 :class:`NullHotkeyProvider`，``available()``
  恒为 False；真正的全局热键由 AHK 脚本负责，上层照常接线，不用判断平台。
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from app.utils.logger import log_event

__all__ = [
    "HotkeyHandlers",
    "GlobalHotkeyProvider",
    "NullHotkeyProvider",
    "HotkeyListener",
]

# 同一个键两次真正触发 on_press 的最小间隔（秒）。
# 一台键盘会被多个 event 节点上报，同一次物理按键的按下在节点间相差几毫秒；
# 先到的那次按下、松开清掉按住之后，另一次按下落在这个窗口里就当重复丢掉。
# 80ms 远小于人手连按的间隔，不会吞掉有意的连按。
DUPLICATE_PRESS_WINDOW: float = 0.08


@dataclass(frozen=True)
class HotkeyHandlers:
    """一个热键的按下与松开回调。

    ``on_release`` 可以不给：只关心按下的热键只写 ``on_press`` 即可。
    """

    on_press: Callable[[], None]
    on_release: Callable[[], None] | None = None


@runtime_checkable
class GlobalHotkeyProvider(Protocol):
    """全局按键提供者。

    实现方自己决定按键从哪里来：本层由进程内提供者上报，
    Windows 侧的全局热键则交给 AutoHotkey v2 脚本。
    对外只暴露「能不能用」「开始」「停止」三件事。
    """

    def available(self) -> bool:
        """全局热键现在能不能用。

        只做探测，不启动任何线程，也不抛异常。
        """
        ...

    def start(self, emit: Callable[[str, bool], None]) -> None:
        """开始上报按键。

        :param emit: 按键回调，参数是键名与是否按下（True 按下、False 松开）。
            实现方在后台线程里调用它。
        """
        ...

    def stop(self) -> None:
        """停止上报并释放资源，重复调用不报错。"""
        ...


class NullHotkeyProvider:
    """进程内没有全局按键来源时用的占位提供者。

    Windows 门面本轮用它：真正的全局热键由 AHK 脚本直接调 CLI，
    不经过本层。``available()`` 恒为 False，``start`` 与 ``stop`` 都是空操作。
    """

    def available(self) -> bool:
        """恒为 False：本平台没有全局热键。"""
        return False

    def start(self, emit: Callable[[str, bool], None]) -> None:
        """空操作。"""

    def stop(self) -> None:
        """空操作。"""


class HotkeyListener:
    """把提供者送来的按键分发给绑定的回调。

    键名在构造时做 ``strip().lower()`` 归一，提供者回传的键名同样处理。
    按键按提供者的 ``emit(key, pressed)`` 维护「当前按住集合」去重：
    第一次按下才调 ``on_press``，松开且确实按过才调 ``on_release``，
    没按过的松开直接丢弃。

    按住集合挡不住一台键盘被多个 event 节点上报时的交错顺序：
    press(A) → release(A) → press(B) → release(B) 里两次按下都算「第一次」。
    所以按下还要过一道短时间窗（:data:`DUPLICATE_PRESS_WINDOW`）：
    同一个键距上次真正触发 ``on_press`` 不足这个窗口时按重复处理，
    只记一条 DEBUG 日志，不再触发回调。

    ``emit`` 来自后台线程，回调统一经 ``loop.call_soon_threadsafe``
    投递到事件循环。循环已关闭或回调抛异常时只记日志，不向上抛。
    :meth:`stop` 之后到达的 ``emit`` 一律丢弃。

    :param provider: 全局按键提供者，不可用时 :meth:`start` 返回 False。
    :param bindings: 键名到 :class:`HotkeyHandlers` 的映射。
    :param loop: 回调要投递到的事件循环，None 表示 :meth:`start` 时
        取 :func:`asyncio.get_running_loop`。
    """

    def __init__(
        self,
        provider: GlobalHotkeyProvider,
        bindings: Mapping[str, HotkeyHandlers],
        *,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        self._provider = provider
        self._bindings = {
            key.strip().lower(): handlers for key, handlers in bindings.items()
        }
        self._loop = loop
        self._running = False
        # 当前按住的键，只在事件循环线程里读写
        self._pressed: set[str] = set()
        # 每个键上次真正触发 on_press 的单调时刻，同样只在事件循环线程里读写
        self._last_press: dict[str, float] = {}

    @property
    def running(self) -> bool:
        """监听是不是开着。"""
        return self._running

    def start(self) -> bool:
        """启动监听。

        :returns: 启动成功返回 True；提供者不可用、启动过程出错或当前
            没有事件循环时返回 False 并记 WARNING 日志，不抛异常。
        """
        if self._running:
            return True
        try:
            if not self._provider.available():
                log_event(
                    "input.hotkey.unavailable",
                    "全局热键提供者不可用，退回终端内的按键绑定",
                    level="WARNING",
                )
                return False
            if self._loop is None:
                self._loop = asyncio.get_running_loop()
            self._running = True
            self._pressed.clear()
            self._last_press.clear()
            self._provider.start(self._on_emit)
        except Exception as exc:
            self._running = False
            self._pressed.clear()
            self._last_press.clear()
            log_event(
                "input.hotkey.start_failed",
                "启动全局热键失败，退回终端内的按键绑定",
                level="WARNING",
                error=type(exc).__name__,
            )
            return False
        return True

    def stop(self) -> None:
        """停止监听，之后到达的按键一律丢弃。重复调用安全。"""
        was_running = self._running
        self._running = False
        self._pressed.clear()
        self._last_press.clear()
        try:
            self._provider.stop()
        except Exception as exc:
            log_event(
                "input.hotkey.stop_failed",
                "停止全局热键时出错",
                level="WARNING",
                error=type(exc).__name__,
            )
        if was_running:
            log_event("input.hotkey.stopped", "全局热键已停止")

    def _on_emit(self, key: str, pressed: bool) -> None:
        """提供者的回调，从后台线程来：只做筛选，实际处理投递到事件循环。"""
        if not self._running:
            return
        name = str(key).strip().lower()
        handlers = self._bindings.get(name)
        if handlers is None:
            return
        loop = self._loop
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(self._dispatch, name, bool(pressed), handlers)
        except RuntimeError:
            # 事件循环已关闭，丢键即可
            log_event(
                "input.hotkey.loop_closed",
                "事件循环已关闭，丢弃这次按键",
                level="WARNING",
                key=name,
            )

    def _dispatch(
        self,
        name: str,
        pressed: bool,
        handlers: HotkeyHandlers,
    ) -> None:
        """在事件循环里做去重并调回调。

        按下时先看按住集合：键已经在集合里就是重复上报，丢掉。
        不在集合里再看时间窗：距上次真正触发 ``on_press`` 不足
        :data:`DUPLICATE_PRESS_WINDOW` 也算重复，记一条 DEBUG 日志后丢掉，
        不往按住集合里加键。两道去重都挡住一台键盘被多个 event 节点上报
        同一次物理按键的情况。松开只处理按住集合里有的键。
        """
        if not self._running:
            return
        if pressed:
            if name in self._pressed:
                # 多台键盘同时上报同一个键，重复按下丢掉
                return
            now = time.monotonic()
            last = self._last_press.get(name)
            if last is not None and now - last < DUPLICATE_PRESS_WINDOW:
                # 同一次物理按键的另一路节点晚到：前一路的松开已经清掉按住集合，
                # 这里靠时间窗挡住第二次 on_press
                log_event(
                    "input.hotkey.duplicate_press",
                    "同一按键在时间窗内重复按下，丢弃这次按下",
                    level="DEBUG",
                    key=name,
                )
                return
            self._pressed.add(name)
            self._last_press[name] = now
            self._invoke(handlers.on_press, name, "press")
            return
        if name not in self._pressed:
            # 没按过就松开，丢掉
            return
        self._pressed.discard(name)
        if handlers.on_release is not None:
            self._invoke(handlers.on_release, name, "release")

    def _invoke(
        self,
        callback: Callable[[], None],
        name: str,
        action: str,
    ) -> None:
        """调一个回调，抛异常只记日志。"""
        try:
            callback()
        except Exception as exc:
            log_event(
                "input.hotkey.callback_failed",
                "全局热键回调抛异常，已忽略",
                level="ERROR",
                key=name,
                action=action,
                error=type(exc).__name__,
            )