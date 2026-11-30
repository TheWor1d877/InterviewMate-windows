"""AHK 全局热键的轻量 socket 客户端入口。

``scripts/windows/hotkeys.ahk`` 每次按键都要启动一个进程把动作发给主进程。
历史实现复用 ``python -m app.cli hotkey <动作>``，但 ``app.cli`` 顶层连带
导入整条应用链（app.main、音频引擎、模型客户端、pypinyin 等），Windows 上
进程冷启动实测约 1.9 秒：AHK 端 ``RunWait`` 等它退出时热键线程被卡住、
后续按键堆积丢失；就算改成异步 ``Run``，动作也要晚约 2 秒才到主进程，
按住说话会丢开头，「所有按键都迟钝」的根因就是它。

本模块只导入进程通信需要的最小集合（协议、客户端、平台传输层、日志），
实测进程启动约 0.2 秒。输出格式与退出码与 ``app.cli`` 的 hotkey 子命令
一致：成功输出一行 JSON 返回 0；主进程不在或通信失败输出 ``E_SOCKET``
返回 1；参数不合法返回 2。动作取值与
:data:`app.runtime.socket_protocol.ACTIONS` 白名单一致。

用法::

    python -m app.hotkey_client voice-start
"""

from __future__ import annotations

import json
import sys

from app.core.exceptions import InterviewMateError
from app.runtime.process_manager import SOCKET_PATH
from app.runtime.socket_client import send_request
from app.runtime.socket_protocol import ACTIONS
from app.utils.logger import log_event, setup_logging

__all__ = ["main"]


def main(argv: list[str] | None = None) -> int:
    """把一个热键动作发给主进程，不等动作执行完成。

    :param argv: 参数列表，None 时取 ``sys.argv[1:]``，只有一个元素且是
        :data:`ACTIONS` 白名单里的动作名。
    :returns: 退出码：0 成功发出，1 主进程不在或通信失败，2 参数不合法。
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1 or args[0] not in ACTIONS:
        print(
            json.dumps(
                {"ok": False, "error": "E_ARG", "action": "", "payload": {}},
                ensure_ascii=False,
            ),
            flush=True,
        )
        return 2
    action = args[0]
    setup_logging()
    try:
        response = send_request(action, socket_path=SOCKET_PATH)
    except InterviewMateError as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "E_SOCKET",
                    "action": action,
                    "payload": {},
                    "detail": str(exc),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        log_event(
            "hotkey.error",
            "快捷键通信失败",
            level="ERROR",
            action=action,
            code="E_SOCKET",
        )
        return 1
    print(
        json.dumps(
            {
                "ok": response.ok,
                "error": response.error,
                "action": action,
                "payload": dict(response.payload),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    log_event("hotkey.done", "快捷键动作已发出", action=action, ok=response.ok)
    return 0 if response.ok else 1


if __name__ == "__main__":
    sys.exit(main())