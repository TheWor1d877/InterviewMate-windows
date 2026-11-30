"""项目模式的对话日志：按句落库的会话记录。

双流转写出的文字按句写进 ``logs/dialogues/{session_id}.md``，一行一条，
格式是 ``{HH:MM:SS} [{角色}] {句子}``，角色取「我」与「面试官」；问题句
由项目模式的问题窗口触发追加，行格式是
``{HH:MM:SS} [面试官] **[问题]** {句子}``。

会话 ID 取本地时间 ``YYYYMMDD-HHMMSS``；同一秒内重开时在文件名上加
``-2``、``-3`` 序号区分，保证每个会话一个文件、互不覆盖。

``clear`` 只封存不删除：当前会话文件原样保留，另开一个新会话文件，
返回新会话 ID。

内存里留一份按写入顺序排的行缓存：

- :attr:`full_text` 返回缓存全文，供界面的上下文视图用；
- :meth:`recent_text` 按时间序从尾部取 ``max_chars`` 个字符，在行边界
  截断，不重排，喂给前缀缓存类模型的上下文时顺序稳定；上下文不带时间戳，
  日志文件仍带；
- :meth:`latest_text` 取最后一条句子的正文，去掉时间戳、角色与问题记号，
  项目模式下发最后一句用它，不限角色。

写文件用追加模式：落库由句末标点或时间窗口触发，秒级频率，
每句开关一次文件足够，不需要常驻句柄。
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from app.utils.logger import REPO_ROOT, log_event

__all__ = [
    "ROLE_SELF",
    "ROLE_INTERVIEWER",
    "ROLES",
    "QUESTION_MARK_PREFIX",
    "DEFAULT_DIALOGUE_LOG_DIR",
    "DialogueLog",
]


# 麦克风一路的固定角色：考生本人
ROLE_SELF: str = "我"

# 回环一路的固定角色：面试官
ROLE_INTERVIEWER: str = "面试官"

# 角色的合法取值
ROLES: tuple[str, ...] = (ROLE_SELF, ROLE_INTERVIEWER)

# 问题句的记号前缀，行格式是 ``{HH:MM:SS} **[问题]** {句子}``
QUESTION_MARK_PREFIX: str = "**[问题]**"

# 默认日志目录：logs/dialogues 已被 gitignore，见《2-骨架与配置》日志一节
DEFAULT_DIALOGUE_LOG_DIR: Path = REPO_ROOT / "logs" / "dialogues"

# 行首时间戳：``{HH:MM:SS} ``，拼上下文时去掉，落盘内容保留
_TIMESTAMP_PREFIX = re.compile(r"^\d{2}:\d{2}:\d{2} ")


def _strip_timestamp(line: str) -> str:
    """去掉行首的 ``{HH:MM:SS} ``，解析不出句子的行原样返回。

    :param line: 行缓存里的一行。
    :returns: 不带时间戳的行，``[角色]`` 与 ``**[问题]**`` 记号保留。
    """
    return _TIMESTAMP_PREFIX.sub("", line, count=1)


def _clean_text(text: str) -> str:
    """压平一句话里的换行并去首尾空白。

    对话日志一行一条，句子中间的换行会破坏行格式，压成空格。

    :param text: 原始句子。
    :returns: 清理后的句子，只剩空白时是空串。
    """
    cleaned = (text or "").strip()
    cleaned = cleaned.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return cleaned.strip()


def _parse_line(line: str) -> tuple[str, str, bool] | None:
    """拆一行对话日志：``{HH:MM:SS} [{角色}] {句子}``。

    :param line: 行缓存里的一行。
    :returns: ``(角色, 正文, 是否带问题记号)``，格式不符时是 None。
    """
    parts = line.split(" ", 2)
    if len(parts) != 3:
        return None
    role = parts[1]
    if len(role) < 3 or not role.startswith("[") or not role.endswith("]"):
        return None
    text = parts[2].strip()
    prefix = f"{QUESTION_MARK_PREFIX} "
    if text.startswith(prefix):
        return role[1:-1], text[len(prefix) :].strip(), True
    return role[1:-1], text, False


class DialogueLog:
    """对话日志：每个会话一个 md 文件，按句追加。

    :param log_dir: 日志目录，默认 ``logs/dialogues``。
    """

    def __init__(self, log_dir: str | Path = DEFAULT_DIALOGUE_LOG_DIR) -> None:
        self._log_dir = Path(log_dir)
        self._session_id: str | None = None
        self._session_path: Path | None = None
        # 按写入顺序排的行缓存，recent_text 与 full_text 都从这里出
        self._lines: list[str] = []

    # ------------------------------------------------------------------
    # 属性
    # ------------------------------------------------------------------
    @property
    def session_id(self) -> str | None:
        """当前会话 ID，未开会话时是 None。"""
        return self._session_id

    @property
    def session_path(self) -> Path | None:
        """当前会话文件路径，未开会话时是 None。

        契约注解写 ``Path``；这里放宽成 ``Path | None``，与
        :attr:`session_id` 的可空语义对称：未开会话时没有路径可返回，
        集成层配合 :meth:`is_active` 使用。
        """
        return self._session_path

    @property
    def full_text(self) -> str:
        """当前会话的全部对话行，按时间序，界面上下文视图用。"""
        return "\n".join(self._lines)

    def is_active(self) -> bool:
        """当前有没有开着会话。"""
        return self._session_path is not None

    # ------------------------------------------------------------------
    # 会话管理
    # ------------------------------------------------------------------
    def start_session(self) -> str:
        """新建会话文件，之后的句子都追加到它，返回会话 ID。

        :returns: 会话 ID，形如 ``20261128-153000``。
        """
        self._log_dir.mkdir(parents=True, exist_ok=True)
        base = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = base
        serial = 1
        # 同一秒内重开时加序号，保证每个会话一个文件、互不覆盖
        while (self._log_dir / f"{name}.md").exists():
            serial += 1
            name = f"{base}-{serial}"
        path = self._log_dir / f"{name}.md"
        path.write_text(f"# 对话记录 {name}\n", encoding="utf-8")
        self._session_id = name
        self._session_path = path
        self._lines = []
        log_event(
            "dialogue.session_started",
            "开始新的对话会话",
            session_id=name,
            path=str(path),
        )
        return name

    def clear(self) -> str:
        """封存当前会话并另开会话，返回新会话 ID。

        当前会话文件原样保留，只另开新文件；行缓存随之清空。

        :returns: 新会话 ID。
        """
        session_id = self.start_session()
        log_event(
            "dialogue.session_cleared",
            "对话日志已封存，另开会话",
            session_id=session_id,
        )
        return session_id

    # ------------------------------------------------------------------
    # 落库
    # ------------------------------------------------------------------
    def append(self, role: str, text: str) -> None:
        """落库一句话，一行一条：``{HH:MM:SS} [{role}] {句子}``。

        会话未开启时自动开一个，句子不因忘开会话而丢失。

        :param role: 说话角色，取 :data:`ROLES` 里的一个。
        :param text: 句子文本，压平换行后只剩空白时忽略。
        :raises ValueError: 角色不合法。
        """
        if role not in ROLES:
            legal = "、".join(ROLES)
            raise ValueError(f"未知的对话角色：{role!r}，合法取值：{legal}")
        cleaned = _clean_text(text)
        if not cleaned:
            return
        self._ensure_session()
        self._write(f"{self._now()} [{role}] {cleaned}")
        log_event(
            "dialogue.sentence_logged",
            "对话句子已落库",
            role=role,
            session_id=self._session_id or "",
        )

    def mark_question(
        self, text: str, *, role: str = ROLE_INTERVIEWER
    ) -> None:
        """追加问题标记行：``{HH:MM:SS} [面试官] **[问题]** {句子}``。

        :param text: 问题文本，压平换行后只剩空白时忽略。
        :param role: 问题角色，默认面试官。
        :raises ValueError: 角色不合法。
        """
        if role not in ROLES:
            legal = "、".join(ROLES)
            raise ValueError(f"未知的对话角色：{role!r}，合法取值：{legal}")
        cleaned = _clean_text(text)
        if not cleaned:
            return
        self._ensure_session()
        self._write(f"{self._now()} [{role}] {QUESTION_MARK_PREFIX} {cleaned}")
        log_event(
            "dialogue.question_marked",
            "对话句子已标记为问题",
            role=role,
            session_id=self._session_id or "",
        )

    def recent_text(self, max_chars: int = 8000) -> str:
        """按时间序返回最近 ``max_chars`` 个字符的上下文全文。

        从行缓存尾部往前收集完整的行，在行边界截断，不重排，
        喂给前缀缓存类模型时顺序稳定。最近一行自己超限时取它的尾部，
        保证至少有内容。

        上下文不带时间戳，日志文件仍带：每行开头的 ``{HH:MM:SS} `` 在拼
        上下文时去掉，``[角色]`` 标签与 ``**[问题]**`` 记号保留；解析不出
        句子的行原样保留。行缓存与落盘内容不动。

        :param max_chars: 字符数上限，非正数时返回空串。
        :returns: 最近上下文全文，按时间序（早 → 晚）。
        """
        if max_chars <= 0 or not self._lines:
            return ""
        selected: list[str] = []
        total = 0
        for line in reversed(self._lines):
            need = len(line) + (1 if selected else 0)
            if total + need > max_chars:
                if not selected and need > max_chars:
                    # 最近的行自己超限：截它的尾部，保证至少有内容
                    selected.append(line[-max_chars:])
                break
            selected.append(line)
            total += need
        selected.reverse()
        return "\n".join(_strip_timestamp(line) for line in selected)

    def latest_text(self, role: str | None = None) -> str:
        """取最后一条句子的正文，去掉时间戳、角色与问题记号。

        行格式固定为 ``{HH:MM:SS} [{角色}] {句子}``，问题行多一个
        ``**[问题]**`` 前缀，这一层在这里剥掉，调用方拿到的是可以直接
        提交给模型的句子。项目模式下 F11 取最后一句就靠它，不限角色。

        :param role: 限定角色，取 :data:`ROLES` 里的一个；None 表示不限角色。
        :returns: 句子正文，没有符合条件的句子时是空串。
        """
        line = self._latest_line(role)
        if line is None:
            return ""
        return line[1]

    def latest_role(self) -> str | None:
        """取最后一条句子的角色，不限角色。

        项目模式下 F11 用它给补写的问题记号带上原角色。

        :returns: 最后一条句子的角色，没有句子时是 None。
        """
        line = self._latest_line(None)
        if line is None:
            return None
        return line[0]

    def latest_is_question(self, role: str | None = None) -> bool:
        """最后一条句子是不是已经带 ``**[问题]**`` 记号。

        项目模式下 F11 从日志取最后一句时用它判断要不要补记号，
        同一条问题不写两行记号。

        :param role: 限定角色，None 表示不限角色。
        :returns: 带问题记号时是 True，没有句子或没记号时是 False。
        """
        line = self._latest_line(role)
        return line is not None and line[2]

    def _latest_line(self, role: str | None) -> tuple[str, str, bool] | None:
        """从行缓存尾部找最后一条句子。

        :param role: 限定角色，None 表示不限角色。
        :returns: ``(角色, 正文, 是否带问题记号)``，找不到时是 None。
        """
        for line in reversed(self._lines):
            parsed = _parse_line(line)
            if parsed is None:
                continue
            line_role, text, marked = parsed
            if role is not None and line_role != role:
                continue
            return line_role, text, marked
        return None

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    def _ensure_session(self) -> None:
        """没有会话时自动开一个。"""
        if self.is_active():
            return
        log_event(
            "dialogue.session_autostarted",
            "会话未开启，落库前自动开启新会话",
            level="DEBUG",
        )
        self.start_session()

    def _write(self, line: str) -> None:
        """追加一行到文件与行缓存。"""
        self._lines.append(line)
        path = self._session_path
        if path is None:
            return
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    @staticmethod
    def _now() -> str:
        """行首的时间戳，取本地时间。"""
        return datetime.now().strftime("%H:%M:%S")