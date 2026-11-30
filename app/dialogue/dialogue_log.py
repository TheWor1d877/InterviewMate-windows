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
- :meth:`recent_text` 把同一角色连续的句子合并成「发言段」，按时间序从
  尾部取 ``max_chars`` 个字符，在段边界截断，不重排；界面的上下文视图
  与发给模型的对话上下文都用它。段行格式是
  ``{HH:MM:SS} [{角色}] {段正文}``，段时间戳取段内第一句，正文是段内
  各句按时间序连接，日志文件仍逐句落库、格式不变；
- :meth:`interviewer_query` 取材分类与检索用的 query：上一次
  :meth:`reset_query_start` 以来面试官发言的拼接，上限内取尾部并按
  句子边界切；F11 提交发出后重置起点，下一轮从新起点累计；
- :meth:`latest_text` 取最后一条句子的正文，去掉时间戳、角色与问题记号，
  不限角色。

写文件用追加模式：落库由句末标点或时间窗口触发，秒级频率，
每句开关一次文件足够，不需要常驻句柄。
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from app.config import current_config
from app.utils.logger import REPO_ROOT, log_event

__all__ = [
    "ROLE_SELF",
    "ROLE_INTERVIEWER",
    "ROLES",
    "QUESTION_MARK_PREFIX",
    "DEFAULT_DIALOGUE_LOG_DIR",
    "DEFAULT_QUERY_MAX_CHARS",
    "QUERY_SENTENCE_PUNCTUATIONS",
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

# 行首时间戳：``{HH:MM:SS} ``，段渲染时保留并取段内第一句的时间戳
_TIMESTAMP_PREFIX = re.compile(r"^\d{2}:\d{2}:\d{2} ")

# 取材 query 的默认上限：上一次 F11 提交以来面试官发言的拼接截到这里，
# 超长取尾部、按句子边界切，保留最新内容
DEFAULT_QUERY_MAX_CHARS: int = 500

# 取材 query 切句用的句末标点，与项目模式按句落库的标点集合一致
QUERY_SENTENCE_PUNCTUATIONS: str = "。！？；…?!;"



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


def _segments(lines: "list[str]") -> "list[tuple[str, str, str]]":
    """把行缓存按「发言段」合并：同一角色连续的句子归一段。

    :param lines: 行缓存。
    :returns: ``(段时间戳, 角色, 段正文)`` 列表，按时间序。段时间戳取
        段内第一句的 ``HH:MM:SS``，正文是段内各句按时间序连接，
        ``**[问题]**`` 记号剥掉。解析不出角色的行跳过。
    """
    segments: list[tuple[str, str, str]] = []
    for line in lines:
        parsed = _parse_line(line)
        if parsed is None:
            continue
        match = _TIMESTAMP_PREFIX.match(line)
        ts = match.group(0).strip() if match else ""
        role, text, _marked = parsed
        if segments and segments[-1][1] == role:
            prev_ts, prev_role, prev_text = segments[-1]
            segments[-1] = (prev_ts, prev_role, prev_text + text)
        else:
            segments.append((ts, role, text))
    return segments


def _split_sentences(text: str) -> "list[str]":
    """按句末标点把一段文本切成句子，标点归前句，尾部残句单独成句。

    :param text: 待切分的拼接文本。
    :returns: 句子列表，按时间序。
    """
    sentences: list[str] = []
    start = 0
    for index, char in enumerate(text):
        if char in QUERY_SENTENCE_PUNCTUATIONS:
            sentences.append(text[start : index + 1])
            start = index + 1
    if start < len(text):
        sentences.append(text[start:])
    return sentences


def _tail_by_sentences(text: str, limit: int) -> str:
    """取不超过 ``limit`` 字的尾部，按句子边界切。

    从尾部往前累计完整的句子，装不下下一句就停在句子边界，整句保留；
    单句自己超限时截它的尾部，保证至少有内容。

    :param text: 拼接好的原文。
    :param limit: 字符数上限，非正数时返回空串。
    :returns: 截取后的尾部文本。
    """
    if limit <= 0 or not text:
        return ""
    if len(text) <= limit:
        return text
    tail = ""
    for sentence in reversed(_split_sentences(text)):
        if len(tail) + len(sentence) > limit:
            break
        tail = sentence + tail
    if not tail:
        tail = text[-limit:]
    return tail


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
        # 取材 query 的起点：行缓存里的行索引，从它往后取面试官发言。
        # F11 提交发出后移到当前末尾，开新会话时归零
        self._query_start: int = 0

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
        self._query_start = 0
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
        """按时间序返回最近 ``max_chars`` 个字符的上下文，按发言段合并。

        同一角色连续的句子合并成一段，一段一行，行格式是
        ``{HH:MM:SS} [{角色}] {段正文}``：段时间戳取段内第一句，正文是
        段内各句按时间序连接，``**[问题]**`` 记号剥掉。从尾部往前收完整
        的段，在段边界截断，不重排，喂给前缀缓存类模型的上下文时顺序
        稳定；最近一段自己超限时截它的尾部，保证至少有内容。
        日志文件仍逐句落库，行格式不变。

        :param max_chars: 字符数上限，非正数时返回空串。
        :returns: 最近上下文，按时间序（早 → 晚）。
        """
        if max_chars <= 0 or not self._lines:
            return ""
        selected: list[str] = []
        total = 0
        for ts, role, text in reversed(_segments(self._lines)):
            line = f"{ts} [{role}] {text}"
            need = len(line) + (1 if selected else 0)
            if total + need > max_chars:
                if not selected and need > max_chars:
                    # 最近的段自己超限：截它的尾部，保证至少有内容
                    selected.append(line[-max_chars:])
                break
            selected.append(line)
            total += need
        selected.reverse()
        return "\n".join(selected)

    def interviewer_query(self, max_chars: int | None = None) -> str:
        """取材分类与检索用的 query：取材起点以来面试官发言的拼接。

        从取材起点（上一次 :meth:`reset_query_start`，没重置过时是会话
        开头）开始，收集所有【面试官】的句子按时间序拼接，不含【我】的
        话；超过 ``max_chars`` 时取尾部并按句子边界切，整句保留，
        保留最新内容。

        :param max_chars: 拼接结果的上限；None 时从
            ``current_config().rag.max_query_chars`` 读取，读不到则用
            :data:`DEFAULT_QUERY_MAX_CHARS`。
        :returns: 取材 query，没有面试官发言时是空串。
        """
        if max_chars is None:
            config = current_config()
            max_chars = (
                config.rag.max_query_chars if config is not None
                else DEFAULT_QUERY_MAX_CHARS
            )
        texts: list[str] = []
        for line in self._lines[self._query_start :]:
            parsed = _parse_line(line)
            if parsed is not None and parsed[0] == ROLE_INTERVIEWER:
                texts.append(parsed[1])
        return _tail_by_sentences("".join(texts), max_chars)

    def reset_query_start(self) -> None:
        """把取材起点移到当前行缓存末尾。

        F11 提交发出后调用：下一次取材从这次提交之后落库的句子开始，
        同一道题的面试官发言不会被下一轮重复取材。开新会话时起点归零。
        """
        self._query_start = len(self._lines)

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