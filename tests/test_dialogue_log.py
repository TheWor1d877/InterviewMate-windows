"""项目模式对话日志的测试。

覆盖：会话文件创建与命名、追加格式、角色校验、空句忽略、换行压平、
问题记号、recent_text 按发言段合并与段时间戳、段边界截断、
interviewer_query 取材（只含面试官、提交后重置、尾部句子边界截断）、
latest_text 取最后一句、latest_role、full_text、clear 封存重开、
未开会话时 append 自动开会话、同秒重开的文件名去重。
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.dialogue import dialogue_log as dialogue_log_module
from app.dialogue.dialogue_log import (
    QUESTION_MARK_PREFIX,
    ROLE_INTERVIEWER,
    ROLE_SELF,
    DialogueLog,
    _tail_by_sentences,
)

# 会话 ID 的取值形状：YYYYMMDD-HHMMSS，同秒重开时再加 -N 序号
SESSION_ID_PATTERN = re.compile(r"^\d{8}-\d{6}(?:-\d+)?$")

# 行格式：{HH:MM:SS} [{角色}] {句子}
SENTENCE_LINE_PATTERN = re.compile(r"^\d{2}:\d{2}:\d{2} \[(.+?)\] (.+)$")

# 段落行格式：{HH:MM:SS} [{角色}] {段正文}，recent_text 的上下文格式
SEGMENT_LINE_PATTERN = re.compile(r"^\d{2}:\d{2}:\d{2} \[(.+?)\] (.+)$")


def _make_log(tmp_path: Path) -> DialogueLog:
    """建一个写到临时目录的对话日志。"""
    return DialogueLog(log_dir=tmp_path / "dialogues")


def _session_files(log: DialogueLog) -> list[Path]:
    """列出日志目录下的会话文件。"""
    assert log.session_path is not None
    return sorted(log._log_dir.glob("*.md"))  # noqa: SLF001 - 测试读内部目录



def test_start_session_creates_file_and_returns_id(tmp_path: Path) -> None:
    """start_session 建会话文件并返回会话 ID。"""
    log = _make_log(tmp_path)
    session_id = log.start_session()

    assert SESSION_ID_PATTERN.match(session_id)
    assert log.is_active()
    assert log.session_id == session_id
    assert log.session_path is not None
    assert log.session_path.name == f"{session_id}.md"
    assert log.session_path.exists()
    # 文件头部一行标题
    head = log.session_path.read_text(encoding="utf-8").splitlines()[0]
    assert head == f"# 对话记录 {session_id}"


def test_is_active_false_before_start(tmp_path: Path) -> None:
    """没开会话时 is_active 是假，session_id 与路径都是 None。"""
    log = _make_log(tmp_path)

    assert not log.is_active()
    assert log.session_id is None
    assert log.session_path is None


def test_append_writes_role_lines(tmp_path: Path) -> None:
    """append 按角色一行一条写入，格式是 ``时间 [角色] 句子``。"""
    log = _make_log(tmp_path)
    log.start_session()
    log.append(ROLE_SELF, "面试官你好")
    log.append(ROLE_INTERVIEWER, "先做个自我介绍")

    path = log.session_path
    assert path is not None
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3  # 头部一行 + 两条对话行
    match = SENTENCE_LINE_PATTERN.match(lines[1])
    assert match is not None and match.group(1) == ROLE_SELF
    assert match is not None and match.group(2) == "面试官你好"
    match = SENTENCE_LINE_PATTERN.match(lines[2])
    assert match is not None and match.group(1) == ROLE_INTERVIEWER
    # full_text 按写入顺序排，不含文件头部
    assert log.full_text.splitlines() == lines[1:]


def test_append_rejects_unknown_role(tmp_path: Path) -> None:
    """角色不在合法取值里时抛 ValueError，不写行。"""
    log = _make_log(tmp_path)
    log.start_session()

    with pytest.raises(ValueError):
        log.append("考官", "拼写错了")
    assert log.full_text == ""


def test_append_ignores_blank_text(tmp_path: Path) -> None:
    """压平换行后只剩空白的句子不落库。"""
    log = _make_log(tmp_path)
    log.start_session()
    log.append(ROLE_SELF, "   ")
    log.append(ROLE_SELF, "")

    assert log.full_text == ""


def test_append_flattens_newlines(tmp_path: Path) -> None:
    """句子里的换行压成空格，保证一行一条。"""
    log = _make_log(tmp_path)
    log.start_session()
    log.append(ROLE_SELF, "第一行\n第二行\r\n第三行")

    lines = log.full_text.splitlines()
    assert len(lines) == 1
    assert "第一行 第二行 第三行" in lines[0]


def test_append_auto_starts_session(tmp_path: Path) -> None:
    """会话未开启时 append 自动开会话，句子不丢。"""
    log = _make_log(tmp_path)
    log.append(ROLE_SELF, "还没开会话就说话")

    assert log.is_active()
    assert "还没开会话就说话" in log.full_text


def test_mark_question_writes_marker_line(tmp_path: Path) -> None:
    """mark_question 追加 ``**[问题]**`` 记号行。"""
    log = _make_log(tmp_path)
    log.start_session()
    log.mark_question("介绍一下你的项目经验")

    lines = log.full_text.splitlines()
    assert len(lines) == 1
    assert lines[0].endswith(f"{QUESTION_MARK_PREFIX} 介绍一下你的项目经验")
    assert QUESTION_MARK_PREFIX in log.session_path.read_text(encoding="utf-8")


def test_mark_question_ignores_blank(tmp_path: Path) -> None:
    """空白问题不落库。"""
    log = _make_log(tmp_path)
    log.start_session()
    log.mark_question("  ")

    assert log.full_text == ""


def test_recent_text_returns_all_within_limit(tmp_path: Path) -> None:
    """上限足够大时 recent_text 返回全部内容，按发言段合并、顺序不变。"""
    log = _make_log(tmp_path)
    log.start_session()
    log.append(ROLE_SELF, "第一句")
    log.append(ROLE_INTERVIEWER, "第二句")
    log.append(ROLE_SELF, "第三句")

    recent = log.recent_text(8000)

    lines = recent.splitlines()
    assert len(lines) == 3
    assert all(SEGMENT_LINE_PATTERN.match(line) for line in lines)
    assert lines[0].endswith("[我] 第一句")
    assert lines[1].endswith("[面试官] 第二句")
    assert lines[2].endswith("[我] 第三句")


def test_recent_text_merges_segments_and_strips_marker(tmp_path: Path) -> None:
    """同角色连续句子合并成段，问题记号剥掉，日志文件仍逐句带时间戳。"""
    log = _make_log(tmp_path)
    log.start_session()
    log.append(ROLE_INTERVIEWER, "第一句面试官的话。")
    log.append(ROLE_INTERVIEWER, "第二句面试官的话。")
    log.append(ROLE_SELF, "我的回答。")
    log.mark_question("什么是闭包？")

    recent = log.recent_text(8000)

    lines = recent.splitlines()
    assert len(lines) == 3
    assert lines[0].endswith("[面试官] 第一句面试官的话。第二句面试官的话。")
    assert lines[1].endswith("[我] 我的回答。")
    assert lines[2].endswith("[面试官] 什么是闭包？")
    assert "**[问题]**" not in recent
    # 日志文件仍逐句落库，每行带时间戳，行格式不变
    file_lines = log.full_text.splitlines()
    assert len(file_lines) == 4
    assert all(SENTENCE_LINE_PATTERN.match(line) for line in file_lines)
    path = log.session_path
    assert path is not None
    stored = path.read_text(encoding="utf-8").splitlines()[1:]
    assert stored == file_lines


def test_recent_text_truncates_on_segment_boundary(tmp_path: Path) -> None:
    """上限不够时从尾部往前收完整的段，段边界对齐、顺序不变。"""
    log = _make_log(tmp_path)
    log.start_session()
    log.append(ROLE_SELF, "一" * 10)
    log.append(ROLE_INTERVIEWER, "二" * 8)
    log.append(ROLE_SELF, "三" * 6)

    # 三个角色交替，各自成段：行长度 = 9(时间戳+空格) + 角色标签 + 正文
    recent = log.recent_text(66)

    lines = recent.splitlines()
    assert len(lines) == 2
    assert lines[0].endswith("[面试官] " + "二" * 8)
    assert lines[1].endswith("[我] " + "三" * 6)
    assert len(recent) <= 66


def test_recent_text_single_oversized_segment_tail(tmp_path: Path) -> None:
    """最近一段自己超限时截它的尾部，保证至少有内容。"""
    log = _make_log(tmp_path)
    log.start_session()
    long_text = "字" * 300
    log.append(ROLE_SELF, long_text)

    recent = log.recent_text(50)
    assert len(recent) == 50
    assert recent == long_text[-50:]


def test_recent_text_empty_or_zero_limit(tmp_path: Path) -> None:
    """空会话与非正上限时返回空串。"""
    log = _make_log(tmp_path)
    assert log.recent_text(8000) == ""
    log.start_session()
    assert log.recent_text(8000) == ""
    log.append(ROLE_SELF, "有内容")
    assert log.recent_text(0) == ""
    assert log.recent_text(-1) == ""


def test_recent_text_merges_consecutive_same_role(tmp_path: Path) -> None:
    """同一个人连续说的话合并成一个条目：一个角色标签、一段正文。"""
    log = _make_log(tmp_path)
    log.start_session()
    log.append(ROLE_INTERVIEWER, "第一句。")
    log.append(ROLE_INTERVIEWER, "第二句。")
    log.append(ROLE_INTERVIEWER, "第三句。")

    recent = log.recent_text(8000)

    lines = recent.splitlines()
    assert len(lines) == 1
    assert lines[0].endswith("[面试官] 第一句。第二句。第三句。")


def test_recent_text_new_segment_on_role_switch(tmp_path: Path) -> None:
    """角色切换才开新段：交替发言各自成段。"""
    log = _make_log(tmp_path)
    log.start_session()
    log.append(ROLE_INTERVIEWER, "面试官问。")
    log.append(ROLE_SELF, "我答。")
    log.append(ROLE_INTERVIEWER, "面试官再问。")

    recent = log.recent_text(8000)

    lines = recent.splitlines()
    assert len(lines) == 3
    assert lines[0].endswith("[面试官] 面试官问。")
    assert lines[1].endswith("[我] 我答。")
    assert lines[2].endswith("[面试官] 面试官再问。")


def test_recent_text_segment_timestamp_is_first_sentence(tmp_path: Path) -> None:
    """段时间戳取段内第一句的时间戳，段内后续句子的时间戳不影响。"""
    log = _make_log(tmp_path)
    log.start_session()
    log.append(ROLE_INTERVIEWER, "第一句。")
    log.append(ROLE_INTERVIEWER, "第二句。")
    # 把段内第二句的时间戳改掉：模拟跨秒的连续发言
    log._lines[1] = "23:59:59 [面试官] 第二句。"  # noqa: SLF001 - 构造跨秒场景

    recent = log.recent_text(8000)

    lines = recent.splitlines()
    assert len(lines) == 1
    assert not lines[0].startswith("23:59:59")
    assert re.match(
        r"^\d{2}:\d{2}:\d{2} \[面试官\] 第一句。第二句。$", lines[0]
    )


def test_interviewer_query_collects_interviewer_only(tmp_path: Path) -> None:
    """取材只含面试官发言，我的话不进 query。"""
    log = _make_log(tmp_path)
    log.start_session()
    log.append(ROLE_INTERVIEWER, "介绍下你的项目。")
    log.append(ROLE_SELF, "好的。")
    log.append(ROLE_INTERVIEWER, "数据库怎么设计的？")

    assert log.interviewer_query() == "介绍下你的项目。数据库怎么设计的？"


def test_interviewer_query_resets_after_submit(tmp_path: Path) -> None:
    """提交发出后重置起点，下一轮只取新发言。"""
    log = _make_log(tmp_path)
    log.start_session()
    log.append(ROLE_INTERVIEWER, "第一道题是什么？")
    assert log.interviewer_query() == "第一道题是什么？"

    log.reset_query_start()
    log.append(ROLE_INTERVIEWER, "第二道题怎么答？")

    assert log.interviewer_query() == "第二道题怎么答？"


def test_interviewer_query_empty_without_interviewer_lines(tmp_path: Path) -> None:
    """没有面试官发言或取材起点后没有新发言时是空串。"""
    log = _make_log(tmp_path)
    assert log.interviewer_query() == ""
    log.start_session()
    log.append(ROLE_SELF, "只有我说的话。")
    assert log.interviewer_query() == ""

    log.reset_query_start()
    log.append(ROLE_SELF, "还是只有我。")
    assert log.interviewer_query() == ""


def test_interviewer_query_tail_keeps_sentence_boundary(tmp_path: Path) -> None:
    """超上限时取尾部并按句子边界切，整句保留、最新内容在尾部。"""
    log = _make_log(tmp_path)
    log.start_session()
    log.append(ROLE_INTERVIEWER, "短句。" + "长" * 300 + "。")
    log.append(ROLE_INTERVIEWER, "最新的问题是什么？")

    query = log.interviewer_query(100)

    assert len(query) <= 100
    assert query == "最新的问题是什么？"


def test_interviewer_query_start_zeros_on_new_session(tmp_path: Path) -> None:
    """clear 封存重开后取材起点归零，新会话的发言照常取材。"""
    log = _make_log(tmp_path)
    log.start_session()
    log.append(ROLE_INTERVIEWER, "旧会话的题。")
    log.reset_query_start()
    log.append(ROLE_INTERVIEWER, "重置后的题。")
    assert log.interviewer_query() == "重置后的题。"

    log.clear()
    log.append(ROLE_INTERVIEWER, "新会话的题。")

    assert log.interviewer_query() == "新会话的题。"


def test_interviewer_query_reads_limit_from_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """不传 max_chars 时上限取 current_config().rag.max_query_chars。"""
    monkeypatch.setattr(
        dialogue_log_module,
        "current_config",
        lambda: SimpleNamespace(rag=SimpleNamespace(max_query_chars=100)),
    )
    log = _make_log(tmp_path)
    log.start_session()
    log.append(ROLE_INTERVIEWER, "短句。" + "长" * 300 + "。")
    log.append(ROLE_INTERVIEWER, "最新的问题是什么？")

    query = log.interviewer_query()

    assert query == "最新的问题是什么？"


def test_interviewer_query_falls_back_to_default_without_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """配置没加载时用 DEFAULT_QUERY_MAX_CHARS（500），两句都装得下。"""
    monkeypatch.setattr(dialogue_log_module, "current_config", lambda: None)
    log = _make_log(tmp_path)
    log.start_session()
    log.append(ROLE_INTERVIEWER, "短句。" + "长" * 300 + "。")
    log.append(ROLE_INTERVIEWER, "最新的问题是什么？")

    query = log.interviewer_query()

    assert query == "短句。" + "长" * 300 + "。最新的问题是什么？"


def test_tail_by_sentences_keeps_whole_sentences() -> None:
    """尾部截断按句子边界累计整句；单句超限时截单句的尾部。"""
    text = "一二三四五。" * 3

    assert _tail_by_sentences(text, 100) == text
    assert _tail_by_sentences(text, 12) == "一二三四五。一二三四五。"
    assert _tail_by_sentences(text, 5) == "二三四五。"
    assert _tail_by_sentences("", 10) == ""
    assert _tail_by_sentences(text, 0) == ""


def test_latest_text_returns_last_sentence(tmp_path: Path) -> None:
    """latest_text 取最后一条句子，按角色过滤时跳过别的角色。"""
    log = _make_log(tmp_path)
    log.start_session()
    log.append(ROLE_INTERVIEWER, "第一句面试官的话。")
    log.append(ROLE_SELF, "我的回答。")

    assert log.latest_text() == "我的回答。"
    assert log.latest_text(ROLE_INTERVIEWER) == "第一句面试官的话。"
    assert log.latest_is_question(ROLE_INTERVIEWER) is False


def test_latest_text_strips_question_marker(tmp_path: Path) -> None:
    """问题标记行的 ``**[问题]**`` 前缀被剥掉，正文原样返回。"""
    log = _make_log(tmp_path)
    log.start_session()
    log.append(ROLE_SELF, "我的回答。")
    log.mark_question("什么是闭包？")

    assert log.latest_text(ROLE_INTERVIEWER) == "什么是闭包？"
    assert log.latest_is_question(ROLE_INTERVIEWER) is True
    assert log.latest_text() == "什么是闭包？"


def test_latest_text_empty_without_sentences(tmp_path: Path) -> None:
    """没有句子或没有该角色的句子时返回空串。"""
    log = _make_log(tmp_path)
    assert log.latest_text() == ""
    log.start_session()
    log.append(ROLE_SELF, "只有我说的话。")

    assert log.latest_text() == "只有我说的话。"
    assert log.latest_text(ROLE_INTERVIEWER) == ""
    assert log.latest_is_question(ROLE_INTERVIEWER) is False


def test_latest_role_returns_last_sentence_role(tmp_path: Path) -> None:
    """latest_role 取最后一条句子的角色，没有句子时是 None。"""
    log = _make_log(tmp_path)
    assert log.latest_role() is None
    log.start_session()
    assert log.latest_role() is None

    log.append(ROLE_INTERVIEWER, "面试官的话。")
    assert log.latest_role() == ROLE_INTERVIEWER
    log.mark_question("我自己的话也能当问题。", role=ROLE_SELF)
    assert log.latest_role() == ROLE_SELF


def test_clear_keeps_old_file_and_starts_new(tmp_path: Path) -> None:
    """clear 封存旧文件并重开一轮，返回新会话 ID。"""
    log = _make_log(tmp_path)
    first_id = log.start_session()
    log.append(ROLE_SELF, "旧会话的句子")
    old_path = log.session_path

    new_id = log.clear()

    assert new_id != first_id
    assert SESSION_ID_PATTERN.match(new_id)
    assert log.session_id == new_id
    assert log.session_path != old_path
    # 旧文件原样保留
    assert old_path is not None and old_path.exists()
    assert "旧会话的句子" in old_path.read_text(encoding="utf-8")
    # 新会话从空白开始
    assert log.full_text == ""
    assert len(_session_files(log)) == 2


def test_start_session_dedups_same_second_names(tmp_path: Path) -> None:
    """同一秒内连续重开时文件名加序号，互不覆盖。"""
    log = _make_log(tmp_path)
    ids = [log.start_session() for _ in range(10)]

    assert len(set(ids)) == 10
    assert all(SESSION_ID_PATTERN.match(session_id) for session_id in ids)
    assert len(_session_files(log)) == 10