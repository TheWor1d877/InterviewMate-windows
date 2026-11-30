"""项目模式的界面控件。

项目模式复用主界面：输入框的位置换成一条按钮条，内容区在查看上下文时
切成上下文视图。上下文不常驻，只有点「查看当前上下文」才显示，点「返回」
回到原来的两栏。控件本身不调 M4 核心，动作由 app 层的按钮事件触发。

挂着还没发送的截图时，上下文文本上方先给一行尺寸与半块字符缩略图，
见《4-截图输入与多模态》项目模式截图一节。
"""

from __future__ import annotations

import base64
from io import BytesIO
from typing import Any

from PIL import Image
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Static

from app.core.project_events import ProjectSnapshot

__all__ = [
    "ProjectActionBar",
    "ProjectContextView",
    "ProjectTranscriptPanel",
    "THUMBNAIL_COLUMNS",
]


# 缩略图固定 40 列，每个字符两像素行，见《4-截图输入与多模态》项目模式截图一节
THUMBNAIL_COLUMNS = 40
# 半块字符：上半部作前景色、下半部作背景色，一个字符顶两像素行
_HALF_BLOCK = "▀"
# 图片解不出来时的降级文案，只保留一行，不影响上下文渲染
_FALLBACK_LINE = "[截图] 已挂到待发送项"
_RGB_BYTES_PER_PIXEL = 3


def _thumbnail(data_url: str) -> tuple[str, Text] | None:
    """把待发送的截图压成半块字符缩略图。

    尺寸按原图解出，格式取图片自身的格式名；缩略图固定
    :data:`THUMBNAIL_COLUMNS` 列宽，高度按原图比例换算成字符行，每格用
    ``▀``，上半部像素作前景色、下半部像素作背景色。

    :param data_url: 图片的 data URL。
    :returns: ``(元信息行, 缩略图)``；data URL 解不出图片时是 None。
    """
    payload = data_url.partition(",")[2]
    if not payload:
        return None
    try:
        raw = base64.b64decode(payload)
        with Image.open(BytesIO(raw)) as opened:
            opened.load()
            width, height = opened.size
            name = (opened.format or "PNG").upper()
            rgb = opened.convert("RGB")
    except Exception:
        return None
    # 每字符两像素行，行数按比例四舍五入到整字符行，长宽比尽量贴近原图
    rows = max(1, round(height * THUMBNAIL_COLUMNS / width / 2))
    small = rgb.resize((THUMBNAIL_COLUMNS, rows * 2), Image.Resampling.LANCZOS)
    pixels = small.tobytes()
    stride = THUMBNAIL_COLUMNS * _RGB_BYTES_PER_PIXEL
    thumb = Text()
    for row in range(rows):
        top = row * 2 * stride
        bottom = top + stride
        for col in range(THUMBNAIL_COLUMNS):
            offset = col * _RGB_BYTES_PER_PIXEL
            upper = _hex(pixels[top + offset : top + offset + _RGB_BYTES_PER_PIXEL])
            lower = _hex(pixels[bottom + offset : bottom + offset + _RGB_BYTES_PER_PIXEL])
            thumb.append(_HALF_BLOCK, style=f"{upper} on {lower}")
        thumb.append("\n")
    meta = f"待发送截图  {width}×{height}  {name}"
    return meta, thumb


def _hex(pixel: bytes) -> str:
    """把三个字节的 RGB 值转成 Rich 认的 ``#rrggbb``。

    :param pixel: 长度为 3 的字节串。
    :returns: ``#rrggbb`` 形式的颜色串。
    """
    return f"#{pixel[0]:02x}{pixel[1]:02x}{pixel[2]:02x}"


class ProjectActionBar(Horizontal):
    """项目模式底部按钮条：清空上下文、查看上下文。"""

    def compose(self) -> ComposeResult:
        """产出两个动作按钮。"""
        yield Button("清空上下文", id="project-clear-context")
        yield Button("查看上下文", id="project-context-toggle")


class ProjectTranscriptPanel(Static):
    """项目上下文的只读文本区，挂着待发送截图时先显示缩略图。"""

    can_focus = False

    def __init__(self, **kwargs: Any) -> None:
        self._snapshot = ProjectSnapshot()
        self._pending_key = ""
        self._pending_block: tuple[str, Text] | None = None
        super().__init__("", markup=False, **kwargs)

    def show_snapshot(self, snapshot: ProjectSnapshot) -> None:
        """显示完整快照。"""
        self._snapshot = snapshot
        self.refresh(layout=True)

    def render(self) -> Text:
        """先渲染待发送截图的缩略图，再渲染模型上下文。"""
        text = Text()
        block = self._pending()
        if block is not None:
            meta, thumbnail = block
            text.append(meta + "\n")
            text.append_text(thumbnail)
            text.append("\n")
        text.append(self._snapshot.context or "暂无项目上下文")
        return text

    def _pending(self) -> tuple[str, Text] | None:
        """按 pending_image 缓存缩略图，图片没变不重算。"""
        key = self._snapshot.pending_image
        if not key:
            self._pending_key = ""
            self._pending_block = None
            return None
        if key != self._pending_key:
            self._pending_key = key
            self._pending_block = _thumbnail(key) or (_FALLBACK_LINE, Text())
        return self._pending_block


class ProjectContextView(Vertical):
    """项目上下文视图：标题与返回按钮、可滚动的只读文本区。"""

    def __init__(self, **kwargs: Any) -> None:
        self._snapshot = ProjectSnapshot()
        self._transcript: ProjectTranscriptPanel | None = None
        super().__init__(**kwargs)

    def compose(self) -> ComposeResult:
        """产出一行操作按钮与一块滚动文本区。"""
        with Horizontal(id="project-context-heading"):
            yield Static("项目上下文", id="project-context-title", markup=False)
            yield Button("返回", id="project-context-back", compact=True)
        with VerticalScroll(id="project-context-scroll"):
            yield ProjectTranscriptPanel(id="project-transcript")

    def on_mount(self) -> None:
        """缓存文本区，先按空快照渲染一次。"""
        self._transcript = self.query_one("#project-transcript", ProjectTranscriptPanel)
        self.show_snapshot(self._snapshot)

    def show_snapshot(self, snapshot: ProjectSnapshot) -> None:
        """刷新上下文视图的内容。

        :param snapshot: 项目模式的完整快照。
        """
        self._snapshot = snapshot
        if self._transcript is not None:
            self._transcript.show_snapshot(snapshot)

    @property
    def snapshot(self) -> ProjectSnapshot:
        """当前显示的快照。"""
        return self._snapshot
