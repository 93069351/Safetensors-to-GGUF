# -*- coding: utf-8 -*-
"""Safetensors → GGUF 转换器（图形界面）。"""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

# 便携版 Python 是隔离模式（带 ._pth），不会自动把脚本目录加入 sys.path
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from PySide6.QtCore import Qt, QThread, QTimer, Signal, QSize, QSettings
from PySide6.QtGui import QIcon, QFont, QFontDatabase, QPixmap, QDragEnterEvent, QDropEvent, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListView,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

import pipeline
from pipeline import FORMATS, FORMAT_MAP, JobConfig, ModelInfo, estimate_output_bytes, human_size, inspect_model

APP_NAME = "Safetensors2GGUF"
APP_TITLE = "Safetensors → GGUF 转换器"
APP_AUTHOR = "By忧伤沙漏-QQ:986822925"
APP_VERSION = "1.2.0"
WINDOW_TITLE = f"{APP_TITLE}　　{APP_AUTHOR}"

# GPU（CUDA）可选组件：按需下载，不随主程序分发
GPU_PACK_TAG = "b12858"
GPU_PACK_FILES = [
    (
        "llama-b12858-bin-win-cuda-12.4-x64.zip",
        f"https://gh-proxy.com/https://github.com/ggml-org/llama.cpp/releases/download/{GPU_PACK_TAG}/llama-{GPU_PACK_TAG}-bin-win-cuda-12.4-x64.zip",
    ),
]


# ----------------------------------------------------------------------------
# 资源路径
# ----------------------------------------------------------------------------

def asset_path(name: str) -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    for cand in (base / name, base / "assets" / name, Path(__file__).resolve().parent / name):
        if cand.is_file():
            return cand
    return base / name


def human_params(weight_bytes: int) -> str:
    if weight_bytes <= 0:
        return "未知"
    p = weight_bytes / 2.0
    if p >= 1e9:
        return f"{p / 1e9:.1f}B"
    if p >= 1e6:
        return f"{p / 1e6:.0f}M"
    return f"{p / 1e3:.0f}K"


# ----------------------------------------------------------------------------
# 样式表
# ----------------------------------------------------------------------------

THEMES = {
    "light": dict(
        bg="#F4F6FB", card="#FFFFFF", card_border="#E7EAF3",
        scroll="#D5DCEE", scroll_hover="#BFC9E4",
        step_bg="#EFF3FF", text_pri="#1C2232", text_sec="#5C6478",
        text_mut="#8A92A9", desc="#7A8399",
        input_bg="#FAFBFE", input_border="#E2E7F4", input_border_hover="#CFD8F0",
        input_focus="#8FA4FF", input_focus_bg="#FFFFFF", input_text="#232A3B",
        dis_text="#A9B0C4", dis_bg="#F6F7FB",
        ghost_bg="#FFFFFF", ghost_border="#DDE3F1", ghost_text="#3B4358",
        ghost_hover_bg="#F6F8FF", ghost_hover_border="#B6C4FF", ghost_hover_text="#3A4CD8",
        seg_bg="#F1F4FB", seg_border="#E2E7F4", seg_text="#5C6478",
        log_bg="#F8FAFE", log_border="#E7EAF3", log_text="#3D4459",
        bar_bg="#ECF0FA",
        hover_row="#EEF2FF", hover_row_text="#3A4CD8",
        grad="stop:0 #4C6BFE, stop:0.5 #6A5BFF, stop:1 #8B5CF6",
        btn_grad="stop:0 #4C6BFE, stop:1 #7C5CFF",
        btn_grad_hover="stop:0 #5D79FF, stop:1 #8C6EFF",
        pill_idle=("#EEF1F8", "#6D7690", "#E1E6F3"),
        pill_run=("#EDF1FF", "#3B53E0", "#CBD6FF"),
        pill_ok=("#E9F8F0", "#0E9A57", "#BCE9D3"),
        pill_err=("#FDEEEE", "#D33B3B", "#F6CECA"),
        pill_warn=("#FFF7E8", "#B2730B", "#F5E0B4"),
        foot_bg="#FFFFFF", foot_border="#E7EAF3",
    ),
    "dark": dict(
        bg="#11141B", card="#191D27", card_border="#2A3040",
        scroll="#39415A", scroll_hover="#4A5470",
        step_bg="#223052", text_pri="#E9EDF7", text_sec="#AAB3C8",
        text_mut="#7F8AA3", desc="#93A0B8",
        input_bg="#1F2431", input_border="#2E3546", input_border_hover="#3D4763",
        input_focus="#5D79FF", input_focus_bg="#242A39", input_text="#E4E9F4",
        dis_text="#6B7488", dis_bg="#1A1E28",
        ghost_bg="#1F2431", ghost_border="#2E3546", ghost_text="#C6CEE0",
        ghost_hover_bg="#262C3B", ghost_hover_border="#41507A", ghost_hover_text="#B5C4FF",
        seg_bg="#1F2431", seg_border="#2E3546", seg_text="#AAB3C8",
        log_bg="#141821", log_border="#2A3040", log_text="#C7CFDF",
        bar_bg="#252B39",
        hover_row="#252C44", hover_row_text="#A9BBFF",
        grad="stop:0 #3A55E8, stop:0.5 #5340E0, stop:1 #6E3FD6",
        btn_grad="stop:0 #3F5BF5, stop:1 #6B4BE8",
        btn_grad_hover="stop:0 #5370FF, stop:1 #7C5CF5",
        pill_idle=("#232A38", "#96A1B8", "#333B4E"),
        pill_run=("#1E2A4D", "#A9BBFF", "#2F3F73"),
        pill_ok=("#14301F", "#4FD08A", "#1F4A32"),
        pill_err=("#341A1D", "#FF8F8F", "#52262A"),
        pill_warn=("#342810", "#F0B65A", "#54401A"),
        foot_bg="#161A23", foot_border="#262C3A",
    ),
}


def build_qss(theme: str, arrow_file: Path) -> str:
    p = THEMES.get(theme, THEMES["light"])
    arrow = str(arrow_file).replace("\\", "/")
    pi, pir, pib = p["pill_idle"]
    pr, prt, prb = p["pill_run"]
    po, pot, pob = p["pill_ok"]
    pe, pet, peb = p["pill_err"]
    pw, pwt, pwb = p["pill_warn"]
    return f"""
* {{ outline: none; }}

QWidget#root {{ background: {p["bg"]}; }}
QScrollArea {{ background: transparent; border: none; }}
QWidget#content {{ background: transparent; }}

QScrollBar:vertical {{
    background: transparent; width: 10px; margin: 2px 2px 2px 0;
}}
QScrollBar::handle:vertical {{
    background: {p["scroll"]}; border-radius: 5px; min-height: 32px;
}}
QScrollBar::handle:vertical:hover {{ background: {p["scroll_hover"]}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}

QFrame#header {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, {p["grad"]});
    border: none;
}}
QLabel#appTitle {{ color:#FFFFFF; font-size:18px; font-weight:700; }}
QLabel#appSub   {{ color: rgba(255,255,255,0.86); font-size:12px; }}
QLabel#verTag   {{
    color: rgba(255,255,255,0.92); font-size:11px; font-weight:600;
    background: rgba(255,255,255,0.16); border:1px solid rgba(255,255,255,0.28);
    border-radius:10px; padding: 2px 9px;
}}
QPushButton#themeBtn {{
    color:#FFFFFF; font-size:11.5px; font-weight:600;
    background: rgba(255,255,255,0.16); border:1px solid rgba(255,255,255,0.28);
    border-radius:10px; padding: 3px 10px; min-height:24px;
}}
QPushButton#themeBtn:hover {{ background: rgba(255,255,255,0.28); }}
QPushButton#themeBtn:pressed {{ background: rgba(255,255,255,0.36); }}

QFrame#card {{
    background:{p["card"]};
    border:1px solid {p["card_border"]};
    border-radius:14px;
}}
QLabel#stepNo {{
    background:{p["step_bg"]}; color:#4C6BFE; border-radius:11px;
    font-size:11px; font-weight:700; min-width:22px; max-width:22px;
    min-height:22px; max-height:22px;
}}
QLabel#cardTitle {{ color:{p["text_pri"]}; font-size:13.5px; font-weight:700; }}
QLabel#cardHint  {{ color:{p["text_mut"]}; font-size:11px; }}
QLabel#fieldLabel{{ color:{p["text_sec"]}; font-size:11.5px; }}
QLabel#infoLine  {{ color:{p["text_sec"]}; font-size:11.5px; }}
QLabel#fmtDesc   {{ color:{p["desc"]}; font-size:11px; }}

QLineEdit {{
    background:{p["input_bg"]}; border:1px solid {p["input_border"]}; border-radius:9px;
    padding: 0 12px; min-height:36px; color:{p["input_text"]}; font-size:12.5px;
    selection-background-color:#4C6BFE; selection-color:#FFFFFF;
}}
QLineEdit:hover {{ border:1px solid {p["input_border_hover"]}; }}
QLineEdit:focus {{ border:1px solid {p["input_focus"]}; background:{p["input_focus_bg"]}; }}
QLineEdit:disabled {{ color:{p["dis_text"]}; background:{p["dis_bg"]}; }}

QComboBox {{
    background:{p["input_bg"]}; border:1px solid {p["input_border"]}; border-radius:9px;
    padding: 0 12px; min-height:36px; color:{p["input_text"]}; font-size:12.5px;
}}
QComboBox:hover {{ border:1px solid {p["input_border_hover"]}; }}
QComboBox:focus {{ border:1px solid {p["input_focus"]}; background:{p["input_focus_bg"]}; }}
QComboBox::drop-down {{ border:none; width:28px; }}
QComboBox::down-arrow {{ image: url("{arrow}"); width:12px; height:12px; }}
QComboBox QAbstractItemView {{
    background:{p["card"]}; border:1px solid {p["input_border"]}; border-radius:10px;
    padding:6px; outline:none; color:{p["input_text"]};
    selection-background-color:{p["hover_row"]}; selection-color:{p["hover_row_text"]};
    font-size:12.5px;
}}
QComboBox QAbstractItemView::item {{ min-height:30px; padding-left:8px; border-radius:6px; }}

QSpinBox {{
    background:{p["input_bg"]}; border:1px solid {p["input_border"]}; border-radius:9px;
    padding: 0 10px; min-height:36px; color:{p["input_text"]}; font-size:12.5px;
    selection-background-color:#4C6BFE;
}}
QSpinBox:focus {{ border:1px solid {p["input_focus"]}; background:{p["input_focus_bg"]}; }}
QSpinBox:disabled {{ color:{p["dis_text"]}; background:{p["dis_bg"]}; }}
QSpinBox::up-button, QSpinBox::down-button {{ width:0; border:none; }}

QFrame#segWrap {{
    background:{p["seg_bg"]}; border:1px solid {p["seg_border"]}; border-radius:10px;
}}
QPushButton#seg {{
    background:transparent; border:none; border-radius:8px;
    min-height:28px; padding: 0 16px; color:{p["seg_text"]};
    font-size:12px; font-weight:600;
}}
QPushButton#seg:hover {{ color:{p["text_pri"]}; }}
QPushButton#seg:checked {{ background:#4C6BFE; color:#FFFFFF; }}

QPushButton#primary {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, {p["btn_grad"]});
    color:#FFFFFF; border:none; border-radius:10px;
    min-height:40px; padding: 0 26px; font-size:13px; font-weight:700;
}}
QPushButton#primary:hover {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, {p["btn_grad_hover"]});
}}
QPushButton#primary:pressed {{ background:#3D56E2; }}
QPushButton#primary:disabled {{ background:{p["dis_bg"]}; color:{p["dis_text"]}; }}

QPushButton#ghost {{
    background:{p["ghost_bg"]}; border:1px solid {p["ghost_border"]}; border-radius:9px;
    min-height:36px; padding: 0 16px; color:{p["ghost_text"]}; font-size:12.5px;
}}
QPushButton#ghost:hover {{ border:1px solid {p["ghost_hover_border"]}; background:{p["ghost_hover_bg"]}; color:{p["ghost_hover_text"]}; }}
QPushButton#ghost:pressed {{ background:{p["seg_bg"]}; }}
QPushButton#ghost:disabled {{ color:{p["dis_text"]}; border-color:{p["card_border"]}; background:{p["dis_bg"]}; }}

QPushButton#link {{
    background:transparent; border:none; color:#6B84FF; font-size:11.5px; padding:2px 6px;
}}
QPushButton#link:hover {{ color:#8FA4FF; text-decoration: underline; }}
QPushButton#link:disabled {{ color:{p["dis_text"]}; }}

QCheckBox {{ color:{p["text_sec"]}; font-size:12px; spacing:8px; }}
QCheckBox::indicator {{
    width:16px; height:16px; border-radius:5px;
    border:1px solid {p["input_border"]}; background:{p["input_bg"]};
}}
QCheckBox::indicator:hover {{ border:1px solid {p["input_focus"]}; }}
QCheckBox::indicator:checked {{ background:#4C6BFE; border:1px solid #4C6BFE; }}
QCheckBox:disabled {{ color:{p["dis_text"]}; }}

QProgressBar {{
    border:none; border-radius:6px; background:{p["bar_bg"]}; min-height:12px; max-height:12px;
    color: transparent;
}}
QProgressBar::chunk {{
    border-radius:6px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #4C6BFE, stop:1 #8B5CF6);
}}

QTextEdit#log {{
    background:{p["log_bg"]}; border:1px solid {p["log_border"]}; border-radius:10px;
    padding: 8px 10px; color:{p["log_text"]};
    font-family: "Consolas", "Microsoft YaHei UI", "Microsoft YaHei";
    font-size: 11.5px;
}}

QLabel#pill {{
    border-radius:11px; padding: 3px 12px; font-size:11.5px; font-weight:600;
}}
QLabel#pill[state="idle"] {{ background:{pi}; color:{pir}; border:1px solid {pib}; }}
QLabel#pill[state="run"]  {{ background:{pr}; color:{prt}; border:1px solid {prb}; }}
QLabel#pill[state="ok"]   {{ background:{po}; color:{pot}; border:1px solid {pob}; }}
QLabel#pill[state="err"]  {{ background:{pe}; color:{pet}; border:1px solid {peb}; }}
QLabel#pill[state="warn"] {{ background:{pw}; color:{pwt}; border:1px solid {pwb}; }}

QLabel#statusText {{ color:{p["text_mut"]}; font-size:11.5px; }}
QLabel#pctText {{ color:{p["text_pri"]}; font-size:12.5px; font-weight:700; }}

QLabel#footNote {{ color:{p["text_mut"]}; font-size:11px; }}

QFrame#footer {{ background:{p["foot_bg"]}; border-top:1px solid {p["foot_border"]}; }}

QTabWidget#tabs::pane {{ border:none; background:transparent; }}
QTabWidget#tabs::tab-bar {{ alignment:left; }}
QTabBar {{ background:transparent; qproperty-drawBase:0; }}
QTabBar::tab {{
    background:{p["seg_bg"]}; color:{p["seg_text"]};
    border:1px solid {p["seg_border"]}; border-radius:9px;
    padding: 6px 18px; margin-right:6px; margin-bottom:2px;
    font-size:12px; font-weight:600; min-width:96px;
}}
QTabBar::tab:hover {{ color:{p["text_pri"]}; border-color:{p["input_border_hover"]}; }}
QTabBar::tab:selected {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #4C6BFE, stop:1 #8B5CF6);
    color:#FFFFFF; border:1px solid transparent;
}}

QTableWidget {{
    background:{p["input_bg"]}; alternate-background-color:{p["input_bg"]};
    border:1px solid {p["log_border"]}; border-radius:10px;
    color:{p["input_text"]}; font-size:12px;
    gridline-color:{p["card_border"]};
    selection-background-color:{p["hover_row"]}; selection-color:{p["hover_row_text"]};
}}
QTableWidget::item {{ padding: 4px 8px; border:none; }}
QHeaderView::section {{
    background:{p["seg_bg"]}; color:{p["text_sec"]};
    border:none; border-bottom:1px solid {p["seg_border"]};
    padding: 6px 8px; font-size:11.5px; font-weight:700;
}}
QTableCornerButton::section {{ background:{p["seg_bg"]}; border:none; }}
QTableWidget QScrollBar:vertical {{ background:transparent; width:9px; }}

QToolTip {{
    background:#242C41; color:#F2F5FF; border:none; padding:6px 9px;
    border-radius:7px; font-size:11px;
}}
"""


# ----------------------------------------------------------------------------
# 后台线程
# ----------------------------------------------------------------------------

class Hook:
    def __init__(self, worker):
        self.worker = worker
        self.cancel = worker.cancel_event

    def log(self, text, level="info"):
        self.worker.sig_log.emit(str(text), level)

    def phase(self, label):
        self.worker.sig_phase.emit(str(label))

    def progress(self, cur, total):
        self.worker.sig_progress.emit(int(cur), int(total))


class Worker(QThread):
    sig_log = Signal(str, str)
    sig_phase = Signal(str)
    sig_progress = Signal(int, int)
    sig_done = Signal(dict)
    sig_fail = Signal(str)
    sig_cancel = Signal()

    def __init__(self, cfg: JobConfig, parent=None):
        super().__init__(parent)
        self.cfg = cfg
        self.cancel_event = threading.Event()

    def cancel(self):
        self.cancel_event.set()

    def run(self):
        try:
            res = pipeline.run_job(self.cfg, Hook(self))
        except pipeline.CancelledError:
            self.sig_cancel.emit()
            return
        except Exception as exc:  # noqa: BLE001
            self.sig_fail.emit(str(exc))
            return
        self.sig_done.emit(res)


class GpuInstallWorker(QThread):
    """下载并解压可选的 GPU（CUDA）组件到 runtime\\gpu\\llama。"""

    sig_log = Signal(str, str)
    sig_progress = Signal(int, int)
    sig_done = Signal(bool, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._stop = threading.Event()

    def request_cancel(self):
        self._stop.set()

    def _download(self, url: str, target: Path, base: int, total: int):
        req = urllib.request.Request(url, headers={"User-Agent": "Safetensors2GGUF"})
        got = 0
        with urllib.request.urlopen(req, timeout=60) as resp, open(target, "wb") as f:
            while True:
                if self._stop.is_set():
                    raise RuntimeError("已取消")
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                self.sig_progress.emit(base + got, total)

    def run(self):
        try:
            root = pipeline.runtime_root()
            work = root / "gpu"
            work.mkdir(parents=True, exist_ok=True)
            dl = work / "_dl"
            dl.mkdir(parents=True, exist_ok=True)
            dest = work / "llama"
            dest.mkdir(parents=True, exist_ok=True)

            self.sig_log.emit("开始下载 GPU（CUDA）组件（约 350 MB），请保持网络畅通…", "warn")
            total = 0
            plans = []
            for name, url in GPU_PACK_FILES:
                t = dl / name
                size = 0
                try:
                    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Safetensors2GGUF"})
                    with urllib.request.urlopen(req, timeout=30) as r:
                        size = int(r.headers.get("Content-Length") or 0)
                except Exception:  # noqa: BLE001
                    size = 0
                if t.is_file() and size and t.stat().st_size == size:
                    self.sig_log.emit(f"已存在，跳过下载：{name}", "info")
                else:
                    plans.append((name, url, t, size))
                total += size

            done_bytes = 0
            for name, url, t, size in plans:
                self.sig_log.emit(f"下载中：{name}", "info")
                self._download(url, t, done_bytes, max(total, 1))
                done_bytes += t.stat().st_size
            if not plans:
                done_bytes = sum((dl / n).stat().st_size for n, _ in GPU_PACK_FILES if (dl / n).is_file())
                total = done_bytes

            self.sig_log.emit("下载完成，正在解压安装…", "info")
            for name, _ in GPU_PACK_FILES:
                z = dl / name
                if not z.is_file():
                    raise RuntimeError(f"缺少安装包：{name}")
                with zipfile.ZipFile(z) as zf:
                    members = [m for m in zf.infolist() if not m.is_dir()]
                    for i, m in enumerate(members):
                        if self._stop.is_set():
                            raise RuntimeError("已取消")
                        parts = Path(m.filename).parts
                        # 官方包既有「根目录直接放文件」，也有「套一层发布文件夹」两种情况
                        rel = Path(*parts[1:]) if len(parts) > 1 else Path(parts[0])
                        out = dest / rel
                        out.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(m) as src, open(out, "wb") as f:
                            shutil.copyfileobj(src, f, 1024 * 512)
                        self.sig_progress.emit(i + 1, max(len(members), 1))

            q = dest / "llama-quantize.exe"
            if not q.is_file():
                raise RuntimeError("安装后未找到 llama-quantize.exe，压缩包结构可能已变化")
            self.sig_log.emit(f"GPU（CUDA）组件已就绪：{dest}", "ok")
            self.sig_done.emit(True, str(dest))
        except Exception as exc:  # noqa: BLE001
            self.sig_done.emit(False, str(exc))


# ----------------------------------------------------------------------------
# 主窗口
# ----------------------------------------------------------------------------


class Card(QFrame):
    def __init__(self, no: str, title: str, hint: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(18, 15, 18, 16)
        self.body.setSpacing(11)

        head = QHBoxLayout()
        head.setSpacing(9)
        badge = QLabel(no)
        badge.setObjectName("stepNo")
        badge.setAlignment(Qt.AlignCenter)
        t = QLabel(title)
        t.setObjectName("cardTitle")
        head.addWidget(badge)
        head.addWidget(t)
        if hint:
            h = QLabel(hint)
            h.setObjectName("cardHint")
            head.addSpacing(2)
            head.addWidget(h)
        head.addStretch(1)
        self.head = head
        self.body.addLayout(head)


class MainWindow(QMainWindow):
    def __init__(self, theme: str | None = None):
        super().__init__()
        self.settings = QSettings("忧伤沙漏", "Safetensors2GGUF")
        self.theme = theme if theme in THEMES else str(self.settings.value("theme", "light") or "light")
        if self.theme not in THEMES:
            self.theme = "light"

        self.setWindowTitle(WINDOW_TITLE)
        self.setMinimumSize(860, 540)
        self.resize(980, 820)
        self.setAcceptDrops(True)

        icon_file = asset_path("icon.ico")
        if icon_file.is_file():
            self.setWindowIcon(QIcon(str(icon_file)))

        self.model_info: ModelInfo | None = None
        self.worker: Worker | None = None
        self.out_manual = False
        self.last_output: Path | None = None
        self._phase_text = ""

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        outer.addWidget(self._build_header())

        self.tabs = QTabWidget()
        self.tabs.setObjectName("tabs")
        self.tabs.setDocumentMode(True)
        page_single = self._build_single_page()
        page_batch = self._build_batch_page()
        self.tabs.addTab(self._make_scroll(page_single), "单模型转换")
        self.tabs.addTab(self._make_scroll(page_batch), "批量排队转换")
        self.tabs.currentChanged.connect(self._on_tab_changed)

        host = QWidget()
        host.setObjectName("content")
        hv = QVBoxLayout(host)
        hv.setContentsMargins(20, 10, 20, 0)
        hv.setSpacing(0)
        hv.addWidget(self.tabs)
        outer.addWidget(host, 1)

        outer.addWidget(self._build_footer())

        # 按可用屏幕高度给定一个合适的初始高度：屏幕够高就一次把内容全部显示出来，
        # 屏幕矮（如 768p）时也不会把底部按钮栏顶出可视区，内容改为内部滚动。
        try:
            scr = QApplication.primaryScreen()
            avail = scr.availableGeometry().height() if scr else 900
            want = max(620, min(980, avail - 40))
            self.resize(980, want)
        except Exception:  # noqa: BLE001
            pass

        self._mode_fmt = {"convert": "F16", "quant": "Q4_K_M"}
        self.mode = None
        self._set_mode("quant", remember=False)

        self.bq_items = []          # [{input, status, output}]
        self.bq_index = -1
        self.bq_worker = None
        self.bq_running = False
        self.bq_abort = False
        self.bq_mode = None
        self._bq_mode_fmt = {"convert": "F16", "quant": "Q4_K_M"}
        self._set_bq_mode("quant", remember=False)
        self._bq_refresh()
        self._refresh_engine_ui()

        self._apply_theme()
        self._refresh_estimate()
        self._set_state("idle")
        self._log("准备就绪，先选择模型目录或 .safetensors 文件。", "muted")
        self._blog("批量模式：添加多个模型目录后点「开始队列」，将按顺序逐个转换。", "muted")
        self._on_tab_changed(0)

    # ---------------- UI 构造 ----------------

    def _build_header(self) -> QWidget:
        header = QFrame()
        header.setObjectName("header")
        header.setFixedHeight(86)
        h = QHBoxLayout(header)
        h.setContentsMargins(24, 0, 24, 0)
        h.setSpacing(14)

        logo = QLabel()
        logo.setFixedSize(46, 46)
        ico = asset_path("icon.ico")
        if ico.is_file():
            logo.setPixmap(QIcon(str(ico)).pixmap(QSize(46, 46)))
        h.addWidget(logo)

        v = QVBoxLayout()
        v.setSpacing(2)
        t = QLabel(APP_TITLE)
        t.setObjectName("appTitle")
        s = QLabel("safetensors 模型 → GGUF 格式转换 · 一键量化（F16 / Q8_0 / Q4_K_M …）")
        s.setObjectName("appSub")
        v.addWidget(t)
        v.addWidget(s)
        h.addLayout(v)
        h.addStretch(1)

        tag = QLabel(f"v{APP_VERSION}")
        tag.setObjectName("verTag")

        self.theme_btn = QPushButton("深色模式")
        self.theme_btn.setObjectName("themeBtn")
        self.theme_btn.setCursor(Qt.PointingHandCursor)
        self.theme_btn.setToolTip("切换界面风格（浅色 / 深色），设置会被记住")
        self.theme_btn.clicked.connect(self._toggle_theme)

        h.addWidget(self.theme_btn, 0, Qt.AlignVCenter)
        h.addWidget(tag, 0, Qt.AlignVCenter)
        return header

    def _make_scroll(self, page: QWidget) -> QScrollArea:
        s = QScrollArea()
        s.setWidgetResizable(True)
        s.setFrameShape(QFrame.NoFrame)
        s.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        s.setWidget(page)
        # 显式给滚动区一个很小的最小高度，否则它会被内容的 minSizeHint 顶住，
        # 窗口没最大化时底部按钮栏会被挤出可视区。
        s.setMinimumHeight(150)
        s.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        if not hasattr(self, "scroll"):
            self.scroll = s
        return s

    def _build_single_page(self) -> QWidget:
        page = QWidget()
        page.setObjectName("content")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 8, 0, 4)
        lay.setSpacing(10)
        lay.addWidget(self._build_input_card())
        lay.addWidget(self._build_output_card())
        lay.addWidget(self._build_run_card(), 1)
        return page

    def _build_batch_page(self) -> QWidget:
        page = QWidget()
        page.setObjectName("content")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 8, 0, 4)
        lay.setSpacing(10)

        card = Card("01", "模型队列", "一次添加多个模型，按顺序自动排队转换")
        row = QHBoxLayout()
        row.setSpacing(8)
        b_add = QPushButton("添加模型目录…")
        b_add.setObjectName("ghost")
        b_add.clicked.connect(self._bq_add_dirs)
        b_scan = QPushButton("扫描父目录…")
        b_scan.setObjectName("ghost")
        b_scan.setToolTip("选一个大目录，自动找出其下所有含 config.json + *.safetensors 的模型文件夹")
        b_scan.clicked.connect(self._bq_scan_root)
        b_del = QPushButton("移除所选")
        b_del.setObjectName("ghost")
        b_del.clicked.connect(self._bq_remove)
        b_clr = QPushButton("清空")
        b_clr.setObjectName("ghost")
        b_clr.clicked.connect(self._bq_clear)
        self.bq_count = QLabel("0 个模型")
        self.bq_count.setObjectName("cardHint")
        row.addWidget(b_add)
        row.addWidget(b_scan)
        row.addWidget(b_del)
        row.addWidget(b_clr)
        row.addStretch(1)
        row.addWidget(self.bq_count)
        card.body.addLayout(row)

        self.bq_table = QTableWidget(0, 3)
        self.bq_table.setHorizontalHeaderLabels(["模型目录 / 文件", "状态", "输出文件"])
        self.bq_table.verticalHeader().setVisible(False)
        self.bq_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.bq_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.bq_table.setAlternatingRowColors(False)
        hh = self.bq_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.Stretch)
        hh.setSectionResizeMode(1, QHeaderView.Fixed)
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        self.bq_table.setColumnWidth(1, 96)
        self.bq_table.setMinimumHeight(132)
        self.bq_table.setMaximumHeight(212)
        card.body.addWidget(self.bq_table)
        lay.addWidget(card)

        card2 = Card("02", "统一输出与量化", "队列里所有模型共用这套设置，逐个执行")
        r1 = QHBoxLayout()
        r1.setSpacing(8)
        self.bq_out_edit = QLineEdit()
        self.bq_out_edit.setPlaceholderText("输出目录（留空则各自输出到模型同目录）")
        b_out = QPushButton("选择目录")
        b_out.setObjectName("ghost")
        b_out.clicked.connect(self._bq_pick_out)
        r1.addWidget(self.bq_out_edit, 1)
        r1.addWidget(b_out)
        card2.body.addLayout(r1)

        r2 = QHBoxLayout()
        r2.setSpacing(10)
        lb1 = QLabel("处理方式")
        lb1.setObjectName("fieldLabel")
        self.bq_seg = QFrame()
        self.bq_seg.setObjectName("segWrap")
        sg = QHBoxLayout(self.bq_seg)
        sg.setContentsMargins(3, 3, 3, 3)
        sg.setSpacing(2)
        self.bq_btn_convert = QPushButton("只转换格式")
        self.bq_btn_quant = QPushButton("转换 + 量化")
        self.bq_group = QButtonGroup(self)
        self.bq_group.setExclusive(True)
        for b, m in ((self.bq_btn_convert, "convert"), (self.bq_btn_quant, "quant")):
            b.setObjectName("seg")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setProperty("mode", m)
            sg.addWidget(b)
            self.bq_group.addButton(b)
        self.bq_group.buttonClicked.connect(lambda btn: self._set_bq_mode(btn.property("mode")))
        r2.addWidget(lb1, 0, Qt.AlignVCenter)
        r2.addWidget(self.bq_seg, 0, Qt.AlignVCenter)
        self.bq_lb_fmt = QLabel("量化档位")
        self.bq_lb_fmt.setObjectName("fieldLabel")
        self.bq_fmt_box = QComboBox()
        self.bq_fmt_box.setMinimumWidth(230)
        lb2 = QLabel("线程")
        lb2.setObjectName("fieldLabel")
        self.bq_thread = QSpinBox()
        self.bq_thread.setRange(0, 128)
        self.bq_thread.setFixedWidth(80)
        self.bq_thread.setValue(min(16, max(4, (os.cpu_count() or 8) // 2)))
        r2.addStretch(1)
        r2.addWidget(self.bq_lb_fmt, 0, Qt.AlignVCenter)
        r2.addWidget(self.bq_fmt_box, 0, Qt.AlignVCenter)
        r2.addWidget(lb2, 0, Qt.AlignVCenter)
        r2.addWidget(self.bq_thread, 0, Qt.AlignVCenter)
        card2.body.addLayout(r2)

        r2b = QHBoxLayout()
        r2b.setSpacing(8)
        lb_e = QLabel("计算引擎")
        lb_e.setObjectName("fieldLabel")
        self.bq_engine = QComboBox()
        self.bq_engine.addItem("CPU（内置）", "cpu")
        self.bq_engine.addItem("GPU（CUDA）", "cuda")
        self.bq_engine.setFixedWidth(150)
        self.bq_engine.currentIndexChanged.connect(lambda *_: self._on_engine_changed("batch"))
        self.bq_engine_stat = QLabel("")
        self.bq_engine_stat.setObjectName("fmtDesc")
        r2b.addWidget(lb_e, 0, Qt.AlignVCenter)
        r2b.addWidget(self.bq_engine, 0, Qt.AlignVCenter)
        r2b.addWidget(self.bq_engine_stat, 1)
        card2.body.addLayout(r2b)

        r3 = QHBoxLayout()
        r3.setSpacing(20)
        self.bq_keep = QCheckBox("保留中间 F16 文件")
        self.bq_open = QCheckBox("全部完成后打开输出目录")
        self.bq_open.setChecked(True)
        r3.addWidget(self.bq_keep)
        r3.addWidget(self.bq_open)
        r3.addStretch(1)
        card2.body.addLayout(r3)
        lay.addWidget(card2)

        card3 = Card("03", "队列执行", "逐个模型串行转换，可随时停止")
        top = QHBoxLayout()
        top.setSpacing(10)
        self.bq_pill = QLabel("待机")
        self.bq_pill.setObjectName("pill")
        self.bq_pill.setProperty("state", "idle")
        self.bq_pct = QLabel("0 / 0")
        self.bq_pct.setObjectName("pctText")
        top.addWidget(self.bq_pill)
        top.addStretch(1)
        top.addWidget(self.bq_pct)
        card3.body.addLayout(top)
        self.bq_bar = QProgressBar()
        self.bq_bar.setRange(0, 100)
        self.bq_bar.setValue(0)
        self.bq_bar.setTextVisible(False)
        card3.body.addWidget(self.bq_bar)
        self.bq_status = QLabel("队列为空，先添加模型目录")
        self.bq_status.setObjectName("statusText")
        self.bq_status.setWordWrap(True)
        card3.body.addWidget(self.bq_status)

        head = QHBoxLayout()
        head.setSpacing(4)
        lt = QLabel("运行日志")
        lt.setObjectName("fieldLabel")
        self.bq_btn_copy = QPushButton("复制")
        self.bq_btn_copy.setObjectName("link")
        self.bq_btn_copy.clicked.connect(lambda: QApplication.clipboard().setText(self.bq_log.toPlainText()))
        self.bq_btn_clear = QPushButton("清空")
        self.bq_btn_clear.setObjectName("link")
        self.bq_btn_clear.clicked.connect(lambda: self.bq_log.clear())
        head.addWidget(lt)
        head.addStretch(1)
        head.addWidget(self.bq_btn_copy)
        head.addWidget(self.bq_btn_clear)
        card3.body.addLayout(head)

        self.bq_log = QTextEdit()
        self.bq_log.setObjectName("log")
        self.bq_log.setReadOnly(True)
        self.bq_log.setFocusPolicy(Qt.ClickFocus)
        self.bq_log.setMinimumHeight(84)
        self.bq_log.setLineWrapMode(QTextEdit.NoWrap)
        self.bq_log.document().setMaximumBlockCount(2000)
        card3.body.addWidget(self.bq_log, 1)
        lay.addWidget(card3, 1)
        return page

    def _build_input_card(self) -> QWidget:
        card = Card("01", "选择模型", "支持 HuggingFace 权重目录或单个 .safetensors")
        row = QHBoxLayout()
        row.setSpacing(8)
        self.in_edit = QLineEdit()
        self.in_edit.setPlaceholderText("例如 D:\\models\\Qwen2.5-7B-Instruct  ·  可直接把文件夹拖进窗口")
        self.in_edit.textChanged.connect(self._on_input_text)
        btn_dir = QPushButton("选择文件夹")
        btn_dir.setObjectName("ghost")
        btn_dir.clicked.connect(self._pick_dir)
        btn_file = QPushButton("选择文件")
        btn_file.setObjectName("ghost")
        btn_file.clicked.connect(self._pick_file)
        row.addWidget(self.in_edit, 1)
        row.addWidget(btn_dir)
        row.addWidget(btn_file)
        card.body.addLayout(row)

        self.info_label = QLabel("尚未选择模型")
        self.info_label.setObjectName("infoLine")
        self.info_label.setWordWrap(True)
        self.info_label.setTextFormat(Qt.RichText)
        card.body.addWidget(self.info_label)
        return card

    def _build_output_card(self) -> QWidget:
        card = Card("02", "输出与量化", "选择导出格式；量化会先转换再压缩体积")

        row = QHBoxLayout()
        row.setSpacing(8)
        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText("输出 .gguf 文件路径（留空则与模型同目录同名）")
        self.out_edit.textEdited.connect(lambda: setattr(self, "out_manual", True))
        btn = QPushButton("另存为")
        btn.setObjectName("ghost")
        btn.clicked.connect(self._pick_output)
        row.addWidget(self.out_edit, 1)
        row.addWidget(btn)
        card.body.addLayout(row)

        # —— 是否需要量化：由用户自己选 ——
        mode_row = QHBoxLayout()
        mode_row.setSpacing(10)
        lb_mode = QLabel("处理方式")
        lb_mode.setObjectName("fieldLabel")
        mode_row.addWidget(lb_mode, 0, Qt.AlignVCenter)

        self.seg_wrap = QFrame()
        self.seg_wrap.setObjectName("segWrap")
        seg = QHBoxLayout(self.seg_wrap)
        seg.setContentsMargins(3, 3, 3, 3)
        seg.setSpacing(2)
        self.btn_mode_convert = QPushButton("只转换格式")
        self.btn_mode_quant = QPushButton("转换 + 量化")
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        for b, m in ((self.btn_mode_convert, "convert"), (self.btn_mode_quant, "quant")):
            b.setObjectName("seg")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setProperty("mode", m)
            seg.addWidget(b)
            self.mode_group.addButton(b)
        self.mode_group.buttonClicked.connect(
            lambda btn: self._set_mode(btn.property("mode"))
        )
        mode_row.addWidget(self.seg_wrap, 0, Qt.AlignVCenter)

        lb_thr = QLabel("量化线程数")
        lb_thr.setObjectName("fieldLabel")
        self.thread_box = QSpinBox()
        self.thread_box.setRange(0, 128)
        cpu = os.cpu_count() or 8
        self.thread_box.setValue(min(16, max(4, cpu // 2)))
        self.thread_box.setFixedWidth(92)
        self.thread_box.setToolTip("仅量化时生效；0 表示使用 llama.cpp 默认值（4）")
        mode_row.addStretch(1)
        mode_row.addWidget(lb_thr, 0, Qt.AlignVCenter)
        mode_row.addWidget(self.thread_box, 0, Qt.AlignVCenter)
        card.body.addLayout(mode_row)

        eng_row = QHBoxLayout()
        eng_row.setSpacing(8)
        lb_eng = QLabel("计算引擎")
        lb_eng.setObjectName("fieldLabel")
        self.engine_box = QComboBox()
        self.engine_box.addItem("CPU（内置）", "cpu")
        self.engine_box.addItem("GPU（CUDA）", "cuda")
        self.engine_box.setFixedWidth(150)
        self.engine_box.currentIndexChanged.connect(lambda *_: self._on_engine_changed("single"))
        self.btn_gpu = QPushButton("安装 GPU 组件")
        self.btn_gpu.setObjectName("ghost")
        self.btn_gpu.setToolTip("按需下载 llama.cpp 的 CUDA 版量化组件（约 350 MB）到 runtime\\gpu")
        self.btn_gpu.clicked.connect(self._install_gpu_pack)
        self.engine_stat = QLabel("")
        self.engine_stat.setObjectName("fmtDesc")
        eng_row.addWidget(lb_eng, 0, Qt.AlignVCenter)
        eng_row.addWidget(self.engine_box, 0, Qt.AlignVCenter)
        eng_row.addWidget(self.btn_gpu, 0, Qt.AlignVCenter)
        eng_row.addWidget(self.engine_stat, 1)
        card.body.addLayout(eng_row)

        grid = QHBoxLayout()
        grid.setSpacing(10)
        self.lb_fmt = QLabel("量化档位")
        self.lb_fmt.setObjectName("fieldLabel")
        self.fmt_box = QComboBox()
        self.fmt_box.setMinimumWidth(260)
        self.fmt_box.currentIndexChanged.connect(self._on_fmt_changed)
        grid.addWidget(self.lb_fmt, 0, Qt.AlignVCenter)
        grid.addWidget(self.fmt_box, 0, Qt.AlignVCenter)
        grid.addStretch(1)
        card.body.addLayout(grid)

        self.fmt_desc = QLabel("")
        self.fmt_desc.setObjectName("fmtDesc")
        self.fmt_desc.setWordWrap(True)
        card.body.addWidget(self.fmt_desc)

        opts = QHBoxLayout()
        opts.setSpacing(20)
        self.keep_tmp = QCheckBox("保留中间 F16 文件")
        self.keep_tmp.setToolTip("量化时会先生成一份 F16 GGUF；勾选后保留它，方便以后换其它量化类型")
        self.open_dir = QCheckBox("完成后打开输出目录")
        self.open_dir.setChecked(True)
        opts.addWidget(self.keep_tmp)
        opts.addWidget(self.open_dir)
        opts.addStretch(1)
        card.body.addLayout(opts)
        return card

    def _build_run_card(self) -> QWidget:
        card = Card("03", "执行", "转换与量化在同一窗口内串行完成")
        top = QHBoxLayout()
        top.setSpacing(10)
        self.pill = QLabel("待机")
        self.pill.setObjectName("pill")
        self.pill.setProperty("state", "idle")
        self.pct = QLabel("0%")
        self.pct.setObjectName("pctText")
        top.addWidget(self.pill)
        top.addStretch(1)
        top.addWidget(self.pct)
        card.body.addLayout(top)

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        card.body.addWidget(self.bar)

        self.status = QLabel("等待开始")
        self.status.setObjectName("statusText")
        self.status.setWordWrap(True)
        card.body.addWidget(self.status)

        log_head = QHBoxLayout()
        log_head.setSpacing(4)
        lt = QLabel("运行日志")
        lt.setObjectName("fieldLabel")
        self.btn_copy = QPushButton("复制")
        self.btn_copy.setObjectName("link")
        self.btn_copy.clicked.connect(self._copy_log)
        self.btn_clear = QPushButton("清空")
        self.btn_clear.setObjectName("link")
        self.btn_clear.clicked.connect(lambda: self.log_view.clear())
        log_head.addWidget(lt)
        log_head.addStretch(1)
        log_head.addWidget(self.btn_copy)
        log_head.addWidget(self.btn_clear)
        card.body.addLayout(log_head)

        self.log_view = QTextEdit()
        self.log_view.setObjectName("log")
        self.log_view.setReadOnly(True)
        self.log_view.setFocusPolicy(Qt.ClickFocus)
        self.log_view.setMinimumHeight(84)
        self.log_view.setLineWrapMode(QTextEdit.NoWrap)
        self.log_view.document().setMaximumBlockCount(1400)
        card.body.addWidget(self.log_view, 1)
        return card

    def _build_footer(self) -> QWidget:
        foot = QFrame()
        foot.setObjectName("footer")
        foot.setFixedHeight(66)
        h = QHBoxLayout(foot)
        h.setContentsMargins(20, 0, 20, 0)
        h.setSpacing(10)

        self.foot_note = QLabel("提示：输出文件与输入模型分开放置更安全")
        self.foot_note.setObjectName("footNote")
        h.addWidget(self.foot_note)
        h.addStretch(1)

        self.btn_open = QPushButton("打开输出目录")
        self.btn_open.setObjectName("ghost")
        self.btn_open.setEnabled(False)
        self.btn_open.clicked.connect(self._on_open_clicked)

        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setObjectName("ghost")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._on_cancel_clicked)

        self.btn_start = QPushButton("开始转换")
        self.btn_start.setObjectName("primary")
        self.btn_start.setMinimumWidth(132)
        self.btn_start.clicked.connect(self._on_start_clicked)

        h.addWidget(self.btn_open)
        h.addWidget(self.btn_cancel)
        h.addWidget(self.btn_start)
        return foot

    def _on_tab_changed(self, idx: int):
        batch = idx == 1
        self.btn_start.setText("开始队列" if batch else "开始转换")
        if batch:
            if not self.bq_items:
                self.foot_note.setText("提示：可一次加入多个模型，统一档位排队转换")
            else:
                self.foot_note.setText(f"队列共 {len(self.bq_items)} 个模型，逐个转换")
        else:
            self.foot_note.setText("量化会显著缩小体积，精度略有损失；Q4_K_M 是通用推荐档位")
        self._sync_footer()

    def _sync_footer(self):
        batch = self.tabs.currentIndex() == 1
        running = self._busy()
        self.btn_start.setEnabled(not running)
        self.btn_cancel.setEnabled(running)
        self.btn_open.setEnabled(bool(self._bq_last_dir()) if batch else self.last_output is not None)

    def _busy(self) -> bool:
        return bool(
            (self.worker and self.worker.isRunning())
            or (self.bq_worker and self.bq_worker.isRunning())
            or self.bq_running
        )

    def _on_start_clicked(self):
        if self.tabs.currentIndex() == 1:
            self._bq_start()
        else:
            self._start()

    def _on_cancel_clicked(self):
        if self.tabs.currentIndex() == 1:
            self._bq_cancel()
        else:
            self._cancel()

    def _on_open_clicked(self):
        if self.tabs.currentIndex() == 1:
            target = self._bq_last_dir()
            if target:
                os.startfile(str(target))  # noqa: S606
        else:
            self._open_output_dir()

    # ---------------- GPU（CUDA）组件 ----------------

    def _gpu_ready(self) -> bool:
        try:
            return pipeline.gpu_llama_dir() is not None
        except Exception:  # noqa: BLE001
            return False

    def _refresh_engine_ui(self):
        ready = self._gpu_ready()
        txt = "组件已安装 · 量化阶段使用 CUDA 版 llama.cpp" if ready else "未安装 · 转换本身是 CPU 计算，仅量化阶段可选 CUDA"
        for stat in (getattr(self, "engine_stat", None), getattr(self, "bq_engine_stat", None)):
            if stat is not None:
                stat.setText(txt)
        for btn in (getattr(self, "btn_gpu", None),):
            if btn is not None:
                btn.setVisible(not ready)

    def _on_engine_changed(self, kind: str):
        box = self.engine_box if kind == "single" else self.bq_engine
        if box.currentData() != "cuda" or self._gpu_ready():
            self._refresh_engine_ui()
            return
        r = QMessageBox.question(
            self,
            "需要 GPU（CUDA）组件",
            "GPU（CUDA）版量化由 llama.cpp 的 CUDA 二进制提供，需要额外下载约 350 MB 组件。\n\n"
            "先说明实测结论：转换与量化的瓶颈在磁盘和 CPU，CUDA 版与 CPU 版耗时基本一致；"
            "CUDA 组件主要用于之后跑推理。仍要现在下载安装吗？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if r != QMessageBox.Yes:
            box.setCurrentIndex(0)
            self._refresh_engine_ui()
            return
        self._install_gpu_pack()

    def _install_gpu_pack(self):
        if getattr(self, "gpu_worker", None) and self.gpu_worker.isRunning():
            QMessageBox.information(self, "正在安装", "GPU 组件正在下载安装，请稍候。")
            return
        if self._gpu_ready():
            QMessageBox.information(self, "已安装", "GPU（CUDA）组件已存在，可直接在「计算引擎」里选择。")
            return
        dlg = QProgressDialog("准备下载 GPU（CUDA）组件…", "取消", 0, 100, self)
        dlg.setWindowTitle("安装 GPU（CUDA）组件")
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setValue(0)

        w = GpuInstallWorker(self)
        self.gpu_worker = w

        def on_log(text, level):
            self._log(text, level)
            self._blog(text, level)
            dlg.setLabelText(text[:120])

        def on_prog(cur, total):
            dlg.setMaximum(max(total, 1))
            dlg.setValue(min(cur, total))
            pct = int(cur * 100 / total) if total else 0
            dlg.setLabelText(f"安装 GPU（CUDA）组件… {pct}%")

        def on_done(ok, msg):
            dlg.close()
            self._refresh_engine_ui()
            if ok:
                self.engine_box.setCurrentIndex(1)
                self.bq_engine.setCurrentIndex(1)
                QMessageBox.information(self, "安装完成", "GPU（CUDA）组件已安装，量化阶段将使用 CUDA 版 llama.cpp。")
            else:
                QMessageBox.warning(self, "安装失败", msg[:400])
                self.engine_box.setCurrentIndex(0)
                self.bq_engine.setCurrentIndex(0)

        w.sig_log.connect(on_log)
        w.sig_progress.connect(on_prog)
        w.sig_done.connect(on_done)
        dlg.canceled.connect(w.request_cancel)
        w.start()

    # ---------------- 交互 ----------------

    def _pick_dir(self):
        start = self.in_edit.text().strip() or str(Path.home())
        d = QFileDialog.getExistingDirectory(self, "选择模型目录（含 config.json 与 .safetensors）", start)
        if d:
            self.in_edit.setText(d)

    def _pick_file(self):
        start = self.in_edit.text().strip() or str(Path.home())
        f, _ = QFileDialog.getOpenFileName(self, "选择 safetensors 文件", start, "Safetensors 权重 (*.safetensors)")
        if f:
            self.in_edit.setText(f)

    def _pick_output(self):
        cur = self.out_edit.text().strip()
        default = cur or str(Path.home() / "model.gguf")
        f, _ = QFileDialog.getSaveFileName(self, "保存 GGUF 文件", default, "GGUF 模型 (*.gguf)")
        if f:
            self.out_edit.setText(f)
            self.out_manual = True

    def _on_input_text(self, text: str):
        p = Path(text.strip()) if text.strip() else None
        if not p or not p.exists():
            self.model_info = None
            self.info_label.setText("尚未选择模型" if not text.strip() else "路径不存在")
            return
        self.model_info = inspect_model(p)
        self._render_info()
        if not self.out_manual:
            self._autofill_output()

    def _on_fmt_changed(self):
        if not self.out_manual:
            self._autofill_output()
        self._refresh_estimate()

    def _autofill_output(self):
        info = self.model_info
        if not info:
            return
        fmt = self.fmt_box.currentData()
        base_dir = info.path.parent if info.path.is_file() else info.path
        stem = info.path.stem if info.path.is_file() else info.name
        name = f"{stem}-{fmt}.gguf"
        self.out_edit.setText(str(base_dir / name))

    def _render_info(self):
        info = self.model_info
        if not info:
            self.info_label.setText("尚未选择模型")
            return
        p = THEMES.get(self.theme, THEMES["light"])
        ok_col = p["pill_ok"][1]
        warn_col = p["pill_warn"][1]
        strong = f"<b style='color:{p['text_pri']}'>"
        parts = [f"架构 {strong}{info.arch or '未知'}</b>"]
        if info.is_dir:
            parts.append(f"分片 {strong}{info.shards}</b>")
        parts.append(f"权重 {strong}{human_size(info.weight_bytes)}</b>")
        parts.append(f"参数 {strong}≈{human_params(info.weight_bytes)}</b>")
        tok = (
            f"<span style='color:{ok_col}'>分词器就绪</span>"
            if info.has_tokenizer
            else f"<span style='color:{warn_col}'>未找到分词器</span>"
        )
        parts.append(tok)
        html = " &nbsp;·&nbsp; ".join(parts)
        if info.problems:
            html += f"<br/><span style='color:{warn_col}'>⚠ " + "；".join(info.problems) + "</span>"
        self.info_label.setText(html)
        self._refresh_estimate()

    def _refresh_estimate(self):
        fmt = FORMAT_MAP.get(self.fmt_box.currentData(), FORMATS[0])
        p = THEMES.get(self.theme, THEMES["light"])
        desc = fmt["desc"]
        if self.model_info and self.model_info.weight_bytes:
            est = estimate_output_bytes(self.model_info.weight_bytes, fmt["id"])
            ratio = est / max(1, self.model_info.weight_bytes) * 100
            desc += (
                f"　预计输出约 <b style='color:{p['pill_run'][1]}'>{human_size(est)}</b>"
                f"（原权重 {ratio:.0f}%）"
            )
        self.fmt_desc.setText(desc)
        is_quant = self.mode == "quant"
        self.thread_box.setEnabled(is_quant)
        self.keep_tmp.setEnabled(is_quant)

    # ---------------- 处理方式（是否量化）与主题 ----------------

    def _set_mode(self, mode: str, remember: bool = True):
        if mode not in ("convert", "quant"):
            mode = "quant"
        if remember and self.mode:
            self._mode_fmt[self.mode] = self.fmt_box.currentData()
        self.mode = mode
        is_quant = mode == "quant"

        self.btn_mode_convert.setChecked(not is_quant)
        self.btn_mode_quant.setChecked(is_quant)
        self.lb_fmt.setText("量化档位" if is_quant else "输出精度")
        self.seg_wrap.setToolTip(
            "只转换格式：导出 F16 / BF16，体积基本不变，兼容性最好\n"
            "转换 + 量化：先转 F16，再用 llama.cpp 压缩到 Q2_K～Q8_0，体积可降到 30%～50%"
        )

        keep = self._mode_fmt.get(mode)
        self.fmt_box.blockSignals(True)
        self.fmt_box.clear()
        for f in FORMATS:
            if (f["kind"] == "quant") == is_quant:
                self.fmt_box.addItem(f["label"], f["id"])
        idx = self.fmt_box.findData(keep) if keep else -1
        self.fmt_box.setCurrentIndex(idx if idx >= 0 else 0)
        self.fmt_box.blockSignals(False)

        if is_quant:
            self.keep_tmp.setToolTip("量化时会先生成一份 F16 GGUF；勾选后保留它，方便以后换其它量化类型")
            self.foot_note.setText("量化会显著缩小体积，精度略有损失；Q4_K_M 是通用推荐档位")
        else:
            self.keep_tmp.setChecked(False)
            self.keep_tmp.setToolTip("仅转换格式时不会产生中间文件")
            self.foot_note.setText("仅转换格式：F16 保精度、BF16 与原始权重一致，体积约为原模型的 1 倍")
        self._on_fmt_changed()

    def _apply_theme(self):
        arrow = asset_path("chevron_dark.png" if self.theme == "dark" else "chevron.png")
        app = QApplication.instance()
        if app:
            app.setStyleSheet(build_qss(self.theme, arrow))
        self.theme_btn.setText("浅色模式" if self.theme == "dark" else "深色模式")
        if self.model_info:
            self._render_info()

    def _toggle_theme(self):
        self.theme = "light" if self.theme == "dark" else "dark"
        self._apply_theme()
        try:
            self.settings.setValue("theme", self.theme)
        except Exception:
            pass
        self._refresh_estimate()

    # ---------------- 状态显示 ----------------

    def _set_state(self, state: str, text: str | None = None):
        mapping = {"idle": "待机", "run": "运行中", "ok": "已完成", "err": "失败", "warn": "已取消"}
        self.pill.setText(text or mapping.get(state, state))
        self.pill.setProperty("state", state)
        self.pill.style().unpolish(self.pill)
        self.pill.style().polish(self.pill)

    def _log(self, text: str, level: str = "info"):
        self._append_log(self.log_view, text, level)

    def _append_log(self, view, text: str, level: str = "info"):
        p = THEMES.get(self.theme, THEMES["light"])
        colors = {
            "info": p["text_sec"],
            "muted": p["text_mut"],
            "ok": p["pill_ok"][1],
            "warn": p["pill_warn"][1],
            "error": p["pill_err"][1],
            "cmd": "#5A73E8" if self.theme == "light" else "#A9BBFF",
        }
        color = colors.get(level, p["text_sec"])
        ts = time.strftime("%H:%M:%S")
        safe = (
            str(text)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace(" ", "&nbsp;")
        )
        view.append(
            f"<span style='color:{p['text_mut']}'>{ts}</span>&nbsp;&nbsp;"
            f"<span style='color:{color}'>{safe}</span>"
        )
        sb = view.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _copy_log(self):
        QApplication.clipboard().setText(self.log_view.toPlainText())
        self.foot_note.setText("日志已复制到剪贴板")

    # ---------------- 批量队列 ----------------

    def _blog(self, text, level="info"):
        self._append_log(self.bq_log, text, level)

    def _bq_add_path(self, p: Path) -> bool:
        try:
            key = str(p.resolve()).lower()
        except Exception:  # noqa: BLE001
            key = str(p).lower()
        for it in self.bq_items:
            try:
                if str(Path(it["input"]).resolve()).lower() == key:
                    return False
            except Exception:  # noqa: BLE001
                if it["input"].lower() == key:
                    return False
        if p.is_dir():
            if not (p / "config.json").is_file():
                return False
            if not any(p.glob("*.safetensors")):
                return False
        elif p.suffix.lower() != ".safetensors":
            return False
        self.bq_items.append({"input": str(p), "status": "排队中", "output": ""})
        return True

    def _bq_add_dirs(self):
        if self._busy():
            return
        dlg = QFileDialog(self, "选择一个或多个模型目录（Ctrl / Shift 可多选）")
        dlg.setFileMode(QFileDialog.Directory)
        dlg.setOption(QFileDialog.DontUseNativeDialog, True)
        dlg.setOption(QFileDialog.ShowDirsOnly, True)
        lv = dlg.findChild(QListView, "listView")
        if lv:
            lv.setSelectionMode(QAbstractItemView.ExtendedSelection)
        if not dlg.exec():
            return
        added = 0
        for d in dlg.selectedFiles():
            if self._bq_add_path(Path(d)):
                added += 1
        self._bq_refresh()
        if added:
            self._blog(f"已加入 {added} 个模型目录，当前队列 {len(self.bq_items)} 个。", "ok")
        else:
            self._blog("没有新增有效模型目录（需要 config.json + *.safetensors）。", "warn")

    def _bq_scan_root(self):
        if self._busy():
            return
        root = QFileDialog.getExistingDirectory(self, "选择要扫描的父目录（其下所有模型都会被找出）")
        if not root:
            return
        base = Path(root)
        found = []
        for dirpath, dirnames, filenames in os.walk(base):
            depth = len(Path(dirpath).relative_to(base).parts)
            if depth > 4:
                dirnames[:] = []
                continue
            if "config.json" in filenames and any(f.endswith(".safetensors") for f in filenames):
                found.append(Path(dirpath))
                dirnames[:] = []  # 命中模型目录后不再往下钻
        added = sum(1 for p in found if self._bq_add_path(p))
        self._bq_refresh()
        self._blog(f"扫描 {base}：发现 {len(found)} 个模型，新增 {added} 个。",
                   "ok" if added else "warn")

    def _bq_remove(self):
        if self._busy():
            return
        rows = sorted({i.row() for i in self.bq_table.selectedIndexes()}, reverse=True)
        if not rows:
            return
        for r in rows:
            if 0 <= r < len(self.bq_items):
                self.bq_items.pop(r)
        self._bq_refresh()

    def _bq_clear(self):
        if self._busy():
            return
        self.bq_items = []
        self.bq_index = -1
        self._bq_refresh()
        self.bq_bar.setValue(0)
        self.bq_pct.setText("0 / 0")
        self.bq_status.setText("队列为空，先添加模型目录")
        self._bq_pill("idle", "待机")

    def _bq_pick_out(self):
        d = QFileDialog.getExistingDirectory(self, "选择批量输出目录", self.bq_out_edit.text().strip() or str(Path.home()))
        if d:
            self.bq_out_edit.setText(d)

    def _bq_pill(self, state: str, text: str | None = None):
        mapping = {"idle": "待机", "run": "运行中", "ok": "全部完成", "err": "有失败", "warn": "已停止"}
        self.bq_pill.setText(text or mapping.get(state, state))
        self.bq_pill.setProperty("state", state)
        self.bq_pill.style().unpolish(self.bq_pill)
        self.bq_pill.style().polish(self.bq_pill)

    def _bq_refresh(self):
        t = self.bq_table
        t.setRowCount(len(self.bq_items))
        colors = {"已完成": "#0E9A57" if self.theme == "light" else "#4FD08A",
                  "失败": "#D33B3B" if self.theme == "light" else "#FF8F8F",
                  "运行中": "#3B53E0" if self.theme == "light" else "#A9BBFF"}
        for r, it in enumerate(self.bq_items):
            full = it["input"]
            cell0 = QTableWidgetItem(Path(full).name or full)
            cell0.setToolTip(full)
            cell1 = QTableWidgetItem(it["status"])
            c = colors.get(it["status"])
            if c:
                cell1.setForeground(QColor(c))
                f = cell1.font()
                f.setBold(True)
                cell1.setFont(f)
            cell2 = QTableWidgetItem(it["output"] or "—")
            cell2.setToolTip(it["output"])
            t.setItem(r, 0, cell0)
            t.setItem(r, 1, cell1)
            t.setItem(r, 2, cell2)
        self.bq_count.setText(f"{len(self.bq_items)} 个模型")
        if hasattr(self, "tabs") and self.tabs.currentIndex() == 1 and not self._busy():
            self.foot_note.setText(
                f"队列共 {len(self.bq_items)} 个模型，逐个转换" if self.bq_items
                else "提示：可一次加入多个模型，统一档位排队转换")
        self._sync_footer()

    def _bq_last_dir(self) -> Path | None:
        for it in self.bq_items:
            if it["output"]:
                p = Path(it["output"])
                if p.parent.is_dir():
                    return p.parent
        txt = self.bq_out_edit.text().strip()
        if txt and Path(txt).is_dir():
            return Path(txt)
        return None

    def _bq_output_for(self, item: dict, fmt: str) -> Path:
        src = Path(item["input"])
        stem = src.stem if src.is_file() else src.name
        base_dir = Path(self.bq_out_edit.text().strip()) if self.bq_out_edit.text().strip() else (
            src.parent if src.is_file() else src)
        base = base_dir / f"{stem}-{fmt}.gguf"
        used = {str(Path(i["output"])) for i in self.bq_items if i["output"]}
        if not base.exists() and str(base) not in used:
            return base
        for k in range(2, 100):
            cand = base_dir / f"{stem}-{fmt}-{k}.gguf"
            if not cand.exists() and str(cand) not in used:
                return cand
        return base

    def _set_bq_mode(self, mode: str, remember: bool = True):
        if mode not in ("convert", "quant"):
            mode = "quant"
        if remember and self.bq_mode:
            self._bq_mode_fmt[self.bq_mode] = self.bq_fmt_box.currentData()
        self.bq_mode = mode
        is_quant = mode == "quant"
        self.bq_btn_convert.setChecked(not is_quant)
        self.bq_btn_quant.setChecked(is_quant)
        self.bq_lb_fmt.setText("量化档位" if is_quant else "输出精度")
        keep = self._bq_mode_fmt.get(mode)
        self.bq_fmt_box.blockSignals(True)
        self.bq_fmt_box.clear()
        for f in FORMATS:
            if (f["kind"] == "quant") == is_quant:
                self.bq_fmt_box.addItem(f["label"], f["id"])
        idx = self.bq_fmt_box.findData(keep) if keep else -1
        self.bq_fmt_box.setCurrentIndex(idx if idx >= 0 else 0)
        self.bq_fmt_box.blockSignals(False)
        self.bq_thread.setEnabled(is_quant)
        self.bq_keep.setEnabled(is_quant)
        if not is_quant:
            self.bq_keep.setChecked(False)

    def _bq_start(self):
        if self._busy():
            return
        if not self.bq_items:
            QMessageBox.warning(self, "队列为空", "请先添加模型目录（含 config.json + *.safetensors）。")
            return
        invalid = []
        for it in self.bq_items:
            info = inspect_model(Path(it["input"]))
            if not info.ok:
                invalid.append(Path(it["input"]).name or it["input"])
        if invalid:
            QMessageBox.warning(self, "存在无效模型", "以下路径不是有效的 safetensors 模型：\n" + "\n".join(invalid[:8]))
            return

        self.bq_abort = False
        self.bq_running = True
        self.bq_fmt_now = self.bq_fmt_box.currentData()
        self.bq_total = len(self.bq_items)
        self.bq_done = 0
        self.bq_index = -1
        self.bq_bar.setValue(0)
        self.bq_pct.setText(f"0 / {self.bq_total}")
        for it in self.bq_items:
            it["status"] = "排队中"
            it["output"] = ""
        self._bq_refresh()
        self._bq_pill("run", "运行中")
        self.btn_start.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self._blog(f"开始队列：{self.bq_total} 个模型 · 档位 {self.bq_fmt_now}", "cmd")
        self._bq_run_next()

    def _bq_run_next(self):
        if self.bq_abort:
            self._bq_finish(aborted=True)
            return
        nxt = -1
        for i, it in enumerate(self.bq_items):
            if it["status"] == "排队中":
                nxt = i
                break
        if nxt < 0:
            self._bq_finish()
            return
        self.bq_index = nxt
        it = self.bq_items[nxt]
        it["status"] = "运行中"
        it["output"] = str(self._bq_output_for(it, self.bq_fmt_now))
        self._bq_refresh()
        self.bq_status.setText(f"第 {self.bq_done + 1}/{self.bq_total} 个：{Path(it['input']).name}")

        cfg = JobConfig(
            input_path=Path(it["input"]),
            output_path=Path(it["output"]),
            fmt=self.bq_fmt_now,
            threads=int(self.bq_thread.value()),
            keep_intermediate=bool(self.bq_keep.isChecked()),
            engine=str(self.bq_engine.currentData() or "cpu"),
        )
        pipeline.cleanup_staging(cfg.output_path)

        w = Worker(cfg, self)
        w.sig_log.connect(lambda t, lv: self._blog(t, lv))
        w.sig_phase.connect(self.bq_status.setText)
        w.sig_progress.connect(self._bq_on_progress)
        w.sig_done.connect(self._bq_on_done)
        w.sig_fail.connect(self._bq_on_fail)
        w.sig_cancel.connect(lambda: self._bq_on_fail("已取消"))
        self.bq_worker = w
        w.start()

    def _bq_on_progress(self, cur: int, total: int):
        frac = (cur / total) if total > 0 else 0
        done = sum(1 for it in self.bq_items if it["status"] in ("已完成", "失败", "已停止"))
        overall = int(min(100, (done + frac) * 100 / max(1, self.bq_total)))
        self.bq_bar.setValue(overall)
        self.bq_pct.setText(f"{done} / {self.bq_total}")

    def _bq_on_done(self, res: dict):
        if 0 <= self.bq_index < len(self.bq_items):
            it = self.bq_items[self.bq_index]
            it["status"] = "已完成"
            it["output"] = str(res.get("output", ""))
            self._blog(f"✓ {Path(it['input']).name} → {it['output']}（{human_size(res.get('size', 0))}，"
                       f"{res.get('seconds', 0):.1f} 秒）", "ok")
        self.bq_done += 1
        self._bq_refresh()
        QTimer.singleShot(0, self._bq_run_next)

    def _bq_on_fail(self, msg: str):
        if 0 <= self.bq_index < len(self.bq_items):
            it = self.bq_items[self.bq_index]
            it["status"] = "失败"
            self._blog(f"✗ {Path(it['input']).name}：{msg}", "error")
        self.bq_done += 1
        self._bq_refresh()
        QTimer.singleShot(0, self._bq_run_next)

    def _bq_cancel(self):
        self.bq_abort = True
        if self.bq_worker and self.bq_worker.isRunning():
            self.bq_worker.cancel()
            self.btn_cancel.setEnabled(False)
            self.bq_status.setText("正在停止当前模型…")
            self._blog("已请求停止，正在结束当前模型。", "warn")
        else:
            self._bq_finish(aborted=True)

    def _bq_finish(self, aborted: bool = False):
        self.bq_running = False
        if aborted:
            for it in self.bq_items:
                if it["status"] in ("排队中", "运行中"):
                    it["status"] = "已停止"
            self._bq_pill("warn", "已停止")
            self.bq_status.setText(f"已停止：完成 {self.bq_done} / {self.bq_total}")
            self._blog("队列已停止。", "warn")
        else:
            ok = sum(1 for it in self.bq_items if it["status"] == "已完成")
            bad = sum(1 for it in self.bq_items if it["status"] == "失败")
            self._bq_pill("err" if bad else "ok", "全部完成" if not bad else "有失败")
            self.bq_status.setText(f"队列结束：成功 {ok} 个，失败 {bad} 个")
            self._blog(f"队列结束：成功 {ok} 个，失败 {bad} 个。", "ok" if not bad else "warn")
        self.bq_bar.setValue(100 if not aborted else self.bq_bar.value())
        self.bq_pct.setText(f"{self.bq_done} / {self.bq_total}")
        self._bq_refresh()
        if not aborted and self.bq_open.isChecked() and self._bq_last_dir():
            os.startfile(str(self._bq_last_dir()))  # noqa: S606


    # ---------------- 运行 ----------------

    def _start(self):
        if self.worker and self.worker.isRunning():
            return
        src = self.in_edit.text().strip()
        dst = self.out_edit.text().strip()
        if not src:
            QMessageBox.warning(self, "缺少输入", "请先选择模型目录或 .safetensors 文件。")
            return
        if not dst:
            QMessageBox.warning(self, "缺少输出", "请先指定输出的 .gguf 文件路径。")
            return
        if not self.model_info or not self.model_info.ok:
            QMessageBox.warning(self, "输入无效", "所选路径不是有效的 safetensors 模型。")
            return
        fmt = self.fmt_box.currentData()
        out = Path(dst)
        if out.exists():
            r = QMessageBox.question(
                self,
                "覆盖确认",
                f"输出文件已存在：\n{out}\n\n是否覆盖？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if r != QMessageBox.Yes:
                return

        cfg = JobConfig(
            input_path=Path(src),
            output_path=out,
            fmt=fmt,
            threads=int(self.thread_box.value()),
            keep_intermediate=bool(self.keep_tmp.isChecked()),
            engine=str(self.engine_box.currentData() or "cpu"),
        )
        pipeline.cleanup_staging(out)

        self.last_output = None
        self.btn_start.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.btn_open.setEnabled(False)
        self.bar.setValue(0)
        self.pct.setText("0%")
        self._set_state("run", "运行中")
        self.status.setText("正在启动…")
        self.in_edit.setEnabled(False)
        self.out_edit.setEnabled(False)
        self.fmt_box.setEnabled(False)

        self.worker = Worker(cfg, self)
        self.worker.sig_log.connect(self._log)
        self.worker.sig_phase.connect(self._on_phase)
        self.worker.sig_progress.connect(self._on_progress)
        self.worker.sig_done.connect(self._on_done)
        self.worker.sig_fail.connect(self._on_fail)
        self.worker.sig_cancel.connect(self._on_cancel)
        self.worker.start()

    def _on_phase(self, label: str):
        self._phase_text = label
        self.status.setText(label)

    def _on_progress(self, cur: int, total: int):
        pct = int(cur * 100 / total) if total > 0 else 0
        pct = max(0, min(100, pct))
        self.bar.setValue(pct)
        self.pct.setText(f"{pct}%")

    def _on_done(self, res: dict):
        path = Path(res["output"])
        self.last_output = path
        self._set_state("ok", "已完成")
        self.bar.setValue(100)
        self.pct.setText("100%")
        self.status.setText(
            f"输出：{path}　·　{human_size(res['size'])}　·　用时 {res['seconds']:.1f} 秒"
        )
        self._log(f"输出文件：{path}", "ok")
        self._finish_ui()
        if self.open_dir.isChecked():
            self._open_output_dir()

    def _on_fail(self, msg: str):
        self._set_state("err")
        self.status.setText(msg)
        self._log(f"失败：{msg}", "error")
        self._finish_ui()

    def _on_cancel(self):
        self._set_state("warn")
        self.status.setText("任务已取消，已清理中间文件。")
        self._log("任务已取消", "warn")
        self._finish_ui()

    def _finish_ui(self):
        self.in_edit.setEnabled(True)
        self.out_edit.setEnabled(True)
        self.fmt_box.setEnabled(True)
        self._sync_footer()

    def _cancel(self):
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.btn_cancel.setEnabled(False)
            self.status.setText("正在停止…")

    def _open_output_dir(self):
        target = self.last_output.parent if self.last_output else None
        if not target:
            out = self.out_edit.text().strip()
            target = Path(out).parent if out else None
        if target and target.is_dir():
            os.startfile(str(target))  # noqa: S606

    # ---------------- 拖拽 ----------------

    def dragEnterEvent(self, e: QDragEnterEvent):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e: QDropEvent):
        paths = []
        for url in e.mimeData().urls():
            p = Path(url.toLocalFile())
            if p.is_dir() or p.suffix.lower() == ".safetensors":
                paths.append(p)
        if not paths:
            return
        if self.tabs.currentIndex() == 1 and not self._busy():
            added = sum(1 for p in paths if self._bq_add_path(p))
            self._bq_refresh()
            if added:
                self._blog(f"拖入 {added} 个模型，当前队列 {len(self.bq_items)} 个。", "ok")
            return
        self.in_edit.setText(str(paths[0]))

    def closeEvent(self, e):
        running = [w for w in (self.worker, self.bq_worker) if w and w.isRunning()]
        if running or self.bq_running:
            r = QMessageBox.question(
                self,
                "任务进行中",
                "转换仍在进行，确定退出并终止任务吗？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if r != QMessageBox.Yes:
                e.ignore()
                return
            self.bq_abort = True
            for w in running:
                w.cancel()
                w.wait(8000)
        e.accept()


def _fill_demo(w: "MainWindow"):
    """仅供 --demo 截图用：填入一份假的运行中状态，验证布局。"""
    p = THEMES.get(w.theme, THEMES["light"])
    strong = f"<b style='color:{p['text_pri']}'>"
    w.in_edit.setText(r"D:\models\Qwen2.5-7B-Instruct")
    w.info_label.setText(
        f"架构 {strong}qwen2</b> &nbsp;·&nbsp; 分片 {strong}8</b>"
        f" &nbsp;·&nbsp; 权重 {strong}15.23 GB</b>"
        f" &nbsp;·&nbsp; 参数 {strong}≈7.6B</b>"
        f" &nbsp;·&nbsp; <span style='color:{p['pill_ok'][1]}'>分词器就绪</span>"
    )
    w.out_edit.setText(r"D:\gguf\Qwen2.5-7B-Instruct-Q4_K_M.gguf")
    w.out_manual = True
    idx = w.fmt_box.findData("Q4_K_M")
    if idx >= 0:
        w.fmt_box.setCurrentIndex(idx)
    w.thread_box.setValue(8)
    w.fmt_desc.setText(
        "4 bit 混合量化，业界最常用的平衡点：体积约 30%，质量损失可接受　"
        f"预计输出约 <b style='color:{p['pill_run'][1]}'>4.7 GB</b>（原权重 31%）"
    )
    w.keep_tmp.setEnabled(True)
    w._set_state("run")
    w.bar.setValue(47)
    w.pct.setText("47%")
    w.status.setText("正在量化 · Q4_K_M · 第 21/32 个张量块")
    w.btn_cancel.setEnabled(True)
    w.btn_start.setEnabled(False)
    w._log("临时文件：D:\\models\\.Qwen2.5-7B-Instruct.f16.tmp.gguf", "muted")
    w._log("$ convert_hf_to_gguf.py . --outtype f16 --outfile .Qwen2.5-7B-Instruct.f16.tmp.gguf", "cmd")
    w._log("模型结构：qwen2，28 层，hidden 3584，词表 152064", "info")
    w._log("权重写出完成：15.23 GB → 15.23 GB（F16），用时 214.6 秒", "ok")
    w._log("$ llama-quantize .Qwen2.5-7B-Instruct.f16.tmp.gguf Q4_K_M", "cmd")
    w._log("quantize: 张量 291 个，无 fallback 回退", "info")
    w._log("预计剩余约 6 分钟", "muted")


def _install_error_log():
    """无人值守运行时把未捕获异常写到 %TEMP%，方便排查。"""

    def hook(exc_type, exc, tb):
        import traceback

        text = "".join(traceback.format_exception(exc_type, exc, tb))
        for d in (Path(os.environ.get("TEMP", ".")), Path.home(), Path(__file__).resolve().parent):
            try:
                (d / "Safetensors2GGUF-error.log").write_text(text, encoding="utf-8")
                break
            except Exception:  # noqa: BLE001
                continue
        sys.__excepthook__(exc_type, exc, tb)

    sys.excepthook = hook


def main():
    if "--cli" in sys.argv:
        # windowed 打包后没有 stdout，命令行模式改为写日志文件
        try:
            has_stdout = sys.stdout is not None and sys.stdout.fileno() >= 0
        except Exception:  # noqa: BLE001
            has_stdout = False
        if not has_stdout:
            log_file = Path(os.environ.get("TEMP", ".")) / "Safetensors2GGUF-cli.log"
            f = open(log_file, "w", encoding="utf-8", buffering=1)
            sys.stdout = f
            sys.stderr = f
            print(f"[log] {log_file}")
        rest = sys.argv[sys.argv.index("--cli") + 1:]
        raise SystemExit(pipeline.cli_main(rest))

    _install_error_log()

    screenshot = None
    selftest = None
    if "--selftest" in sys.argv:
        i = sys.argv.index("--selftest")
        if i + 1 < len(sys.argv):
            selftest = (sys.argv[i + 1].split("|") + ["", "", "", ""])[:4]
    if "--screenshot" in sys.argv:
        i = sys.argv.index("--screenshot")
        screenshot = sys.argv[i + 1] if i + 1 < len(sys.argv) else "preview.png"
        # 注意：不要切到 offscreen 平台，该插件在本机缺少字体引擎，中文会渲染成方块。
        if "--offscreen" in sys.argv:
            os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(WINDOW_TITLE)
    app.setStyle("Fusion")

    families = set(QFontDatabase.families())
    ui_family = None
    for cand in ("Microsoft YaHei UI", "Microsoft YaHei", "DengXian", "Segoe UI"):
        if cand in families:
            ui_family = cand
            break
    font = QFont(ui_family, 9)
    if ui_family is None:
        font = QFont()
        font.setPointSize(9)
    app.setFont(font)

    theme_override = None
    if "--theme" in sys.argv:
        i = sys.argv.index("--theme")
        if i + 1 < len(sys.argv):
            theme_override = sys.argv[i + 1]

    w = MainWindow(theme=theme_override)
    if "--demo" in sys.argv:
        _fill_demo(w)
    w.show()

    if selftest:
        inp, outp, fmt, shot_path = selftest
        w.in_edit.setText(inp)
        w.out_edit.setText(outp)
        w.out_manual = True
        idx = w.fmt_box.findData(fmt)
        if idx < 0 and fmt in FORMAT_MAP:
            w._set_mode("convert" if FORMAT_MAP[fmt]["kind"] == "convert" else "quant")
            idx = w.fmt_box.findData(fmt)
        if idx >= 0:
            w.fmt_box.setCurrentIndex(idx)
        QTimer.singleShot(400, w._start)

        def poll():
            busy = w.worker is not None and w.worker.isRunning()
            if busy:
                QTimer.singleShot(700, poll)
                return
            res = {"output": str(w.last_output or ""), "size": 0, "ok": False}
            try:
                p = Path(w.last_output) if w.last_output else None
                if p and p.is_file():
                    res["size"] = p.stat().st_size
                    res["ok"] = True
            except Exception:  # noqa: BLE001
                pass
            if shot_path:
                w.grab().save(shot_path)
                res["shot"] = shot_path
                try:
                    Path(shot_path).with_suffix(".json").write_text(
                        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                except Exception:  # noqa: BLE001
                    pass
            app.quit()

        QTimer.singleShot(1500, poll)

    if screenshot:
        def shot():
            w.grab().save(screenshot)
            app.quit()

        QTimer.singleShot(500, shot)

    sys.exit(app.exec())


if __name__ == "__main__":
    main()

