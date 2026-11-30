# -*- coding: utf-8 -*-
"""Safetensors -> GGUF 转换与量化流水线。

两步走：
1. convert_hf_to_gguf.py（llama.cpp 官方脚本）把 HuggingFace safetensors 权重写成 GGUF；
2. llama-quantize.exe（llama.cpp 官方量化工具）把 GGUF 量化成目标类型。

本模块不做任何 UI 依赖，可被 GUI 或命令行直接调用。
"""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


# ----------------------------------------------------------------------------
# 可选输出格式
# ----------------------------------------------------------------------------

FORMATS = [
    {
        "id": "F16",
        "kind": "convert",
        "outtype": "f16",
        "label": "F16 · 不量化（半精度）",
        "bits": 16.0,
        "desc": "纯格式转换，精度无损，体积最大（约 2 字节/参数），适合作为后续量化的母版。",
    },
    {
        "id": "BF16",
        "kind": "convert",
        "outtype": "bf16",
        "label": "BF16 · 不量化（bfloat16）",
        "bits": 16.0,
        "desc": "与 F16 同体积，但动态范围更大，更适合保留原始训练精度。",
    },
    {
        "id": "Q8_0",
        "kind": "quant",
        "label": "Q8_0 · 接近无损",
        "bits": 8.5,
        "desc": "8 bit 分块量化，画质几乎与 F16 一致，体积约为 F16 的 53%，适合对精度要求高的场景。",
    },
    {
        "id": "Q6_K",
        "kind": "quant",
        "label": "Q6_K · 高度保真",
        "bits": 6.56,
        "desc": "6 bit K 量化，质量非常接近 F16，体积约为 F16 的 41%。",
    },
    {
        "id": "Q5_K_M",
        "kind": "quant",
        "label": "Q5_K_M · 质量优先",
        "bits": 5.7,
        "desc": "5 bit 混合量化（M 版），重要张量保留更高精度，体积约 36%，效果优于 Q5_K_S。",
    },
    {
        "id": "Q5_K_S",
        "kind": "quant",
        "label": "Q5_K_S · 体积优先",
        "bits": 5.5,
        "desc": "5 bit 纯 K 量化，比 Q5_K_M 略小、略差，体积约 34%。",
    },
    {
        "id": "Q4_K_M",
        "kind": "quant",
        "label": "Q4_K_M · 推荐默认",
        "bits": 4.85,
        "desc": "4 bit 混合量化，业界最常用的平衡点：体积约 30%，质量损失可接受。",
    },
    {
        "id": "Q4_K_S",
        "kind": "quant",
        "label": "Q4_K_S · 更小体积",
        "bits": 4.6,
        "desc": "4 bit 纯 K 量化，比 Q4_K_M 更小，约 29%，轻微掉点。",
    },
    {
        "id": "Q3_K_M",
        "kind": "quant",
        "label": "Q3_K_M · 极限压缩",
        "bits": 3.9,
        "desc": "3 bit 混合量化，体积约 24%，质量下降较明显，适合内存吃紧的场景。",
    },
    {
        "id": "Q3_K_S",
        "kind": "quant",
        "label": "Q3_K_S · 更激进",
        "bits": 3.5,
        "desc": "3 bit 纯 K 量化，体积约 22%，质量损失较大。",
    },
    {
        "id": "Q2_K",
        "kind": "quant",
        "label": "Q2_K · 最小体积",
        "bits": 2.63,
        "desc": "2 bit 量化，体积约 17%，仅建议在极端受限环境使用，质量明显下降。",
    },
]

FORMAT_MAP = {f["id"]: f for f in FORMATS}


def estimate_output_bytes(weight_bytes: int, fmt_id: str) -> int:
    """按源权重体积估算输出体积（源大多为 16bit，故参数量 ≈ 字节数/2）。"""
    f = FORMAT_MAP.get(fmt_id)
    if not f or weight_bytes <= 0:
        return 0
    params = weight_bytes / 2.0
    return int(params * f["bits"] / 8.0)


def human_size(n: float) -> str:
    if n <= 0:
        return "0 B"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024.0 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024.0
    return f"{n:.1f} TB"


# ----------------------------------------------------------------------------
# 模型信息探测
# ----------------------------------------------------------------------------

TOKENIZER_NAMES = (
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "spiece.model",
    "vocab.json",
    "merges.txt",
    "vocab.txt",
    "chat_template.jinja",
    "chat_template.json",
)


@dataclass
class ModelInfo:
    path: Path
    is_dir: bool = True
    arch: str = "未知"
    model_type: str = ""
    shards: int = 0
    weight_bytes: int = 0
    has_config: bool = False
    has_tokenizer: bool = False
    name: str = ""
    problems: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.shards > 0 and self.weight_bytes > 0


def inspect_model(path: str | os.PathLike) -> ModelInfo:
    p = Path(path).expanduser()
    info = ModelInfo(path=p, is_dir=p.is_dir(), name=p.name)

    if p.is_file():
        if p.suffix.lower() != ".safetensors":
            info.problems.append("选中的文件不是 .safetensors")
            return info
        info.shards = 1
        info.weight_bytes = p.stat().st_size
        info.arch = "按单文件推断"
        return info

    if not p.is_dir():
        info.problems.append("路径不存在")
        return info

    cfg_path = p / "config.json"
    if cfg_path.is_file():
        info.has_config = True
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            archs = cfg.get("architectures") or []
            info.arch = archs[0] if archs else str(cfg.get("model_type", "未知"))
            info.model_type = str(cfg.get("model_type", ""))
        except Exception as exc:  # noqa: BLE001
            info.problems.append(f"config.json 解析失败：{exc}")
    else:
        info.problems.append("缺少 config.json")

    shards = sorted(p.glob("*.safetensors"))
    info.shards = len(shards)
    info.weight_bytes = sum(f.stat().st_size for f in shards)
    if not shards:
        info.problems.append("目录内没有 .safetensors 权重文件")

    info.has_tokenizer = any((p / n).is_file() for n in TOKENIZER_NAMES)
    if not info.has_tokenizer:
        info.problems.append("未找到分词器文件（tokenizer.json / tokenizer.model 等）")

    if any(f.name.startswith("model-") for f in shards) or len(shards) > 1:
        idx = p / "model.safetensors.index.json"
        if idx.is_file():
            info.name = idx.read_text(encoding="utf-8", errors="replace")[:0] or info.name

    return info


# ----------------------------------------------------------------------------
# 任务配置
# ----------------------------------------------------------------------------

@dataclass
class JobConfig:
    input_path: Path
    output_path: Path
    fmt: str = "Q4_K_M"
    threads: int = 0
    keep_intermediate: bool = False
    engine: str = "cpu"  # cpu / cuda


class CancelledError(RuntimeError):
    pass


def _q(value) -> str:
    s = str(value)
    return f'"{s}"' if " " in s else s


# ----------------------------------------------------------------------------
# 运行环境定位
# ----------------------------------------------------------------------------

def find_runtime() -> tuple[Path, Path]:
    """返回 (python_exe, llama_dir)。"""
    candidates = []
    env = os.environ.get("S2G_RUNTIME")
    if env:
        candidates.append(Path(env))
    if getattr(sys, "frozen", False):
        base = Path(sys.executable).resolve().parent
        candidates += [base / "runtime", base.parent / "runtime"]
    here = Path(__file__).resolve().parent
    candidates += [here / "runtime", here.parent / "runtime", here.parent.parent / "runtime"]

    for c in candidates:
        py = c / "python" / "python.exe"
        llama = c / "llama"
        if py.is_file() and (llama / "convert_hf_to_gguf.py").is_file():
            return py, llama
    raise FileNotFoundError("未找到内置运行环境（runtime 目录），请勿移动程序文件")


def runtime_root() -> Path:
    """runtime 目录（含 python 与 llama）。"""
    return find_runtime()[1].parent


def gpu_llama_dir(runtime: Path | None = None) -> Path | None:
    """可选的 GPU（CUDA）组件目录：runtime\\gpu\\llama。未安装返回 None。"""
    try:
        root = Path(runtime) if runtime else runtime_root()
    except Exception:  # noqa: BLE001
        return None
    cand = root / "gpu" / "llama"
    if (cand / "llama-quantize.exe").is_file():
        return cand
    return None


# ----------------------------------------------------------------------------
# 子进程流式读取
# ----------------------------------------------------------------------------

_TENSOR_LINE = re.compile(r"^INFO:hf-to-gguf:(blk\.|model\.layers|layers\.|transformer\.)", re.I)
_QUANT_PROGRESS = re.compile(r"\[\s*(\d+)\s*/\s*(\d+)\]")


class _Proc:
    """带取消能力和逐行回调的子进程封装。"""

    def __init__(self, cmd, cwd=None, env=None):
        self.cmd = [str(c) for c in cmd]
        self.cwd = str(cwd) if cwd else None
        self.env = env
        self.proc = None
        self._q: queue.Queue = queue.Queue()

    def run(self, on_line, on_tick=None, cancel: threading.Event | None = None):
        env = dict(os.environ)
        env.update(
            {
                "PYTHONIOENCODING": "utf-8",
                "PYTHONUNBUFFERED": "1",
                "PYTHONUTF8": "1",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "KMP_DUPLICATE_LIB_OK": "TRUE",
            }
        )
        if self.env:
            env.update(self.env)

        self.proc = subprocess.Popen(
            self.cmd,
            cwd=self.cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=CREATE_NO_WINDOW,
        )

        def _reader():
            try:
                for line in self.proc.stdout:
                    self._q.put(line.rstrip("\r\n"))
            finally:
                try:
                    self.proc.stdout.close()
                except Exception:  # noqa: BLE001
                    pass
                self._q.put(None)

        t = threading.Thread(target=_reader, daemon=True)
        t.start()

        tail: list[str] = []
        while True:
            try:
                line = self._q.get(timeout=0.6)
            except queue.Empty:
                if cancel is not None and cancel.is_set():
                    self.kill()
                    raise CancelledError("已取消")
                if on_tick:
                    on_tick()
                continue

            if line is None:
                break
            if cancel is not None and cancel.is_set():
                self.kill()
                raise CancelledError("已取消")
            tail.append(line)
            if len(tail) > 40:
                tail.pop(0)
            on_line(line)

        code = self.proc.wait()
        return code, tail

    def kill(self):
        if not self.proc:
            return
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(self.proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=CREATE_NO_WINDOW,
                )
            else:
                self.proc.kill()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.proc.wait(timeout=10)
        except Exception:  # noqa: BLE001
            pass


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------

def run_job(cfg: JobConfig, hooks) -> dict:
    """执行完整流水线。

    hooks 需要提供：
        log(text, level='info')
        phase(label)
        progress(cur, total)
    """
    log = hooks.log
    phase = hooks.phase
    progress = hooks.progress
    cancel: threading.Event = hooks.cancel

    py_exe, llama_dir = find_runtime()
    script = llama_dir / "convert_hf_to_gguf.py"

    # 可选 GPU（CUDA）引擎：只影响量化阶段（llama-quantize 由 CUDA 版二进制提供）
    gpu_dir = gpu_llama_dir(llama_dir.parent) if str(cfg.engine).lower() == "cuda" else None
    if str(cfg.engine).lower() == "cuda":
        if gpu_dir:
            log(f"计算引擎：GPU（CUDA）· {gpu_dir}", "ok")
        else:
            log("未检测到 GPU（CUDA）组件，自动回退 CPU 引擎（结果相同，仅速度可能不同）", "warn")
    else:
        log("计算引擎：CPU（内置）", "muted")

    quant = (gpu_dir or llama_dir) / "llama-quantize.exe"

    info = inspect_model(cfg.input_path)
    if not info.ok:
        raise RuntimeError("；".join(info.problems) or "输入路径无效")

    fmt = FORMAT_MAP.get(cfg.fmt)
    if not fmt:
        raise RuntimeError(f"不支持的输出格式：{cfg.fmt}")

    out = Path(cfg.output_path)
    if out.suffix.lower() != ".gguf":
        out = out.with_suffix(".gguf")
    out.parent.mkdir(parents=True, exist_ok=True)

    stem = re.sub(r"[^\w.-]+", "_", out.stem)
    tmp_gguf = out.parent / f".{stem}.f16.tmp.gguf"

    is_quant = fmt["kind"] == "quant"
    convert_target = tmp_gguf if is_quant else out
    outtype = fmt.get("outtype", "f16")

    # 磁盘空间检查 -------------------------------------------------------
    need = info.weight_bytes * (2.4 if is_quant else 1.15)
    try:
        free = shutil.disk_usage(out.parent).free
        if free < need:
            log(
                f"警告：输出盘剩余 {human_size(free)}，预计需要约 {human_size(need)}，可能空间不足",
                "warn",
            )
    except Exception:  # noqa: BLE001
        pass

    t0 = time.time()

    # ---- 步骤 1：safetensors -> GGUF -------------------------------------
    phase(f"第 1 / {2 if is_quant else 1} 步 · 转换为 GGUF（{outtype}）")
    log(f"输入：{cfg.input_path}")
    log(f"识别：{info.arch} · {info.shards} 个权重分片 · {human_size(info.weight_bytes)}")

    if convert_target.exists():
        try:
            convert_target.unlink()
        except Exception:  # noqa: BLE001
            pass

    cmd = [py_exe, "-X", "utf8", script, str(cfg.input_path), "--outfile", str(convert_target), "--outtype", outtype]
    log("$ convert_hf_to_gguf.py " + " ".join(_q(c) for c in cmd[3:]), "cmd")

    total_bytes = max(info.weight_bytes, 1)
    state = {"last_pct": -1}

    def convert_line(line: str):
        if not line.strip():
            return
        if _TENSOR_LINE.match(line):
            return  # 逐张量的冗长行，进度用文件体积推算
        level = "info"
        low = line.lower()
        if "error" in low or "traceback" in low or "failed" in low:
            level = "error"
        elif "warn" in low:
            level = "warn"
        log(line, level)

    def convert_tick():
        try:
            written = convert_target.stat().st_size if convert_target.exists() else 0
        except Exception:  # noqa: BLE001
            written = 0
        pct = int(min(0.995, written / total_bytes) * 100)
        if pct != state["last_pct"]:
            state["last_pct"] = pct
            progress(pct, 100)

    code, tail = _Proc(cmd, cwd=llama_dir).run(convert_line, convert_tick, cancel)
    if code != 0:
        msg = _friendly_error(tail, "转换失败")
        raise RuntimeError(msg)
    if not convert_target.exists() or convert_target.stat().st_size == 0:
        raise RuntimeError("转换未生成有效文件，请检查日志")

    progress(100, 100)
    conv_size = convert_target.stat().st_size
    log(f"GGUF 写出完成：{human_size(conv_size)}", "ok")

    if not is_quant:
        log(f"全部完成，用时 {time.time() - t0:.1f} 秒", "ok")
        return {
            "output": str(out),
            "size": conv_size,
            "seconds": time.time() - t0,
            "fmt": fmt["id"],
            "tmp": "",
        }

    # ---- 步骤 2：量化 ----------------------------------------------------
    if not Path(quant).is_file():
        raise RuntimeError("缺少 llama-quantize.exe，运行环境不完整")
    if out.exists():
        try:
            out.unlink()
        except Exception:  # noqa: BLE001
            pass

    phase(f"第 2 / 2 步 · 量化 {fmt['id']}")
    qcmd = [quant, str(tmp_gguf), str(out), fmt["id"]]
    threads = int(cfg.threads or 0)
    if threads > 0:
        qcmd.append(str(threads))
    qdir = gpu_dir or llama_dir
    log("$ llama-quantize " + " ".join(_q(c) for c in qcmd[1:]), "cmd")

    qstate = {"total": 0, "down": False}

    def quant_line(line: str):
        if not line.strip():
            return
        m = _QUANT_PROGRESS.search(line)
        if m:
            i, n = int(m.group(1)), int(m.group(2))
            qstate["total"] = n
            progress(i, n)
        level = "info"
        low = line.lower()
        if "error" in low or "failed" in low:
            level = "error"
        elif low.startswith("warning") or "warning:" in low:
            level = "warn"
        log(line, level)

    def quant_tick():
        if qstate["total"]:
            return
        try:
            written = out.stat().st_size if out.exists() else 0
        except Exception:  # noqa: BLE001
            written = 0
        est = estimate_output_bytes(conv_size, fmt["id"]) or 1
        progress(int(min(0.99, written / est) * 100), 100)

    code, tail = _Proc(qcmd, cwd=qdir).run(quant_line, quant_tick, cancel)
    if code != 0:
        msg = _friendly_error(tail, "量化失败")
        raise RuntimeError(msg)
    if not out.exists():
        raise RuntimeError("量化未生成输出文件，请检查日志")

    final_size = out.stat().st_size
    progress(100, 100)

    if not cfg.keep_intermediate:
        if _try_remove(tmp_gguf):
            pass
        else:
            log(f"提示：中间文件暂时无法删除（可能被杀毒软件占用），可稍后手动删除：{tmp_gguf}", "warn")
    else:
        log(f"中间文件已保留：{tmp_gguf}", "info")

    ratio = (final_size / info.weight_bytes * 100) if info.weight_bytes else 0
    log(
        f"全部完成：{human_size(final_size)}（约为原始权重的 {ratio:.0f}%），"
        f"用时 {time.time() - t0:.1f} 秒",
        "ok",
    )
    return {
        "output": str(out),
        "size": final_size,
        "seconds": time.time() - t0,
        "fmt": fmt["id"],
        "tmp": str(tmp_gguf) if cfg.keep_intermediate else "",
    }


def _friendly_error(tail: list[str], prefix: str) -> str:
    """从日志尾部提炼一条可读的错误信息。"""
    tail = [l.strip() for l in tail if l.strip()]
    for line in reversed(tail):
        low = line.lower()
        if any(k in low for k in ("error", "traceback", "assert", "keyerror", "not found", "unknown", "unsupported")):
            return f"{prefix}：{line[:300]}"
    last = tail[-1] if tail else "无输出"
    return f"{prefix}（退出码非 0）：{last[:300]}"


def cleanup_staging(out_path: Path):
    """清理上一次中断/被杀软锁住而遗留的临时文件。"""
    try:
        parent = Path(out_path).parent
        d = parent / ".s2g_tmp"
        if d.is_dir():
            shutil.rmtree(d, ignore_errors=True)
        for leftover in parent.glob(".*.f16.tmp.gguf"):
            _try_remove(leftover, tries=2)
    except Exception:  # noqa: BLE001
        pass


def _try_remove(p: Path, tries: int = 10) -> bool:
    """Windows 下文件常被杀软/索引短暂占用，带退避重试删除。"""
    for i in range(tries):
        try:
            p.unlink()
            return True
        except FileNotFoundError:
            return True
        except Exception:  # noqa: BLE001
            if i < tries - 1:
                time.sleep(0.5)
    return not p.exists()

def cli_main(argv=None) -> int:
    """命令行入口（也供打包后的 exe 用 --cli 调用，便于自动化验证）。"""
    import argparse

    ap = argparse.ArgumentParser(prog="Safetensors2GGUF --cli", description="Safetensors → GGUF（命令行模式）")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--fmt", default="Q4_K_M", choices=[f["id"] for f in FORMATS])
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--keep-intermediate", action="store_true")
    ap.add_argument("--engine", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--info-only", action="store_true")
    args = ap.parse_args(argv)

    if args.info_only:
        info = inspect_model(args.input)
        print(f"arch={info.arch} shards={info.shards} bytes={info.weight_bytes} tokenizer={info.has_tokenizer}")
        print("problems=", info.problems)
        return 0

    class _Hooks:
        cancel = threading.Event()

        @staticmethod
        def log(text, level="info"):
            print(f"[{level}] {text}", flush=True)

        @staticmethod
        def phase(label):
            print(f"== {label}", flush=True)

        @staticmethod
        def progress(cur, total):
            pass

    cfg = JobConfig(
        input_path=Path(args.input),
        output_path=Path(args.output),
        fmt=args.fmt,
        threads=args.threads,
        keep_intermediate=args.keep_intermediate,
        engine=args.engine,
    )
    try:
        res = run_job(cfg, _Hooks)
    except Exception as exc:  # noqa: BLE001
        print(f"FAILED: {exc}", flush=True)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
