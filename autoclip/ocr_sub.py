"""画面英文字幕识别模块（全样式通吃 + DirectML 显卡加速 + NVDEC 硬件解码版）。

v3.3.1 全面兼容各种英文字幕样式：
- 彻底去掉“仅限纯白+纯黑描边”的死板限制，改用高对比度边缘活性检测，通吃：
  * 白色黑边字幕、纯白无黑边/柔光阴影字幕（如白床单上的医院剧字幕）；
  * 青蓝色/黄色/渐变色/卡拉OK逐词渐显字幕；
  * 9:16 居中字幕、3:4 偏下字幕、1:1 底部字幕（扫描区扩至 42%~92%）；
- 支持逐词渐显字幕自动前缀合并（避免一句拆成好几条半截）；
- 自动测量原英文字幕纵坐标，让中文字幕紧贴其正下方不重叠。
"""

from __future__ import annotations

import difflib
import re
import subprocess
import threading
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .asr import RawSegment
from .hardware import find_ffmpeg_binary
from .proc_mgr import register_proc, unregister_proc
from .renderer import probe_video

_OCR_LOCK = threading.Lock()
_OCR_INSTANCE = None
_OCR_BACKEND = "CPU"


def _get_ocr(log_cb: Optional[Callable[[str], None]] = None):
    global _OCR_INSTANCE, _OCR_BACKEND
    with _OCR_LOCK:
        if _OCR_INSTANCE is not None:
            return _OCR_INSTANCE, _OCR_BACKEND

        from rapidocr_onnxruntime import RapidOCR

        providers: list[str] = []
        try:
            import onnxruntime as ort

            providers = list(ort.get_available_providers())
        except Exception:
            providers = []

        if "DmlExecutionProvider" in providers:
            try:
                _OCR_INSTANCE = RapidOCR(
                    det_use_dml=True,
                    cls_use_dml=True,
                    rec_use_dml=True,
                    use_cls=False,
                )
                _OCR_BACKEND = "3060显卡 DirectML GPU"
                if log_cb:
                    log_cb("已开启显卡 GPU 加速（DirectML）进行全样式画面英文字幕识别！")
                return _OCR_INSTANCE, _OCR_BACKEND
            except Exception as e:
                if log_cb:
                    log_cb(f"DirectML 初始化失败（{e}），尝试 CUDA/CPU...")

        if "CUDAExecutionProvider" in providers:
            try:
                _OCR_INSTANCE = RapidOCR(
                    det_use_cuda=True,
                    cls_use_cuda=True,
                    rec_use_cuda=True,
                    use_cls=False,
                )
                _OCR_BACKEND = "显卡 CUDA GPU"
                return _OCR_INSTANCE, _OCR_BACKEND
            except Exception:
                pass

        _OCR_INSTANCE = RapidOCR(use_cls=False)
        _OCR_BACKEND = "CPU极速跳帧"
        return _OCR_INSTANCE, _OCR_BACKEND


def _extract_subtitle_activity_mask(rgb: np.ndarray) -> np.ndarray:
    """颜色无关的高对比度文字活性掩码：通吃纯白、无黑边柔光、青蓝/黄色/渐变特效英文字幕。"""
    mx = rgb.max(axis=2).astype(np.int16)
    # 局部亮度反差（相邻 3px 内存在明显明暗边沿，捕捉有阴影或无黑边的任意颜色高亮文字）
    nb_min = np.minimum(
        np.minimum(np.roll(mx, 3, axis=0), np.roll(mx, -3, axis=0)),
        np.minimum(np.roll(mx, 3, axis=1), np.roll(mx, -3, axis=1)),
    )
    bright_with_edge = (mx > 165) & ((mx - nb_min) > 45)
    # 同时兼容强饱和度彩色字幕（如青蓝/亮黄/发光卡拉OK字）
    mn = rgb.min(axis=2).astype(np.int16)
    vivid_text = (mx > 155) & ((mx - mn) > 70) & ((mx - nb_min) > 35)
    return bright_with_edge | vivid_text


def _dilate_mask(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    for d in (-2, 2):
        out |= np.roll(mask, d, axis=0) | np.roll(mask, d, axis=1)
    return out


def _box_looks_like_subtitle(
    box: list[list[float]],
    band_w: int,
    band_h: int,
) -> bool:
    """通用字幕框过滤器：放行任意颜色/对齐的英文字幕，仅过滤超大衣服印花与右下角解说小头像水印。"""
    xs = [p[0] for p in box]
    ys = [p[1] for p in box]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    bw = x1 - x0
    bh = y1 - y0
    if bw < 6 or bh < 5:
        return False

    # 1. 过滤超大艺术字/衣服大印花（单行字幕高度不会超过扫描带高度的 26%）
    if bh > band_h * 0.26:
        return False

    # 2. 过滤极角落贴边小台标/解说头像文字（如右下角 x>84% 且 y>78%）
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    if cx > band_w * 0.85 and cy > band_h * 0.78:
        return False

    return True


def _clean_ocr_english(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    letters = re.findall(r"[A-Za-z]", text)
    if len(letters) < 2:
        return ""
    # 过滤包含中文的误识（如画面自带的中文水印）
    if re.search(r"[\u4e00-\u9fff]", text):
        return ""
    return text


def _similar_or_progressive(a: str, b: str) -> bool:
    """判断两帧字幕是同一句，或是卡拉OK逐词渐显的延续（如 'What if the' -> 'What if the ocean'）。"""
    if not a or not b:
        return False
    na = re.sub(r"[^a-z0-9]", "", a.lower())
    nb = re.sub(r"[^a-z0-9]", "", b.lower())
    if not na or not nb:
        return False
    if na == nb:
        return True
    # 卡拉OK逐词渐显：前一句是后一句的前缀/子串（至少 4 个字母）
    if len(na) >= 4 and (nb.startswith(na) or na in nb):
        return True
    if len(nb) >= 4 and (na.startswith(nb) or nb in na):
        return True
    return difflib.SequenceMatcher(None, na, nb).ratio() >= 0.70


def _open_ffmpeg_frame_pipe(
    ffmpeg: str,
    video_path: Path,
    sample_fps: float,
    bw: int,
    bh: int,
    x0: int,
    y0: int,
    scale_w: int,
    scale_h: int,
    use_hwaccel: bool,
) -> subprocess.Popen:
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    hw_args = ["-hwaccel", "cuda"] if use_hwaccel else []
    cmd = [
        ffmpeg,
        *hw_args,
        "-i",
        str(video_path),
        "-vf",
        f"fps={sample_fps},crop={bw}:{bh}:{x0}:{y0},scale={scale_w}:{scale_h}",
        "-threads",
        "2",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-loglevel",
        "error",
        "-",
    ]
    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )


def extract_onscreen_english_subtitles(
    video_path: Path,
    log_cb: Optional[Callable[[str], None]] = None,
    progress_cb: Optional[Callable[[float], None]] = None,
    sample_fps: float = 2.5,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[list[RawSegment], Optional[float], Optional[float]]:
    """全样式极速扫描画面英文字幕区（42%~92%），通吃白色/彩色/无黑边/渐变/逐词渐显字幕。"""
    ocr, backend = _get_ocr(log_cb=log_cb)
    ffmpeg = find_ffmpeg_binary("ffmpeg")
    info = probe_video(video_path)

    # 扫描区间 42%..92%：覆盖 9:16 居中(46%-56%)、3:4 偏下(64%-75%)、1:1/横屏底部(75%-90%)
    y0 = int(info.height * 0.42)
    y1 = int(info.height * 0.92)
    x0 = int(info.width * 0.03)
    x1 = int(info.width * 0.97)
    bw = (x1 - x0) - ((x1 - x0) % 2)
    bh = (y1 - y0) - ((y1 - y0) % 2)

    scale_w = min(bw, 640)
    scale_w -= scale_w % 2
    scale_h = int(round(bh * (scale_w / bw)))
    scale_h -= scale_h % 2

    if log_cb:
        log_cb(f"正在极速扫描画面英文字幕（全样式 · {backend}）：{video_path.name}")

    frame_bytes = scale_w * scale_h * 3
    total_est_frames = max(1, int(info.duration * sample_fps))
    min_active_px = max(20, int(scale_w * scale_h * 0.0005))

    proc = _open_ffmpeg_frame_pipe(
        ffmpeg, video_path, sample_fps, bw, bh, x0, y0, scale_w, scale_h, use_hwaccel=("GPU" in backend)
    )
    register_proc(proc)
    assert proc.stdout is not None
    first_buf = proc.stdout.read(frame_bytes)
    if len(first_buf) < frame_bytes:
        unregister_proc(proc)
        proc.wait()
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("用户已停止任务")
        proc = _open_ffmpeg_frame_pipe(
            ffmpeg, video_path, sample_fps, bw, bh, x0, y0, scale_w, scale_h, use_hwaccel=False
        )
        register_proc(proc)
        assert proc.stdout is not None
        first_buf = proc.stdout.read(frame_bytes)

    frame_texts: list[tuple[float, str]] = []
    en_top_pcts: list[float] = []
    en_bottom_pcts: list[float] = []
    prev_dil_mask: Optional[np.ndarray] = None
    prev_text: str = ""
    frame_idx = 0
    ocr_calls = 0

    buf = first_buf
    try:
        while len(buf) == frame_bytes:
            if cancel_event is not None and cancel_event.is_set():
                try:
                    proc.terminate()
                except Exception:
                    pass
                raise InterruptedError("用户已停止任务")
            t = frame_idx / sample_fps
            frame_idx += 1

            rgb = np.frombuffer(buf, dtype=np.uint8).reshape(scale_h, scale_w, 3)
            amask = _extract_subtitle_activity_mask(rgb)
            acount = int(amask.sum())

            if acount < min_active_px:
                cur_text = ""
                prev_dil_mask = None
                prev_text = ""
            else:
                dil_mask = _dilate_mask(amask)
                reuse = False
                # 每隔 3 帧强制复检一次，确保卡拉OK逐词渐显能抓到最完整的句子
                if prev_dil_mask is not None and prev_text and (frame_idx % 3 != 0):
                    inter = np.logical_and(prev_dil_mask, dil_mask).sum()
                    union = np.logical_or(prev_dil_mask, dil_mask).sum()
                    if union > 0 and (inter / union) >= 0.72:
                        reuse = True

                if reuse:
                    cur_text = prev_text
                else:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("用户已停止任务")
                    with _OCR_LOCK:
                        if cancel_event is not None and cancel_event.is_set():
                            raise InterruptedError("用户已停止任务")
                        res, _ = ocr(rgb)
                    ocr_calls += 1
                    kept_lines: list[tuple[float, float, float, str]] = []
                    if res:
                        for item in res:
                            box, txt, score = item[0], str(item[1]), float(item[2])
                            if score < 0.45:
                                continue
                            if not _box_looks_like_subtitle(box, scale_w, scale_h):
                                continue
                            cleaned = _clean_ocr_english(txt)
                            if cleaned:
                                ys_box = [p[1] for p in box]
                                y_min_b = min(ys_box)
                                y_max_b = max(ys_box)
                                y_center = (y_min_b + y_max_b) / 2.0
                                kept_lines.append((y_center, y_min_b, y_max_b, cleaned))
                    kept_lines.sort(key=lambda x: x[0])
                    cur_text = " ".join(x[3] for x in kept_lines).strip()
                    if kept_lines:
                        band_top_y = min(x[1] for x in kept_lines) / max(scale_h, 1) * bh + y0
                        band_bot_y = max(x[2] for x in kept_lines) / max(scale_h, 1) * bh + y0
                        en_top_pcts.append(band_top_y / max(info.height, 1) * 100.0)
                        en_bottom_pcts.append(band_bot_y / max(info.height, 1) * 100.0)
                    prev_dil_mask = dil_mask
                    prev_text = cur_text

            frame_texts.append((t, cur_text))
            if progress_cb and frame_idx % 5 == 0:
                progress_cb(min(0.99, frame_idx / total_est_frames))

            buf = proc.stdout.read(frame_bytes)
    finally:
        unregister_proc(proc)
        try:
            proc.wait(timeout=1.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    raw_groups: list[tuple[float, float, list[str]]] = []
    step_dt = 1.0 / sample_fps
    for t, txt in frame_texts:
        if not txt:
            continue
        if raw_groups:
            g_start, g_end, g_txts = raw_groups[-1]
            if (t - g_end) <= (step_dt * 1.6) and _similar_or_progressive(g_txts[-1], txt):
                raw_groups[-1] = (g_start, t + step_dt, g_txts + [txt])
                continue
        raw_groups.append((t, t + step_dt, [txt]))

    segments: list[RawSegment] = []
    for g_start, g_end, g_txts in raw_groups:
        if (g_end - g_start) < 0.28 and len(g_txts) < 2:
            continue
        # 优先选最完整（最长）且稳定出现的文本（兼容卡拉OK逐词渐显）
        counts = Counter(g_txts)
        max_len = max(len(s) for s in g_txts)
        long_candidates = [s for s in counts.keys() if len(s) >= max_len * 0.85]
        best_txt = max(long_candidates, key=lambda s: (counts[s], len(s)))
        segments.append(
            RawSegment(
                index=len(segments) + 1,
                start=round(g_start, 2),
                end=round(min(g_end, info.duration), 2),
                text=best_txt,
                words=[],
            )
        )

    en_top_pct: Optional[float] = None
    en_bottom_pct: Optional[float] = None
    if len(en_bottom_pcts) >= 3:
        med_bot = float(np.median(en_bottom_pcts))
        valid_bots = [b for b in en_bottom_pcts if abs(b - med_bot) <= 12.0]
        valid_tops = [tp for tp, b in zip(en_top_pcts, en_bottom_pcts) if abs(b - med_bot) <= 12.0]
        if valid_bots:
            en_bottom_pct = round(float(np.percentile(valid_bots, 88)), 2)
            en_top_pct = round(float(np.percentile(valid_tops, 15)), 2)

    if progress_cb:
        progress_cb(1.0)
    if log_cb:
        pos_info = f"，原英文字幕底部位置约 {en_bottom_pct:.1f}%" if en_bottom_pct is not None else ""
        log_cb(
            f"画面英文字幕扫描完成（总帧 {frame_idx}，实际识别 {ocr_calls} 次），"
            f"精准锁定 {len(segments)} 条英文字幕{pos_info}。"
        )
    return segments, en_top_pct, en_bottom_pct
