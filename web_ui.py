"""
SkyReels-V3 增强版 Web 管理控制界面
基于 Gradio 6.x 构建 — 完整参数暴露 + 多角色数字人解锁
"""
import os
import sys
import time
import math
import copy
import queue
import random
import shutil
import logging
import subprocess
import threading
import traceback
from datetime import datetime
from functools import partial
from collections import deque
from pathlib import Path
from tqdm import tqdm as _orig_tqdm

import gradio as gr
import imageio
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from diffusers.utils import load_image
import wget

# ============================================================
# 项目路径配置
# ============================================================
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(_PROJECT_ROOT, "result")
HISTORY_DIR = os.path.join(_PROJECT_ROOT, "web_history")
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(HISTORY_DIR, exist_ok=True)

from skyreels_v3.configs import WAN_CONFIGS
from skyreels_v3.modules import download_model
from skyreels_v3.pipelines import (
    ReferenceToVideoPipeline,
    ShotSwitchingExtensionPipeline,
    SingleShotExtensionPipeline,
    TalkingAvatarPipeline,
)
from skyreels_v3.utils.avatar_preprocess import preprocess_audio

# ============================================================
# 实时日志系统 (与 app.py 兼容)
# ============================================================

class RealtimeLogHandler(logging.Handler):
    def __init__(self, log_queue):
        super().__init__()
        self.log_queue = log_queue
    def emit(self, record):
        try:
            msg = self.format(record)
            self.log_queue.append(msg)
        except Exception:
            pass


class GenerationLogger:
    def __init__(self, max_logs=300):
        self.log_queue = deque(maxlen=max_logs)
        self.lock = threading.Lock()
        self.handler = None

    def start_capture(self):
        self.log_queue.clear()
        self.handler = RealtimeLogHandler(self.log_queue)
        self.handler.setFormatter(logging.Formatter(
            "[%(asctime)s] %(levelname)s - %(message)s", datefmt="%H:%M:%S"
        ))
        root_logger = logging.getLogger()
        skyreels_logger = logging.getLogger("skyreels_v3")
        root_logger.addHandler(self.handler)
        skyreels_logger.addHandler(self.handler)
        root_logger.setLevel(logging.INFO)
        skyreels_logger.setLevel(logging.INFO)
        global _tqdm_log_callback
        _tqdm_log_callback = self.add
        self.patch_tqdm()

    def stop_capture(self):
        if self.handler:
            logging.getLogger().removeHandler(self.handler)
            logging.getLogger("skyreels_v3").removeHandler(self.handler)
            self.handler = None
        self.restore_tqdm()
        global _tqdm_log_callback
        _tqdm_log_callback = None

    def add(self, msg, level="INFO"):
        ts = datetime.now().strftime("%H:%M:%S")
        formatted = f"[{ts}] {msg}"
        with self.lock:
            self.log_queue.append(formatted)
        print(formatted, flush=True)

    def get_all(self):
        with self.lock:
            return "\n".join(list(self.log_queue))

    def patch_tqdm(self):
        self._orig_tqdm_refs = {}
        for modname in [
            "skyreels_v3.pipelines.single_shot_extension_pipeline",
            "skyreels_v3.pipelines.shot_switching_extension_pipeline",
            "skyreels_v3.pipelines.talking_avatar_pipeline",
            "skyreels_v3.pipelines.reference_to_video_pipeline",
        ]:
            try:
                mod = sys.modules.get(modname)
                if mod and hasattr(mod, "tqdm"):
                    self._orig_tqdm_refs[modname] = mod.tqdm
                    mod.tqdm = TqdmProgressLogger
            except Exception:
                pass

    def restore_tqdm(self):
        for modname, orig in self._orig_tqdm_refs.items():
            try:
                mod = sys.modules.get(modname)
                if mod:
                    mod.tqdm = orig
            except Exception:
                pass
        self._orig_tqdm_refs = {}


_tqdm_log_callback = None

class TqdmProgressLogger(_orig_tqdm):
    def __init__(self, *args, **kwargs):
        import os as _os
        self._devnull_fd = open(_os.devnull, "w")
        kwargs.setdefault("file", self._devnull_fd)
        kwargs.setdefault("disable", False)
        kwargs.setdefault("leave", False)
        super().__init__(*args, **kwargs)
        self._prev_pct = -1

    def display(self, *args, **kwargs):
        pass

    def update(self, n=1):
        super().update(n)
        total = getattr(self, "total", None)
        if total and total > 0 and _tqdm_log_callback is not None:
            pct = int(self.n / total * 100)
            if pct != self._prev_pct and pct % 5 == 0:
                self._prev_pct = pct
                desc = getattr(self, "desc", "") or "生成进度"
                _tqdm_log_callback(f"🔄 {desc}: {pct}% ({self.n}/{total})")

    def close(self):
        total = getattr(self, "total", None)
        if total and total > 0 and self.n > 0 and _tqdm_log_callback is not None:
            if self._prev_pct < 95:
                _tqdm_log_callback(f"🔄 {getattr(self, 'desc', '') or '生成进度'}: 100% ({self.n}/{total})")
            elif self._prev_pct == 100:
                pass
            else:
                _tqdm_log_callback(f"🔄 {getattr(self, 'desc', '') or '生成进度'}: 100% ({self.n}/{total})")
        super().close()
        if hasattr(self, "_devnull_fd") and self._devnull_fd:
            self._devnull_fd.close()
            self._devnull_fd = None


gen_logger = GenerationLogger(max_logs=300)

# ============================================================
# 全局配置
# ============================================================

MODEL_ID_CONFIG = {
    "single_shot_extension": os.path.join(_PROJECT_ROOT, "models", "SkyReels-V3-Video-Extension"),
    "shot_switching_extension": os.path.join(_PROJECT_ROOT, "models", "SkyReels-V3-Video-Extension"),
    "reference_to_video": os.path.join(_PROJECT_ROOT, "models", "SkyReels-V3-Reference2Video"),
    "talking_avatar": os.path.join(_PROJECT_ROOT, "models", "SkyReels-V3-TalkingAvatar"),
}

TASK_INFO = {
    "single_shot_extension": {
        "name": "单镜头视频扩展",
        "description": "将现有视频无缝延长，保持运动连贯性和场景一致性。支持 5-30 秒扩展。",
        "icon": "🎬",
    },
    "shot_switching_extension": {
        "name": "镜头切换扩展",
        "description": "支持电影级转场效果（推近、拉远、正反打、多视角、空镜头），限 2-5 秒。",
        "icon": "🎥",
    },
    "reference_to_video": {
        "name": "参考图生成视频",
        "description": "输入 1-4 张参考图（人物、物体、背景），结合文字提示生成连贯视频。",
        "icon": "🖼️",
    },
    "talking_avatar": {
        "name": "数字人说话视频",
        "description": "输入人物肖像和音频，生成逼真的说话视频。✅ 已解锁多角色对话模式！",
        "icon": "🗣️",
    },
}

# ============================================================
# 提示词模板 — 从底层代码和官方示例中整理扩充
# ============================================================
# 来源:
#   - generate_video.py 默认提示词
#   - talking_avatar_19B.py sample_neg_prompt (负向提示词)
#   - talking_avatar_pipeline.py connection_prompt 用法
#   - shot_switching_extension_pipeline.py 镜头前缀定义
#   - app.py / web_ui.py 已有模板
# ============================================================

PROMPT_TEMPLATES = {
    "reference_to_video": [
        # --- 人物场景 ---
        "描述场景中的动作和氛围，保持参考图中人物/物体的一致性。",
        "一个年轻人在公园里散步，阳光明媚，树叶随风摇曳。",
        "人物缓慢转身，微笑看向镜头，自然光，浅景深。",
        "一位女士在咖啡馆里翻阅杂志，窗外阳光洒入，氛围宁静。",
        "运动员在操场上奔跑，慢动作，肌肉线条清晰，动态模糊背景。",
        "舞蹈家在舞台上旋转，灯光跟随动作变化，电影质感。",
        # --- 产品展示 ---
        "产品展示镜头，缓慢旋转，突出产品细节和质感。",
        "产品 360 度展示，柔和光线，白色背景，商业摄影风格。",
        "特写镜头缓慢推进，展示产品材质纹理和工艺细节。",
        "产品在自然环境中使用，生活方式场景，温暖色调。",
        # --- 风景/城市 ---
        "城市夜景延时摄影，车流如织，霓虹闪烁。",
        "日出时分的山间风景，云雾缭绕，光线逐渐变亮。",
        "海边日落，海浪轻拍沙滩，天空渐变色彩。",
        "森林小径，阳光透过树叶洒下光斑，微风轻拂。",
        # --- 电影/艺术 ---
        "电影质感，慢动作，浅景深，自然光。",
        "赛博朋克风格，霓虹灯光，雨夜街道，反射倒影。",
        "复古胶片质感，暖色调，颗粒感，20世纪60年代风格。",
        "极简主义构图，大面积留白，单一主体突出。",
    ],
    "single_shot_extension": [
        # --- 自然延续 ---
        "延续当前场景，保持人物动作和环境的自然连贯。",
        "镜头继续向前移动，展示更多背景细节。",
        "保持当前节奏，场景自然过渡。",
        # --- 动作推进 ---
        "人物继续行走，逐渐加快步伐，表情变得急切。",
        "动作逐渐展开，从静止到运动，过渡自然流畅。",
        "场景中的角色开始互动，对话自然，表情生动。",
        # --- 氛围变化 ---
        "光线逐渐变暗，从白天过渡到黄昏，色调变暖。",
        "天气开始变化，云层聚集，光线变得柔和。",
        "场景氛围从安静逐渐变得活跃，背景人物增多。",
        # --- 镜头运动 ---
        "镜头缓慢上摇，从地面逐渐展示到天空全景。",
        "镜头跟随人物移动，保持中景距离，背景自然虚化。",
        "缓慢推近镜头，逐渐聚焦到关键细节上。",
    ],
    "shot_switching_extension": [
        # --- 官方 5 种镜头前缀 ---
        "[ZOOM_IN_CUT] 镜头推近，聚焦到人物面部特写，保持场景氛围一致。",
        "[ZOOM_OUT_CUT] 镜头拉远，展示全景环境。",
        "[REVERSE_SHOT] 切换到对面视角，展示另一个人物的反应。",
        "[MULTI_ANGLE] 多角度展示同一场景。",
        "[EMPTY_SHOT] 切换到环境空镜。",
        # --- 推近变体 ---
        "[ZOOM_IN_CUT] 缓慢推近到产品细节，展示纹理和工艺。",
        "[ZOOM_IN_CUT] 推近到食物特写，蒸汽升腾，色彩鲜艳。",
        "[ZOOM_IN_CUT] 推近到自然景观细节，花朵绽放，露珠闪烁。",
        # --- 拉远变体 ---
        "[ZOOM_OUT_CUT] 从人物特写拉远到城市全景，展现宏大场景。",
        "[ZOOM_OUT_CUT] 从室内拉远到建筑外观，展示整体环境。",
        # --- 正反打变体 ---
        "[REVERSE_SHOT] 切换到听众视角，展示观众的反应和表情。",
        "[REVERSE_SHOT] 切换到面试官视角，营造对话张力。",
    ],
    "talking_avatar": [
        # ============================================================
        # 单人模式 — 从底层 connection_prompt 和官方示例整理
        # 底层默认: "a person is talking"
        # ============================================================
        # --- 商务/专业 ---
        "A person is speaking confidently. Use a static shot.",
        "A professional presenter talking to the camera.",
        "A business executive giving a presentation, professional attire, office background.",
        "A news anchor delivering the news, serious expression, studio lighting.",
        "A teacher explaining a concept, gesturing naturally, classroom setting.",
        # --- 日常/生活 ---
        "A person having a conversation, natural expressions.",
        "A person telling a story with animated facial expressions, warm lighting.",
        "A vlogger talking to the camera, casual style, home background.",
        "A person sharing their thoughts, relaxed posture, natural smile.",
        "A person giving a product review, holding the product, enthusiastic expression.",
        # --- 情感表达 ---
        "A person speaking with emotion, tears in eyes, soft lighting, close-up shot.",
        "A person laughing and talking, joyful expression, bright atmosphere.",
        "A person delivering an important announcement, serious and focused expression.",
        "A person singing softly, emotional expression, warm ambient lighting.",
        # --- 教育/知识 ---
        "A professor lecturing, pointing at notes, academic setting.",
        "A doctor explaining medical information, professional and reassuring demeanor.",
        "A chef demonstrating a recipe, talking while cooking, kitchen background.",
        "A fitness instructor giving exercise tips, energetic and motivating.",
        # ============================================================
        # 双人模式 — 多角色对话场景 (NEW)
        # ============================================================
        "Two people having a friendly conversation, taking turns speaking, natural interaction.",
        "A host interviewing a guest, professional studio setting, both facing camera.",
        "Two colleagues discussing a project, pointing at documents, office environment.",
        "A parent and child talking, warm family atmosphere, living room setting.",
        "Two friends catching up over coffee, relaxed body language, cafe background.",
        "A debate between two people, expressive gestures, formal setting.",
        # ============================================================
        # 三人模式 — 小组讨论场景 (NEW)
        # ============================================================
        "Three people in a panel discussion, taking turns speaking, professional setting.",
        "A group meeting with three team members, collaborative atmosphere, office background.",
        "Three friends having a lively conversation, laughing and gesturing, casual setting.",
        "A teacher and two students discussing, educational environment, engaged expressions.",
        # ============================================================
        # 四人模式 — 多人会议场景 (NEW)
        # ============================================================
        "Four people in a business meeting, round table discussion, professional attire.",
        "A panel of four experts giving their opinions, formal conference setting.",
        "Four family members having a dinner conversation, warm home atmosphere.",
        "Four team members brainstorming ideas, whiteboard in background, energetic mood.",
    ],
}

# ============================================================
# 负向提示词模板 — 从 talking_avatar_19B.py sample_neg_prompt 提取
# ============================================================
# 底层默认负向提示词:
# "bright tones, overexposed, static, blurred details, subtitles, style,
#  works, paintings, images, static, overall gray, worst quality, low quality,
#  JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands,
#  poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers,
#  still picture, messy background, three legs, many people in the background,
#  walking backwards"
# ============================================================

NEGATIVE_PROMPT_TEMPLATES = {
    "reference_to_video": [
        "worst quality, low quality, blurry, distorted, deformed, ugly, bad anatomy, disfigured, poorly drawn, missing limbs, extra limbs, mutation, mutated, extra fingers, fewer fingers, cropped, watermark, signature, text, logo",
        "static, frozen, still image, painting, drawing, illustration, cartoon, anime, 3d render, CGI, oversaturated, underexposed, overexposed",
        "JPEG artifacts, compression artifacts, noise, grain, pixelated, low resolution, out of focus",
    ],
    "single_shot_extension": [
        "scene change, discontinuity, jump cut, flickering, inconsistent lighting, inconsistent character, morphing, warping, distortion",
        "sudden movement, jerky motion, unnatural transition, glitching, artifacting, tearing",
        "different character, different setting, time jump, seasonal change, weather change without transition",
    ],
    "shot_switching_extension": [
        "poor transition, jarring cut, inconsistent lighting between shots, mismatched color grading, scene discontinuity",
        "blurry transition, flickering, glitching, artifacting during cut, inconsistent camera angle",
        "character inconsistency, background mismatch, time discontinuity, lighting mismatch",
    ],
    "talking_avatar": [
        # 底层默认负向提示词 (从 talking_avatar_19B.py 提取)
        "bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards",
        # 口型同步相关
        "mismatched lip sync, out of sync audio, frozen mouth, no mouth movement, exaggerated mouth movement, distorted face during speech",
        # 画面质量相关
        "blurred face, pixelated, low resolution, watermark, text overlay, subtitles, captions, frame rate drop, stuttering video",
    ],
}

# ============================================================
# connection_prompt 模板 — 用于数字人姿态一致性
# 底层通过 CLIP 编码, 与主 prompt 和负向提示词一起输入
# ============================================================
CONNECTION_PROMPT_TEMPLATES = {
    "默认": "a person is talking",
    "商务演讲": "a professional person giving a presentation, standing confidently",
    "新闻播报": "a news anchor sitting at a desk, professional posture",
    "课堂教学": "a teacher standing in front of a class, gesturing naturally",
    "日常对话": "a person having a casual conversation, relaxed posture",
    "产品评测": "a person holding and reviewing a product, engaged expression",
    "情感表达": "a person speaking emotionally, expressive facial movements",
    "多人对话": "multiple people having a conversation, taking turns speaking",
    "正式会议": "people in a formal meeting, professional body language",
    "家庭场景": "family members talking at home, warm and relaxed atmosphere",
}

# 参数预设
PARAM_PRESETS = {
    "快速模式": {"sampling_steps": 1, "num_inference_steps": 4, "resolution": "480P"},
    "平衡模式": {"sampling_steps": 4, "num_inference_steps": 8, "resolution": "540P"},
    "高质量模式": {"sampling_steps": 8, "num_inference_steps": 20, "resolution": "720P"},
    "极致质量": {"sampling_steps": 15, "num_inference_steps": 50, "resolution": "720P"},
}



# ============================================================
# 工具函数
# ============================================================

def maybe_download(path_or_url, save_dir):
    if os.path.exists(path_or_url):
        return path_or_url
    url = path_or_url
    filename = url.split("/")[-1]
    local_path = os.path.join(save_dir, filename)
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    if os.path.exists(local_path):
        return local_path
    wget.download(url, local_path)
    return local_path


def generate_seed():
    return random.randint(1, 4294967294)


def format_time(seconds):
    if seconds < 60:
        return f"{seconds}秒"
    return f"{seconds//60}分{seconds%60}秒"


def get_available_gpus():
    if not torch.cuda.is_available():
        return []
    gpus = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        mem_gb = props.total_memory / (1024**3)
        gpus.append({"id": i, "name": props.name, "memory": f"{mem_gb:.1f}GB"})
    return gpus


def get_gpu_stats():
    """获取 GPU 实时状态"""
    if not torch.cuda.is_available():
        return "CUDA 不可用"
    info = []
    for i in range(torch.cuda.device_count()):
        total = torch.cuda.get_device_properties(i).total_memory / (1024**3)
        allocated = torch.cuda.memory_allocated(i) / (1024**3)
        reserved = torch.cuda.memory_reserved(i) / (1024**3)
        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            usage = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
            pynvml.nvmlShutdown()
            info.append(f"GPU{i}: {allocated:.1f}/{total:.1f}GB | 温度:{temp}°C | 利用率:{usage}%")
        except Exception:
            info.append(f"GPU{i}: {allocated:.1f}/{total:.1f}GB | 保留:{reserved:.1f}GB")
    return " | ".join(info)


# ============================================================
# 生成历史记录管理
# ============================================================

class HistoryManager:
    """管理生成历史记录"""
    def __init__(self, history_dir=HISTORY_DIR, max_items=50):
        self.history_dir = history_dir
        self.max_items = max_items
        self.index_file = os.path.join(history_dir, ".history_index.json")
        self._load_index()

    def _load_index(self):
        import json
        if os.path.exists(self.index_file):
            try:
                with open(self.index_file) as f:
                    self.index = json.load(f)
            except Exception:
                self.index = []
        else:
            self.index = []

    def _save_index(self):
        import json
        with open(self.index_file, "w") as f:
            json.dump(self.index, f, ensure_ascii=False, indent=2)

    def add(self, task_type, video_path, prompt, params, seed, elapsed):
        import json
        record = {
            "id": str(len(self.index) + 1),
            "timestamp": datetime.now().isoformat(),
            "task_type": task_type,
            "video_path": video_path,
            "prompt": prompt[:100],
            "params": params,
            "seed": seed,
            "elapsed": elapsed,
        }
        self.index.insert(0, record)
        # 限制历史记录数量
        while len(self.index) > self.max_items:
            self.index.pop()
        self._save_index()
        return record

    def get_recent(self, n=20):
        return self.index[:n]

    def clear(self):
        self.index = []
        self._save_index()

    def delete(self, record_id):
        self.index = [r for r in self.index if r["id"] != record_id]
        self._save_index()


history_mgr = HistoryManager()

# ============================================================
# 任务队列系统
# ============================================================

class TaskQueue:
    """简单的任务队列，支持排队和取消"""
    def __init__(self):
        self.queue = []
        self.lock = threading.Lock()
        self.running = False
        self.current_task = None
        self.cancelled = False

    def add_task(self, task_fn, task_name):
        with self.lock:
            self.queue.append({"fn": task_fn, "name": task_name, "status": "pending"})

    def has_tasks(self):
        with self.lock:
            return len(self.queue) > 0 or self.running

    def get_next(self):
        with self.lock:
            if self.queue:
                self.running = True
                self.cancelled = False
                return self.queue.pop(0)
            self.running = False
            return None

    def cancel(self):
        self.cancelled = True

    def finish_current(self):
        self.running = False
        self.current_task = None


task_queue = TaskQueue()



# ============================================================
# 核心生成函数 - 完整参数暴露
# ============================================================

def run_reference_to_video(
    ref_imgs, prompt, duration, resolution, seed,
    use_offload, use_low_vram, gpu_id, model_id_override,
    # 高级参数
    guidance_scale=1.0,
    guidance_scale_img=1.0,
    num_inference_steps=8,
    max_sequence_length=512,
    negative_prompt="",
):
    """参考图生成视频 - 完整参数版本"""
    start_time = time.time()
    gen_logger.start_capture()
    try:
        gen_logger.add(f"🚀 开始任务: 参考图生成视频")
        model_id = model_id_override if model_id_override else MODEL_ID_CONFIG["reference_to_video"]
        gen_logger.add(f"📦 加载模型: {model_id}")
        model_path = download_model(model_id)

        if seed is None or seed == 0:
            seed = random.randint(1, 4294967294)
        random.seed(seed)
        gen_logger.add(f"🎲 随机种子: {seed}")

        device = f"cuda:{gpu_id}"
        gen_logger.add(f"🖥️  使用 GPU: {device} ({torch.cuda.get_device_name(gpu_id)})")
        gen_logger.add(f"💾 GPU 显存: {torch.cuda.get_device_properties(gpu_id).total_memory / 1024**3:.1f}GB")
        gen_logger.add(f"⚙️  Offload: {use_offload} | Low VRAM: {use_low_vram}")
        gen_logger.add(f"📊 高级参数: guidance={guidance_scale}, img_guidance={guidance_scale_img}, steps={num_inference_steps}, seq_len={max_sequence_length}")

        yield (None, "⏳ 正在初始化...", "", "", gen_logger.get_all(), 0)

        # 处理参考图
        if isinstance(ref_imgs, list):
            ref_img_paths = [maybe_download(p, os.path.join(_PROJECT_ROOT, "ref_imgs")) for p in ref_imgs if p]
        else:
            ref_img_paths = [maybe_download(ref_imgs, os.path.join(_PROJECT_ROOT, "ref_imgs"))]
        if not ref_img_paths:
            gen_logger.add("❌ 参考图无效！")
            yield (None, "❌ 请提供至少一张参考图！", "", "", gen_logger.get_all(), 0)
            return

        gen_logger.add(f"🖼️  参考图数量: {len(ref_img_paths)}")
        ref_images = [load_image(p) for p in ref_img_paths]

        gen_logger.add("📦 正在加载 Pipeline...")
        pipe = ReferenceToVideoPipeline(
            model_path=model_path, device=device, use_usp=False,
            offload=use_offload, low_vram=use_low_vram,
        )
        yield (None, "⏳ Pipeline 已加载，开始生成...", "", "", gen_logger.get_all(), 15)

        # 调用底层 __call__ 以暴露完整参数
        from skyreels_v3.pipelines.reference_to_video_pipeline import resize_ref_images
        from skyreels_v3.utils.util import get_height_width_from_image
        from diffusers.image_processor import VaeImageProcessor
        import torch

        height, width = get_height_width_from_image(ref_images[0], resolution)
        ref_images = resize_ref_images(ref_images, (width, height))
        num_frames = duration * 24 + 1

        gen_logger.add(f"📐 分辨率: {width}x{height}, 帧数: {num_frames}")
        gen_logger.add("⚙️  正在生成视频...")
        yield (None, "⏳ 正在生成视频...", "", "", gen_logger.get_all(), 20)

        kwargs = {
            "ref_imgs": ref_images,
            "prompt": prompt,
            "negative_prompt": negative_prompt if negative_prompt else "",
            "height": height,
            "width": width,
            "num_frames": num_frames,
            "guidance_scale": float(guidance_scale),
            "guidance_scale_img": float(guidance_scale_img),
            "generator": torch.Generator(device=device).manual_seed(seed),
            "output_type": "pt",
            "start_step": 0,
            "num_inference_steps": int(num_inference_steps),
            "max_sequence_length": int(max_sequence_length),
            "offload": use_offload,
            "block_offload": use_low_vram,
        }
        video_pt = pipe.pipeline(**kwargs).frames

        torch.cuda.empty_cache()

        # 转换视频帧
        batch_size = video_pt.shape[0]
        batch_video_frames = []
        for batch_idx in range(batch_size):
            pt_image = video_pt[batch_idx]
            pt_image = torch.stack([pt_image[i] for i in range(pt_image.shape[0])])
            image_np = VaeImageProcessor.pt_to_numpy(pt_image)
            image_pil = VaeImageProcessor.numpy_to_pil(image_np)
            batch_video_frames.append(image_pil)

        video_generate = batch_video_frames[0]
        final_images = []
        for frame in video_generate:
            frame = Image.fromarray(np.array(frame)).convert("RGB")
            final_images.append(np.array(frame))

        # 保存视频
        save_dir = os.path.join(RESULT_DIR, "reference_to_video")
        os.makedirs(save_dir, exist_ok=True)
        current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        video_out_file = f"{seed}_{current_time}.mp4"
        output_path = os.path.join(save_dir, video_out_file)

        gen_logger.add(f"💾 保存视频到: {output_path}")
        yield (None, "💾 正在保存视频...", "", "", gen_logger.get_all(), 90)

        imageio.mimwrite(output_path, final_images, fps=24, quality=8,
                        output_params=["-loglevel", "error"])

        elapsed = time.time() - start_time
        gen_logger.add(f"✅ 生成完成！耗时: {format_time(elapsed)}")

        # 记录历史
        history_mgr.add("reference_to_video", output_path, prompt,
                       f"guidance={guidance_scale},steps={num_inference_steps}", seed, elapsed)

        yield (output_path, f"✅ 生成成功！耗时 {format_time(elapsed)}",
               f"{elapsed:.1f}秒", output_path, gen_logger.get_all(), 100)

    except Exception as e:
        elapsed = time.time() - start_time
        error_msg = f"❌ 生成失败: {str(e)}"
        gen_logger.add(error_msg)
        gen_logger.add(traceback.format_exc())
        yield (None, error_msg, f"{elapsed:.1f}秒", "", gen_logger.get_all(), 0)
    finally:
        gen_logger.stop_capture()


def run_single_shot_extension(
    input_video, prompt, duration, resolution, seed,
    use_offload, use_low_vram, gpu_id, model_id_override,
    # 高级参数
    guidance_scale=1.0,
    shift=8.0,
    num_inference_steps=8,
    negative_prompt="",
):
    """单镜头视频扩展 - 完整参数版本"""
    start_time = time.time()
    gen_logger.start_capture()
    try:
        gen_logger.add(f"🚀 开始任务: 单镜头视频扩展")
        model_id = model_id_override if model_id_override else MODEL_ID_CONFIG["single_shot_extension"]
        gen_logger.add(f"📦 加载模型: {model_id}")
        model_path = download_model(model_id)

        if seed is None or seed == 0:
            seed = random.randint(1, 4294967294)
        random.seed(seed)
        gen_logger.add(f"🎲 随机种子: {seed}")

        device = f"cuda:{gpu_id}"
        gen_logger.add(f"🖥️  使用 GPU: {device} ({torch.cuda.get_device_name(gpu_id)})")
        gen_logger.add(f"⚙️  Offload: {use_offload} | Low VRAM: {use_low_vram}")
        gen_logger.add(f"📊 高级参数: guidance={guidance_scale}, shift={shift}, steps={num_inference_steps}")

        yield (None, "⏳ 正在初始化...", "", "", gen_logger.get_all(), 0)

        if not input_video:
            gen_logger.add("❌ 请提供输入视频！")
            yield (None, "❌ 请提供输入视频！", "", "", gen_logger.get_all(), 0)
            return

        input_video = maybe_download(input_video, os.path.join(_PROJECT_ROOT, "input_video"))
        gen_logger.add(f"📹 输入视频: {input_video}")
        gen_logger.add(f"⏱️  扩展时长: {duration}秒")

        gen_logger.add("📦 正在加载 Pipeline...")
        pipe = SingleShotExtensionPipeline(
            model_path=model_path, device=device, use_usp=False,
            offload=use_offload, low_vram=use_low_vram,
        )
        yield (None, "⏳ Pipeline 已加载，开始生成...", "", "", gen_logger.get_all(), 15)

        gen_logger.add("⚙️  正在生成视频...")
        yield (None, "⏳ 正在生成视频...", "", "", gen_logger.get_all(), 20)

        # 调用底层 __call__ 以暴露完整参数
        from skyreels_v3.utils.util import get_video_info
        from skyreels_v3.pipelines.single_shot_extension_pipeline import split_m_n

        num_condition_frames = 25
        factor_num_frames = 6
        prefix_video, raw_video, height, width = get_video_info(
            input_video, num_condition_frames, resolution
        )

        generatetime_list = split_m_n(duration, 5)
        output_video_frames = []

        prefix_video = prefix_video.to(device)
        padding_frames = 0

        for i, gen_time in enumerate(generatetime_list):
            latent_num_frames = factor_num_frames * gen_time
            prefix_video = pipe.vae.encode(prefix_video)
            prefix_shape = prefix_video.shape[2]
            rest_frames = (latent_num_frames + prefix_shape) % 8
            if rest_frames > padding_frames:
                padding_frames = padding_frames + (8 - rest_frames)
                latent_num_frames = latent_num_frames - rest_frames + 8
            else:
                padding_frames = padding_frames - rest_frames
                latent_num_frames = latent_num_frames - rest_frames

            gen_logger.add(f"📊 分段 {i+1}/{len(generatetime_list)}, 隐变量帧数: {latent_num_frames}")

            kwargs = {"latent_num_frames": latent_num_frames, "condition": prefix_video}
            video_frames = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt if negative_prompt else "",
                width=width, height=height,
                num_frames=latent_num_frames,
                num_inference_steps=int(num_inference_steps),
                guidance_scale=float(guidance_scale),
                shift=float(shift),
                generator=torch.Generator(device=device).manual_seed(seed),
                block_offload=use_low_vram,
                **kwargs,
            )[0]

            output_video_frames.append(video_frames[num_condition_frames:])
            prefix_video = torch.tensor(video_frames[-num_condition_frames:]).unsqueeze(0)
            prefix_video = prefix_video.permute(0, 4, 1, 2, 3).float()
            prefix_video = prefix_video / (255.0 / 2.0) - 1.0
            prefix_video = prefix_video.to(device)

        video_frames = np.concatenate(output_video_frames, axis=0)

        # 保存视频
        save_dir = os.path.join(RESULT_DIR, "single_shot_extension")
        os.makedirs(save_dir, exist_ok=True)
        current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        video_out_file = f"{seed}_{current_time}.mp4"
        output_path = os.path.join(save_dir, video_out_file)

        gen_logger.add(f"💾 保存视频到: {output_path}")
        yield (None, "💾 正在保存视频...", "", "", gen_logger.get_all(), 90)

        imageio.mimwrite(output_path, video_frames, fps=24, quality=8,
                        output_params=["-loglevel", "error"])

        elapsed = time.time() - start_time
        gen_logger.add(f"✅ 生成完成！耗时: {format_time(elapsed)}")

        history_mgr.add("single_shot_extension", output_path, prompt,
                       f"guidance={guidance_scale},shift={shift}", seed, elapsed)

        yield (output_path, f"✅ 生成成功！耗时 {format_time(elapsed)}",
               f"{elapsed:.1f}秒", output_path, gen_logger.get_all(), 100)

    except Exception as e:
        elapsed = time.time() - start_time
        error_msg = f"❌ 生成失败: {str(e)}"
        gen_logger.add(error_msg)
        gen_logger.add(traceback.format_exc())
        yield (None, error_msg, f"{elapsed:.1f}秒", "", gen_logger.get_all(), 0)
    finally:
        gen_logger.stop_capture()


def run_shot_switching_extension(
    input_video, prompt, duration, resolution, seed,
    use_offload, use_low_vram, gpu_id, model_id_override,
    # 高级参数
    guidance_scale=1.0,
    shift=8.0,
    num_inference_steps=8,
    negative_prompt="",
):
    """镜头切换扩展 - 完整参数版本"""
    start_time = time.time()
    gen_logger.start_capture()
    try:
        gen_logger.add(f"🚀 开始任务: 镜头切换扩展")
        model_id = model_id_override if model_id_override else MODEL_ID_CONFIG["shot_switching_extension"]
        gen_logger.add(f"📦 加载模型: {model_id}")
        model_path = download_model(model_id)

        if seed is None or seed == 0:
            seed = random.randint(1, 4294967294)
        random.seed(seed)
        gen_logger.add(f"🎲 随机种子: {seed}")

        device = f"cuda:{gpu_id}"
        gen_logger.add(f"🖥️  使用 GPU: {device} ({torch.cuda.get_device_name(gpu_id)})")
        gen_logger.add(f"⚙️  Offload: {use_offload} | Low VRAM: {use_low_vram}")
        gen_logger.add(f"📊 高级参数: guidance={guidance_scale}, shift={shift}, steps={num_inference_steps}")

        yield (None, "⏳ 正在初始化...", "", "", gen_logger.get_all(), 0)

        if not input_video:
            gen_logger.add("❌ 请提供输入视频！")
            yield (None, "❌ 请提供输入视频！", "", "", gen_logger.get_all(), 0)
            return

        input_video = maybe_download(input_video, os.path.join(_PROJECT_ROOT, "input_video"))
        gen_logger.add(f"📹 输入视频: {input_video}")

        gen_logger.add("📦 正在加载 Pipeline...")
        pipe = ShotSwitchingExtensionPipeline(
            model_path=model_path, device=device, use_usp=False,
            offload=use_offload, low_vram=use_low_vram,
        )
        yield (None, "⏳ Pipeline 已加载，开始生成...", "", "", gen_logger.get_all(), 15)

        gen_logger.add("⚙️  正在生成视频...")
        yield (None, "⏳ 正在生成视频...", "", "", gen_logger.get_all(), 20)

        # 调用底层 __call__ 以暴露完整参数
        from skyreels_v3.config import SHOT_NUM_CONDITION_FRAMES_MAP
        from skyreels_v3.utils.util import get_video_info

        assert duration in SHOT_NUM_CONDITION_FRAMES_MAP, f"Duration {duration} not supported"
        num_condition_frames = SHOT_NUM_CONDITION_FRAMES_MAP[duration]
        frames_num = duration * 24 + 1
        prefix_video, raw_video, height, width = get_video_info(
            input_video, num_condition_frames, resolution
        )
        prefix_video = prefix_video.to(device)
        prefix_video = pipe.vae.encode(prefix_video)

        video_frames = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt if negative_prompt else "",
            width=width, height=height,
            num_frames=frames_num,
            num_inference_steps=int(num_inference_steps),
            guidance_scale=float(guidance_scale),
            shift=float(shift),
            generator=torch.Generator(device=device).manual_seed(seed),
            prefix_video=prefix_video,
            block_offload=use_low_vram,
        )[0]

        # 保存视频
        save_dir = os.path.join(RESULT_DIR, "shot_switching_extension")
        os.makedirs(save_dir, exist_ok=True)
        current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        video_out_file = f"{seed}_{current_time}.mp4"
        output_path = os.path.join(save_dir, video_out_file)

        gen_logger.add(f"💾 保存视频到: {output_path}")
        yield (None, "💾 正在保存视频...", "", "", gen_logger.get_all(), 90)

        imageio.mimwrite(output_path, video_frames, fps=24, quality=8,
                        output_params=["-loglevel", "error"])

        elapsed = time.time() - start_time
        gen_logger.add(f"✅ 生成完成！耗时: {format_time(elapsed)}")

        history_mgr.add("shot_switching_extension", output_path, prompt,
                       f"guidance={guidance_scale},shift={shift}", seed, elapsed)

        yield (output_path, f"✅ 生成成功！耗时 {format_time(elapsed)}",
               f"{elapsed:.1f}秒", output_path, gen_logger.get_all(), 100)

    except Exception as e:
        elapsed = time.time() - start_time
        error_msg = f"❌ 生成失败: {str(e)}"
        gen_logger.add(error_msg)
        gen_logger.add(traceback.format_exc())
        yield (None, error_msg, f"{elapsed:.1f}秒", "", gen_logger.get_all(), 0)
    finally:
        gen_logger.stop_capture()



# ============================================================
# 多角色数字人 - 解锁版 Pipeline
# ============================================================

class MultiCharacterTalkingAvatarPipeline:
    """
    多角色数字人说话视频 Pipeline
    基于 TalkingAvatarPipeline，移除了单人限制，支持多人对话
    """

    @staticmethod
    def _resize_and_centercrop(cond_image, target_size):
        """Resize image or tensor to the target size without padding."""
        if isinstance(cond_image, torch.Tensor):
            _, orig_h, orig_w = cond_image.shape
        else:
            orig_h, orig_w = cond_image.height, cond_image.width
        target_h, target_w = target_size
        scale_h = target_h / orig_h
        scale_w = target_w / orig_w
        scale = max(scale_h, scale_w)
        final_h = math.ceil(scale * orig_h)
        final_w = math.ceil(scale * orig_w)
        if isinstance(cond_image, torch.Tensor):
            if len(cond_image.shape) == 3:
                cond_image = cond_image[None]
            resized_tensor = nn.functional.interpolate(
                cond_image, size=(final_h, final_w), mode="nearest"
            ).contiguous()
            cropped_tensor = F.functional.center_crop(resized_tensor, target_size)
            cropped_tensor = cropped_tensor.squeeze(0)
        else:
            resized_image = cond_image.resize((final_w, final_h), resample=Image.BILINEAR)
            resized_image = np.array(resized_image)
            resized_tensor = torch.from_numpy(resized_image)[None, ...].permute(0, 3, 1, 2).contiguous()
            cropped_tensor = F.functional.center_crop(resized_tensor, target_size)
            cropped_tensor = cropped_tensor[:, :, None, :, :]
        return cropped_tensor

    @staticmethod
    def _timestep_transform(t, shift=5.0, num_timesteps=1000):
        t = t / num_timesteps
        new_t = shift * t / (1 + (shift - 1) * t)
        new_t = new_t * num_timesteps
        return new_t

    def __init__(self, base_pipeline, max_humans=4):
        """包装基础 Pipeline，解锁多角色支持"""
        self.base = base_pipeline
        self.max_humans = max_humans

    def generate_multi(
        self,
        portrait_images,    # list of image paths
        audio_files,        # list of audio paths
        prompt,
        size_bucket="720P",
        motion_frame=5,
        drop_frame=12,
        frame_num=81,
        shift=11.0,
        sampling_steps=4,
        text_guide_scale=1.0,
        audio_guide_scale=1.0,
        n_prompt="",
        connection_prompt="a person is talking",
        seed=-1,
        max_frames_num=5000,
        progress=True,
        bbox_list=None,     # Optional: list of bbox dicts for each person
    ):
        """
        多角色数字人生成
        portrait_images: [img1_path, img2_path, ...]
        audio_files: [audio1_path, audio2_path, ...]
        bbox_list: Optional list of {"x1":..., "y1":..., "x2":..., "y2":...} for each person
        """
        base = self.base
        device = base.device
        HUMAN_NUMBER = len(portrait_images)

        assert HUMAN_NUMBER >= 1, "至少需要 1 个人物"
        assert HUMAN_NUMBER <= self.max_humans, f"最多支持 {self.max_humans} 个人物"

        gen_logger.add(f"👥 多角色模式: {HUMAN_NUMBER} 个人物")

        # 使用第一个人物的肖像作为条件图像
        cond_image = Image.open(portrait_images[0]).convert("RGB")

        # 决定分辨率 bucket
        if size_bucket == "480P":
            from skyreels_v3.utils.avatar_util import ASPECT_RATIO_627 as bucket_config
        elif size_bucket == "720P":
            from skyreels_v3.utils.avatar_util import ASPECT_RATIO_960 as bucket_config
        else:
            # 540P 映射为 480P
            from skyreels_v3.utils.avatar_util import ASPECT_RATIO_627 as bucket_config
            gen_logger.add("⚠️  540P 自动映射为 480P")

        src_h, src_w = cond_image.height, cond_image.width
        ratio = src_h / src_w
        closest_bucket = sorted(
            list(bucket_config.keys()), key=lambda x: abs(float(x) - ratio)
        )[0]
        target_h, target_w = bucket_config[closest_bucket][0]
        cond_image = self._resize_and_centercrop(cond_image, (target_h, target_w))
        cond_image = cond_image / 255
        cond_image = (cond_image - 0.5) * 2
        cond_image = cond_image.to(device)
        original_color_reference = cond_image.clone()

        # 构建音频输入数据
        audio_input = {}
        for i, af in enumerate(audio_files):
            audio_input[f"person{i+1}"] = af

        input_data = {
            "prompt": prompt,
            "cond_image": portrait_images[0],
            "cond_audio": audio_input,
            "max_frames_num": max_frames_num,
        }

        if bbox_list:
            input_data["bbox"] = bbox_list

        # 音频预处理
        gen_logger.add("🔊 预处理音频...")
        model_path = base.config.get("model_path", "")
        # 从 base 获取模型路径
        import inspect
        model_path_attr = getattr(base, "_model_path", None)
        if model_path_attr is None:
            # 尝试从初始化参数获取
            model_path_attr = MODEL_ID_CONFIG["talking_avatar"]

        input_data, _ext_info = preprocess_audio(
            model_path_attr, input_data, os.path.join(_PROJECT_ROOT, "processed_audio")
        )

        # 读取音频嵌入
        audio_embedding_path_1 = input_data["cond_audio"]["person1"]
        full_audio_embs = []
        audio_embedding_paths = []
        for human_idx in range(HUMAN_NUMBER):
            key = f"person{human_idx+1}"
            if key in input_data["cond_audio"]:
                path = input_data["cond_audio"][key]
                audio_embedding_paths.append(path)
            else:
                audio_embedding_paths.append(None)

        for human_idx in range(HUMAN_NUMBER):
            audio_embedding_path = audio_embedding_paths[human_idx]
            if not audio_embedding_path or not os.path.exists(audio_embedding_path):
                gen_logger.add(f"⚠️  人物 {human_idx+1} 的音频嵌入不存在")
                continue
            full_audio_emb = torch.load(audio_embedding_path)
            if torch.isnan(full_audio_emb).any():
                gen_logger.add(f"⚠️  人物 {human_idx+1} 的音频嵌入包含 NaN")
                continue
            full_audio_embs.append(full_audio_emb)

        assert len(full_audio_embs) == HUMAN_NUMBER, \
            f"音频嵌入数量不匹配: 期望 {HUMAN_NUMBER}, 得到 {len(full_audio_embs)}"

        # 文本编码
        if n_prompt == "":
            n_prompt = base.config.sample_neg_prompt

        if base.offload:
            base.text_encoder.to(device)
        context, context_null, connection_embedding = base.text_encoder.encode(
            [prompt, n_prompt, connection_prompt],
        )
        if base.offload:
            base.text_encoder.to("cpu")
            torch.cuda.empty_cache()

        # 准备参数
        indices = (torch.arange(2 * 2 + 1) - 2) * 1
        clip_length = frame_num
        is_first_clip = True
        arrive_last_frame = False
        cur_motion_frames_num = 1
        audio_start_idx = 0
        audio_end_idx = audio_start_idx + clip_length
        gen_video_list = []

        is_clip = False
        window_size = frame_num
        overlap = motion_frame + drop_frame
        video_length_real = min(max_frames_num, len(full_audio_embs[0]))
        if video_length_real < window_size:
            is_clip = True
            video_length = window_size
        else:
            remainder = (video_length_real - window_size) % (window_size - overlap)
            if remainder != 0:
                video_length = video_length_real + (window_size - overlap) - remainder
                add_audio_emb = torch.flip(
                    full_audio_embs[0][-1 * (video_length - video_length_real):],
                    dims=[0],
                )
                full_audio_embs[0] = torch.cat([full_audio_embs[0], add_audio_emb], dim=0)
            else:
                video_length = video_length_real

        gen_logger.add(f"📊 视频长度: 实际={video_length_real}, 计算={video_length}")

        # 随机种子
        seed = seed if seed >= 0 else random.randint(0, 99999999)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cudnn.deterministic = True

        # 音频嵌入窗口
        audio_embs = []
        for human_idx in range(HUMAN_NUMBER):
            center_indices = torch.arange(audio_start_idx, audio_end_idx, 1).unsqueeze(1) + indices.unsqueeze(0)
            center_indices = torch.clamp(center_indices, min=0, max=full_audio_embs[human_idx].shape[0] - 1).cpu()
            audio_emb = full_audio_embs[human_idx][center_indices][None, ...].to(device)
            audio_embs.append(audio_emb)
        audio_embs = torch.concat(audio_embs, dim=0).to(base.param_dtype)

        h, w = cond_image.shape[-2], cond_image.shape[-1]
        lat_h, lat_w = h // base.vae_stride[1], w // base.vae_stride[2]
        max_seq_len = (
            ((frame_num - 1) // base.vae_stride[0] + 1) * lat_h * lat_w
            // (base.patch_size[1] * base.patch_size[2])
        )
        max_seq_len = int(math.ceil(max_seq_len / base.sp_size)) * base.sp_size

        noise = torch.randn(
            16, (frame_num - 1) // 4 + 1, lat_h, lat_w,
            dtype=torch.float32, device=device,
        )

        # 构建 mask
        msk = torch.ones(1, frame_num, lat_h, lat_w, device=device)
        msk[:, cur_motion_frames_num:] = 0
        msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
        msk = msk.view(1, msk.shape[1] // 4, 4, lat_h, lat_w)
        msk = msk.transpose(1, 2).to(base.param_dtype)

        with torch.no_grad():
            if base.offload:
                base.clip.model.to(device)
            clip_context = base.clip.visual(cond_image[:, :, :1, :, :]).to(base.param_dtype)
            if base.offload:
                base.clip.model.to("cpu")
                torch.cuda.empty_cache()

            video_frames = torch.zeros(1, cond_image.shape[1], frame_num - cond_image.shape[2], target_h, target_w).to(device)
            padding_frames_pixels_values = torch.concat([cond_image, video_frames], dim=2)
            y = base.vae.encode(padding_frames_pixels_values).to(base.param_dtype)
            cur_motion_frames_latent_num = int(1 + (cur_motion_frames_num - 1) // 4)
            latent_motion_frames = y[:, :, :cur_motion_frames_latent_num][0]
            y = torch.concat([msk, y], dim=1)
            del video_frames, padding_frames_pixels_values

        # === 多角色 Mask 构建 (核心解锁点) ===
        human_masks = []
        if HUMAN_NUMBER == 1:
            # 单人模式: 全图 mask
            for _ in range(HUMAN_NUMBER):
                human_masks.append(torch.ones([src_h, src_w]))
            human_masks.append(torch.ones([src_h, src_w]))  # background
        else:
            # 多人模式: 根据 bbox 或均分构建 mask
            if bbox_list and len(bbox_list) >= HUMAN_NUMBER:
                for hi in range(HUMAN_NUMBER):
                    mask = torch.zeros([src_h, src_w])
                    bbox = bbox_list[hi]
                    x1, y1, x2, y2 = int(bbox.get("x1", 0)), int(bbox.get("y1", 0)), \
                                     int(bbox.get("x2", src_w)), int(bbox.get("y2", src_h))
                    mask[y1:y2, x1:x2] = 1.0
                    human_masks.append(mask)
                gen_logger.add(f"📐 使用自定义 BBox 构建人物 Mask")
            else:
                # 无 bbox: 全图 mask (模型会基于音频自动区分)
                for _ in range(HUMAN_NUMBER):
                    human_masks.append(torch.ones([src_h, src_w]))
                gen_logger.add("⚠️  未提供 BBox，使用全图 Mask（模型基于音频自动区分角色）")
            human_masks.append(torch.ones([src_h, src_w]))  # background

        ref_target_masks = torch.stack(human_masks, dim=0).to(device)
        ref_target_masks = self._resize_and_centercrop(ref_target_masks, (target_h, target_w))
        _, _, _, lat_h, lat_w = y.shape
        ref_target_masks = F.interpolate(
            ref_target_masks.unsqueeze(0), size=(lat_h, lat_w), mode="nearest"
        ).squeeze()
        ref_target_masks = ref_target_masks > 0
        ref_target_masks = ref_target_masks.float().to(device)

        from contextlib import contextmanager
        @contextmanager
        def noop_no_sync():
            yield
        no_sync = getattr(base.model, "no_sync", noop_no_sync)

        # 时间步准备
        timesteps = list(np.linspace(base.num_train_timesteps, 1, sampling_steps, dtype=np.float32))
        timesteps.append(0.0)
        timesteps = [torch.tensor([t], device=device) for t in timesteps]
        if base.use_timestep_transform:
            timesteps = [self._timestep_transform(t, shift=shift, num_timesteps=base.num_train_timesteps) for t in timesteps]

        latent = noise

        # 条件配置
        arg_c = {
            "context": [context], "clip_fea": clip_context, "seq_len": max_seq_len,
            "y": y, "audio": audio_embs, "ref_target_masks": ref_target_masks,
            "block_offload": base.low_vram,
        }
        arg_null_text = {
            "context": [context_null], "clip_fea": clip_fea if 'clip_fea' in dir() else clip_context,
            "seq_len": max_seq_len, "y": y, "audio": audio_embs,
            "ref_target_masks": ref_target_masks, "block_offload": base.low_vram,
        }
        arg_null_audio = {
            "context": [context], "clip_fea": clip_context, "seq_len": max_seq_len,
            "y": y, "audio": torch.zeros_like(audio_embs)[-1:],
            "ref_target_masks": ref_target_masks, "block_offload": base.low_vram,
        }
        arg_null = {
            "context": [context_null], "clip_fea": clip_context, "seq_len": max_seq_len,
            "y": y, "audio": torch.zeros_like(audio_embs)[-1:],
            "ref_target_masks": ref_target_masks, "block_offload": base.low_vram,
        }

        if base.offload and not base.low_vram:
            base.model.to(device)

        progress_wrap = partial(_orig_tqdm, total=len(timesteps) - 1) if progress else (lambda x: x)

        gen_logger.add("⚙️  正在生成数字人视频...")

        for i in progress_wrap(range(len(timesteps) - 1)):
            timestep = timesteps[i]
            latent_model_input = [latent.to(device)]
            noise_pred_drop_text = noise_pred_uncond = noise_pred_drop_audio = None

            noise_pred_cond = base.model(latent_model_input, t=timestep, **arg_c)[0]

            if text_guide_scale > 1.0 and audio_guide_scale > 1.0:
                noise_pred_drop_text = base.model(latent_model_input, t=timestep, **arg_null_text)[0]
                noise_pred_uncond = base.model(latent_model_input, t=timestep, **arg_null)[0]
            elif text_guide_scale > 1.0:
                noise_pred_drop_text = base.model(latent_model_input, t=timestep, **arg_null_text)[0]
            elif audio_guide_scale > 1.0:
                noise_pred_drop_audio = base.model(latent_model_input, t=timestep, **arg_null_audio)[0]

            if text_guide_scale > 1.0 and audio_guide_scale > 1.0:
                noise_pred = (noise_pred_uncond
                    + text_guide_scale * (noise_pred_cond - noise_pred_drop_text)
                    + audio_guide_scale * (noise_pred_drop_text - noise_pred_uncond))
            elif text_guide_scale > 1.0:
                noise_pred = noise_pred_drop_text + text_guide_scale * (noise_pred_cond - noise_pred_drop_text)
            elif audio_guide_scale > 1.0:
                noise_pred = noise_pred_drop_audio + audio_guide_scale * (noise_pred_cond - noise_pred_drop_audio)
            else:
                noise_pred = noise_pred_cond
            noise_pred = -noise_pred

            dt = (timesteps[i] - timesteps[i + 1]) / base.num_train_timesteps
            latent = latent + noise_pred * dt[:, None, None, None]
            x0 = [latent.to(device)]
            del latent_model_input, timestep

        if base.offload and not base.low_vram:
            base.model.to("cpu")
            torch.cuda.empty_cache()

        videos = base.vae.decode(x0[0])
        torch.cuda.empty_cache()

        # 后处理
        from skyreels_v3.utils.avatar_util import match_and_blend_colors, process_video_samples
        generated_ref_videos = videos
        generated_ref_videos = match_and_blend_colors(generated_ref_videos, original_color_reference, 1.0)
        processed_generated_ref_videos = process_video_samples(generated_ref_videos)
        generated_ref_videos = generated_ref_videos.cpu()
        del videos

        if not is_clip:
            audio_length = min(max_frames_num, len(full_audio_embs[0]))
            if audio_length <= frame_num:
                generate_idx = [0, audio_length - 1]
            else:
                generate_idx = [0]
                current_idx = frame_num - 1
                segment_interval = frame_num - motion_frame - drop_frame
                while current_idx < audio_length - 1:
                    generate_idx.append(current_idx)
                    current_idx += segment_interval
                if generate_idx[-1] != audio_length - 1:
                    generate_idx.append(audio_length - 1)
            generate_idx = np.array(generate_idx, dtype=np.int16)
            original_max = generate_idx[-1]
            original_min = generate_idx[0]
            if original_max > original_min:
                generate_idx_float = (
                    (generate_idx.astype(np.float64) - original_min) * (frame_num - 1) / (original_max - original_min)
                )
                generate_idx = np.clip(np.round(generate_idx_float), 0, frame_num - 1).astype(np.int32)
            generate_idx = generate_idx[1:]
            generated_ref_videos_final = generated_ref_videos[:, :, generate_idx]

            tmp_indx = 0
            while True:
                if audio_end_idx == video_length:
                    arrive_last_frame = True

                audio_embs = []
                for human_idx in range(HUMAN_NUMBER):
                    center_indices = torch.arange(audio_start_idx, audio_end_idx, 1).unsqueeze(1) + indices.unsqueeze(0)
                    center_indices = torch.clamp(
                        center_indices, min=0, max=full_audio_embs[human_idx].shape[0] - 1
                    ).cpu()
                    audio_emb = full_audio_embs[human_idx][center_indices][None, ...].to(device)
                    audio_embs.append(audio_emb)
                audio_embs = torch.concat(audio_embs, dim=0).to(base.param_dtype)

                h, w = cond_image.shape[-2], cond_image.shape[-1]
                lat_h, lat_w = h // base.vae_stride[1], w // base.vae_stride[2]
                max_seq_len = (
                    ((frame_num - 1) // base.vae_stride[0] + 1) * lat_h * lat_w
                    // (base.patch_size[1] * base.patch_size[2])
                )
                max_seq_len = int(math.ceil(max_seq_len / base.sp_size)) * base.sp_size

                noise = torch.randn(16, (frame_num - 1) // 4 + 1, lat_h, lat_w,
                                   dtype=torch.float32, device=device)

                tmp_indx = min(tmp_indx, generated_ref_videos_final.shape[2] - 1)
                pseudo_frames = generated_ref_videos_final[:, :, tmp_indx:tmp_indx + 1].repeat(1, 1, 5, 1, 1).to(device)
                tmp_indx += 1

                msk = torch.ones(1, frame_num, lat_h, lat_w, device=device)
                msk[:, cur_motion_frames_num:-pseudo_frames.shape[2]] = 0
                msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
                msk = msk.view(1, msk.shape[1] // 4, 4, lat_h, lat_w)
                msk = msk.transpose(1, 2).to(base.param_dtype)

                with torch.no_grad():
                    if base.offload:
                        base.clip.model.to(device)
                    clip_context = base.clip.visual(cond_image[:, :, :1, :, :]).to(base.param_dtype)
                    if base.offload:
                        base.clip.model.to("cpu")
                        torch.cuda.empty_cache()

                    video_frames = torch.zeros(
                        1, cond_image.shape[1],
                        frame_num - cond_image.shape[2] - pseudo_frames.shape[2],
                        target_h, target_w
                    ).to(device)
                    padding_frames_pixels_values = torch.concat([cond_image, video_frames, pseudo_frames], dim=2)
                    y = base.vae.encode(padding_frames_pixels_values).to(base.param_dtype)
                    cur_motion_frames_latent_num = int(1 + (cur_motion_frames_num - 1) // 4)
                    latent_motion_frames = y[:, :, :cur_motion_frames_latent_num][0]
                    y = torch.concat([msk, y], dim=1)
                    del video_frames, padding_frames_pixels_values

                # 多人 mask
                human_masks = []
                if HUMAN_NUMBER == 1:
                    for _ in range(HUMAN_NUMBER):
                        human_masks.append(torch.ones([src_h, src_w]))
                    human_masks.append(torch.ones([src_h, src_w]))
                else:
                    if bbox_list and len(bbox_list) >= HUMAN_NUMBER:
                        for hi in range(HUMAN_NUMBER):
                            mask = torch.zeros([src_h, src_w])
                            bbox = bbox_list[hi]
                            x1, y1, x2, y2 = int(bbox.get("x1", 0)), int(bbox.get("y1", 0)), \
                                             int(bbox.get("x2", src_w)), int(bbox.get("y2", src_h))
                            mask[y1:y2, x1:x2] = 1.0
                            human_masks.append(mask)
                    else:
                        for _ in range(HUMAN_NUMBER):
                            human_masks.append(torch.ones([src_h, src_w]))
                    human_masks.append(torch.ones([src_h, src_w]))

                ref_target_masks = torch.stack(human_masks, dim=0).to(device)
                ref_target_masks = self._resize_and_centercrop(ref_target_masks, (target_h, target_w))
                _, _, _, lat_h, lat_w = y.shape
                ref_target_masks = F.interpolate(
                    ref_target_masks.unsqueeze(0), size=(lat_h, lat_w), mode="nearest"
                ).squeeze()
                ref_target_masks = ref_target_masks > 0
                ref_target_masks = ref_target_masks.float().to(device)

                with torch.no_grad(), no_sync():
                    timesteps = list(np.linspace(base.num_train_timesteps, 1, sampling_steps, dtype=np.float32))
                    timesteps.append(0.0)
                    timesteps = [torch.tensor([t], device=device) for t in timesteps]
                    if base.use_timestep_transform:
                        timesteps = [
                            self._timestep_transform(t, shift=shift, num_timesteps=base.num_train_timesteps)
                            for t in timesteps
                        ]
                    latent = noise

                    arg_c = {
                        "context": [connection_embedding], "clip_fea": clip_context,
                        "seq_len": max_seq_len, "y": y, "audio": audio_embs,
                        "ref_target_masks": ref_target_masks, "block_offload": base.low_vram,
                    }
                    arg_null_text = {
                        "context": [context_null], "clip_fea": clip_context,
                        "seq_len": max_seq_len, "y": y, "audio": audio_embs,
                        "ref_target_masks": ref_target_masks, "block_offload": base.low_vram,
                    }
                    arg_null_audio = {
                        "context": [connection_embedding], "clip_fea": clip_context,
                        "seq_len": max_seq_len, "y": y,
                        "audio": torch.zeros_like(audio_embs)[-1:],
                        "ref_target_masks": ref_target_masks, "block_offload": base.low_vram,
                    }
                    arg_null = {
                        "context": [context_null], "clip_fea": clip_context,
                        "seq_len": max_seq_len, "y": y,
                        "audio": torch.zeros_like(audio_embs)[-1:],
                        "ref_target_masks": ref_target_masks, "block_offload": base.low_vram,
                    }

                    if base.offload and not base.low_vram:
                        base.model.to(device)

                    for i in progress_wrap(range(len(timesteps) - 1)):
                        timestep = timesteps[i]
                        latent_model_input = [latent.to(device)]
                        noise_pred_drop_text = noise_pred_uncond = noise_pred_drop_audio = None

                        noise_pred_cond = base.model(latent_model_input, t=timestep, **arg_c)[0]

                        if text_guide_scale > 1.0 and audio_guide_scale > 1.0:
                            noise_pred_drop_text = base.model(latent_model_input, t=timestep, **arg_null_text)[0]
                            noise_pred_uncond = base.model(latent_model_input, t=timestep, **arg_null)[0]
                        elif text_guide_scale > 1.0:
                            noise_pred_drop_text = base.model(latent_model_input, t=timestep, **arg_null_text)[0]
                        elif audio_guide_scale > 1.0:
                            noise_pred_drop_audio = base.model(latent_model_input, t=timestep, **arg_null_audio)[0]

                        if text_guide_scale > 1.0 and audio_guide_scale > 1.0:
                            noise_pred = (noise_pred_uncond
                                + text_guide_scale * (noise_pred_cond - noise_pred_drop_text)
                                + audio_guide_scale * (noise_pred_drop_text - noise_pred_uncond))
                        elif text_guide_scale > 1.0:
                            noise_pred = noise_pred_drop_text + text_guide_scale * (noise_pred_cond - noise_pred_drop_text)
                        elif audio_guide_scale > 1.0:
                            noise_pred = noise_pred_drop_audio + audio_guide_scale * (noise_pred_cond - noise_pred_drop_audio)
                        else:
                            noise_pred = noise_pred_cond
                        noise_pred = -noise_pred

                        dt = (timesteps[i] - timesteps[i + 1]) / base.num_train_timesteps
                        latent = latent + noise_pred * dt[:, None, None, None]

                        if not is_first_clip:
                            latent_motion_frames = latent_motion_frames.to(latent.dtype).to(device)
                            motion_add_noise = torch.randn_like(latent_motion_frames).contiguous()
                            add_latent = base.add_noise(latent_motion_frames, motion_add_noise, timesteps[0])
                            _, T_m, _, _ = add_latent.shape
                            latent[:, :T_m] = add_latent

                        x0 = [latent.to(device)]
                        del latent_model_input, timestep

                    if base.offload and not base.low_vram:
                        base.model.to("cpu")
                        torch.cuda.empty_cache()

                    videos = base.vae.decode(x0[0])
                    torch.cuda.empty_cache()

                if not arrive_last_frame:
                    videos = videos[:, :, :-drop_frame]
                videos = match_and_blend_colors(videos, original_color_reference, 1.0)
                processed_videos = process_video_samples(videos)
                videos = videos.cpu()

                if not is_first_clip:
                    gen_video_list.append(processed_videos[:, :, cur_motion_frames_num:])
                else:
                    gen_video_list.append(processed_videos)

                if arrive_last_frame:
                    break

                cur_motion_frames_num = motion_frame
                cond_image = videos[:, :, -cur_motion_frames_num:].to(torch.float32).to(device)
                audio_start_idx += frame_num - cur_motion_frames_num - drop_frame
                audio_end_idx = audio_start_idx + clip_length
                is_first_clip = False

                if max_frames_num <= frame_num:
                    break

        if is_clip:
            gen_video_list.append(processed_generated_ref_videos)

        gen_video_samples = torch.cat(gen_video_list, dim=2)[:, :, :int(max_frames_num)]
        gen_video_samples = gen_video_samples[:, :, :video_length_real]
        gen_video_samples = gen_video_samples[0].permute(1, 2, 3, 0).contiguous().cpu().numpy()

        return gen_video_samples, input_data


def run_talking_avatar(
    # 基础参数
    portrait_images,    # 单人: str, 多人: list
    audio_files,        # 单人: str, 多人: list
    prompt, duration, resolution, seed,
    use_offload, use_low_vram, gpu_id, model_id_override,
    # 数字人专属参数
    sampling_steps=4,
    text_guide_scale=1.0,
    audio_guide_scale=1.0,
    output_fps=25,
    negative_prompt="",
    # 高级参数 (新暴露)
    shift=11.0,
    motion_frame=5,
    drop_frame=12,
    frame_num=81,
    connection_prompt="a person is talking",
    max_frames_num=5000,
    # 多角色参数
    num_characters=1,
    bbox_list=None,
):
    """数字人说话视频 - 完整参数 + 多角色解锁版"""
    start_time = time.time()
    gen_logger.start_capture()
    try:
        gen_logger.add(f"🚀 开始任务: 数字人说话视频")
        model_id = model_id_override if model_id_override else MODEL_ID_CONFIG["talking_avatar"]
        gen_logger.add(f"📦 加载模型: {model_id}")
        model_path = download_model(model_id)

        if seed is None or seed == 0:
            seed = random.randint(1, 4294967294)
        random.seed(seed)
        gen_logger.add(f"🎲 随机种子: {seed}")

        device = f"cuda:{gpu_id}"
        gen_logger.add(f"🖥️  使用 GPU: {device} ({torch.cuda.get_device_name(gpu_id)})")
        gen_logger.add(f"💾 GPU 显存: {torch.cuda.get_device_properties(gpu_id).total_memory / 1024**3:.1f}GB")
        gen_logger.add(f"⚙️  Offload: {use_offload} | Low VRAM: {use_low_vram}")
        gen_logger.add(f"👥 角色数: {num_characters}")
        gen_logger.add(f"📊 高级参数: steps={sampling_steps}, text_guide={text_guide_scale}, audio_guide={audio_guide_scale}")
        gen_logger.add(f"📊 底层参数: shift={shift}, motion={motion_frame}, drop={drop_frame}, frame={frame_num}, max={max_frames_num}")

        yield (None, "⏳ 正在初始化...", "", "", gen_logger.get_all(), 0)

        # 统一处理单人和多人输入
        if isinstance(portrait_images, str):
            portrait_images = [portrait_images]
        if isinstance(audio_files, str):
            audio_files = [audio_files]

        # 下载文件
        downloaded_portraits = []
        for pi in portrait_images:
            if pi:
                downloaded_portraits.append(maybe_download(pi, os.path.join(_PROJECT_ROOT, "input_image")))
        downloaded_audios = []
        for af in audio_files:
            if af:
                downloaded_audios.append(maybe_download(af, os.path.join(_PROJECT_ROOT, "input_audio")))

        if not downloaded_portraits or not downloaded_audios:
            gen_logger.add("❌ 请提供人物肖像和驱动音频！")
            yield (None, "❌ 请提供人物肖像和驱动音频！", "", "", gen_logger.get_all(), 0)
            return

        actual_num = min(len(downloaded_portraits), len(downloaded_audios))
        gen_logger.add(f"👤 有效角色数: {actual_num}")
        for i in range(actual_num):
            gen_logger.add(f"  人物 {i+1}: 肖像={downloaded_portraits[i]}, 音频={downloaded_audios[i]}")

        # 数字人只支持 480P 和 720P
        avatar_resolution = "480P" if resolution == "540P" else resolution
        if resolution == "540P":
            gen_logger.add("⚠️  数字人不支持 540P，自动切换为 480P")

        gen_logger.add("📦 正在加载 Pipeline...")
        config = WAN_CONFIGS["talking-avatar-19B"]
        base_pipe = TalkingAvatarPipeline(
            config=config, model_path=model_path, device_id=gpu_id,
            rank=0, use_usp=False, offload=use_offload, low_vram=use_low_vram,
        )
        # 存储模型路径供多角色使用
        base_pipe._model_path = model_path

        # 创建多角色包装器
        multi_pipe = MultiCharacterTalkingAvatarPipeline(base_pipe, max_humans=4)

        yield (None, "⏳ Pipeline 已加载，开始生成...", "", "", gen_logger.get_all(), 15)

        # 执行生成
        video_out, input_data = multi_pipe.generate_multi(
            portrait_images=downloaded_portraits,
            audio_files=downloaded_audios,
            prompt=prompt,
            size_bucket=avatar_resolution,
            motion_frame=int(motion_frame),
            drop_frame=int(drop_frame),
            frame_num=int(frame_num),
            shift=float(shift),
            sampling_steps=int(sampling_steps),
            text_guide_scale=float(text_guide_scale),
            audio_guide_scale=float(audio_guide_scale),
            n_prompt=negative_prompt if negative_prompt else "",
            connection_prompt=connection_prompt,
            seed=seed,
            max_frames_num=int(max_frames_num),
            progress=True,
            bbox_list=bbox_list,
        )

        # 保存视频
        save_dir = os.path.join(RESULT_DIR, "talking_avatar")
        os.makedirs(save_dir, exist_ok=True)
        current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        video_out_file = f"{seed}_{current_time}.mp4"
        output_path = os.path.join(save_dir, video_out_file)

        gen_logger.add(f"💾 保存视频到: {output_path}")
        yield (None, "💾 正在保存视频...", "", "", gen_logger.get_all(), 90)

        fps = int(output_fps)
        imageio.mimwrite(output_path, video_out, fps=fps, quality=8,
                        output_params=["-loglevel", "error"])

        # 合并音频
        video_with_audio_path = os.path.join(save_dir, video_out_file.replace(".mp4", "_with_audio.mp4"))
        audio_path = input_data["video_audio"]
        cmd = f'ffmpeg -y -i "{output_path}" -i "{audio_path}" -map 0:v -map 1:a -c:v copy -shortest "{video_with_audio_path}"'
        try:
            subprocess.run(cmd, shell=True, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            final_path = video_with_audio_path
            os.remove(output_path)
            gen_logger.add(f"🎵 已合并音频: {video_with_audio_path}")
        except Exception as e:
            gen_logger.add(f"⚠️  音频合并失败: {e}")
            final_path = output_path

        elapsed = time.time() - start_time
        gen_logger.add(f"✅ 生成完成！耗时: {format_time(elapsed)}")

        history_mgr.add("talking_avatar", final_path, prompt,
                       f"chars={actual_num},steps={sampling_steps},shift={shift}", seed, elapsed)

        yield (final_path, f"✅ 生成成功！耗时 {format_time(elapsed)}",
               f"{elapsed:.1f}秒", final_path, gen_logger.get_all(), 100)

    except Exception as e:
        elapsed = time.time() - start_time
        error_msg = f"❌ 生成失败: {str(e)}"
        gen_logger.add(error_msg)
        gen_logger.add(traceback.format_exc())
        yield (None, error_msg, f"{elapsed:.1f}秒", "", gen_logger.get_all(), 0)
    finally:
        gen_logger.stop_capture()



# ============================================================
# Gradio 界面构建
# ============================================================

custom_css = """
.task-desc {
    background: #f0f7ff;
    padding: 15px;
    border-radius: 8px;
    margin: 10px 0;
    border-left: 4px solid #4A90D9;
}
.header-title {
    text-align: center;
    font-size: 2.5em;
    margin: 20px 0 5px 0;
}
.header-subtitle {
    text-align: center;
    color: #666;
    font-size: 1.1em;
    margin-bottom: 20px;
}
.gpu-info {
    background: #f0fff0;
    padding: 10px;
    border-radius: 8px;
    margin: 10px 0;
    border-left: 4px solid #28a745;
    font-size: 0.9em;
}
.log-box {
    font-family: 'Courier New', monospace !important;
    font-size: 0.85em !important;
    background: #1e1e1e !important;
    color: #d4d4d4 !important;
}
.progress-bar-container {
    background: #f5f5f5;
    border-radius: 8px;
    padding: 10px;
    margin: 10px 0;
}
.history-item {
    border: 1px solid #ddd;
    border-radius: 8px;
    padding: 10px;
    margin: 5px 0;
    cursor: pointer;
    transition: background 0.2s;
}
.history-item:hover {
    background: #f0f7ff;
}
.system-monitor {
    background: #fff8e1;
    padding: 10px;
    border-radius: 8px;
    margin: 10px 0;
    border-left: 4px solid #ff9800;
    font-size: 0.9em;
}
"""


def create_interface():
    """创建增强版 Gradio 界面"""
    available_gpus = get_available_gpus()
    gpu_choices = [f"GPU {g['id']}: {g['name']} ({g['memory']})" for g in available_gpus]
    default_gpu = gpu_choices[0] if gpu_choices else "GPU 0: CUDA Unavailable"

    with gr.Blocks(title="SkyReels-V3 增强版", css=custom_css) as demo:

        # 标题
        gr.Markdown("# 🎬 SkyReels-V3 增强版视频生成平台", elem_classes=["header-title"])
        gr.Markdown("完整参数暴露 | 多角色数字人解锁 | 实时进度 | 生成历史", elem_classes=["header-subtitle"])

        # GPU 信息
        if available_gpus:
            gpu_info_text = " | ".join([f"GPU {g['id']}: {g['name']} ({g['memory']})" for g in available_gpus])
            gr.Markdown(f"💻 **检测到 {len(available_gpus)} 张显卡**: {gpu_info_text}", elem_classes=["gpu-info"])
        else:
            gr.Markdown("⚠️ **未检测到 CUDA 显卡**", elem_classes=["gpu-info"])

        with gr.Row():
            # ===== 左侧：控制面板 =====
            with gr.Column(scale=1):
                gr.Markdown("### ⚙️ 控制面板")

                # 任务类型
                task_type = gr.Radio(
                    choices=["🖼️ 参考图生成视频", "🎬 单镜头视频扩展", "🎥 镜头切换扩展", "🗣️ 数字人说话视频"],
                    value="🖼️ 参考图生成视频", label="🎯 选择任务类型",
                )
                task_desc = gr.Markdown(elem_classes=["task-desc"])

                # GPU 选择
                gr.Markdown("#### 🖥️ 显卡选择")
                gpu_select = gr.Dropdown(
                    choices=gpu_choices if gpu_choices else [default_gpu],
                    value=default_gpu if gpu_choices else None, label="选择运行显卡", interactive=True,
                )

                # 通用参数
                gr.Markdown("#### 📝 通用参数")
                prompt = gr.Textbox(label="文字提示词", lines=3, placeholder="描述你想要的视频内容...")
                with gr.Row():
                    duration = gr.Slider(minimum=2, maximum=30, step=1, value=5, label="⏱️ 视频时长 (秒)")
                    resolution = gr.Dropdown(choices=["720P", "540P", "480P"], value="720P", label="📐 输出分辨率")
                with gr.Row():
                    seed = gr.Number(label="🎲 随机种子", value=42, precision=0)
                    random_seed_btn = gr.Button("🎰 随机种子", variant="secondary")

                # 性能选项
                gr.Markdown("#### 💻 性能选项")
                with gr.Row():
                    use_offload = gr.Checkbox(label="启用模型卸载 (Offload)", value=False)
                    use_low_vram = gr.Checkbox(label="低显存模式 (Low VRAM)", value=False)

                # 任务特定输入
                gr.Markdown("#### 📂 任务输入")

                # 视频扩展输入
                video_input_section = gr.Group(visible=False)
                with video_input_section:
                    gr.Markdown("📹 **视频扩展输入**")
                    input_video = gr.Video(label="输入视频", format="mp4")
                    input_video_url = gr.Textbox(label="或输入视频 URL", placeholder="https://example.com/video.mp4")

                # 参考图输入
                ref_img_section = gr.Group(visible=True)
                with ref_img_section:
                    gr.Markdown("🖼️ **参考图输入** (1-4张)")
                    ref_img_upload = gr.Files(label="上传参考图", file_types=["image"], type="filepath")
                    ref_img_urls = gr.Textbox(label="或输入参考图 URL (逗号分隔)", placeholder="https://example.com/img1.png")

                # 数字人输入
                avatar_section = gr.Group(visible=False)
                with avatar_section:
                    gr.Markdown("👤 **数字人输入**")

                    # 角色数量选择
                    num_characters = gr.Radio(
                        choices=["1", "2", "3", "4"], value="1",
                        label="👥 角色数量 (✅ 已解锁多角色)",
                    )

                    # 动态角色输入区域
                    with gr.Accordion("👤 人物 1", open=True):
                        avatar_img_1 = gr.Image(label="人物 1 肖像", type="filepath")
                        avatar_audio_1 = gr.Audio(label="人物 1 音频", type="filepath")

                    with gr.Accordion("👤 人物 2", open=False):
                        avatar_img_2 = gr.Image(label="人物 2 肖像", type="filepath")
                        avatar_audio_2 = gr.Audio(label="人物 2 音频", type="filepath")

                    with gr.Accordion("👤 人物 3", open=False):
                        avatar_img_3 = gr.Image(label="人物 3 肖像", type="filepath")
                        avatar_audio_3 = gr.Audio(label="人物 3 音频", type="filepath")

                    with gr.Accordion("👤 人物 4", open=False):
                        avatar_img_4 = gr.Image(label="人物 4 肖像", type="filepath")
                        avatar_audio_4 = gr.Audio(label="人物 4 音频", type="filepath")

                    # 数字人参数
                    gr.Markdown("#### 🎙️ 数字人生成参数")
                    with gr.Row():
                        sampling_steps = gr.Slider(minimum=1, maximum=40, step=1, value=4, label="📊 采样步数")
                        output_fps = gr.Slider(minimum=15, maximum=30, step=1, value=25, label="🎬 输出帧率 (FPS)")
                    with gr.Row():
                        text_guide_scale = gr.Slider(minimum=0.1, maximum=5.0, step=0.1, value=1.0, label="📝 文本引导强度")
                        audio_guide_scale = gr.Slider(minimum=0.1, maximum=5.0, step=0.1, value=1.0, label="🎵 音频引导强度")

                # 高级参数面板
                with gr.Accordion("🔧 高级参数", open=False):
                    gr.Markdown("#### 📊 参考图/视频扩展高级参数")
                    with gr.Row():
                        guidance_scale = gr.Slider(minimum=0.1, maximum=10.0, step=0.1, value=1.0, label="📝 文本引导 (CFG)")
                        guidance_scale_img = gr.Slider(minimum=0.1, maximum=10.0, step=0.1, value=1.0, label="🖼️ 图像引导")
                    with gr.Row():
                        num_inference_steps = gr.Slider(minimum=1, maximum=50, step=1, value=8, label="📊 推理步数")
                        max_sequence_length = gr.Slider(minimum=64, maximum=512, step=64, value=512, label="📏 T5 序列长度")
                    shift = gr.Slider(minimum=1.0, maximum=20.0, step=0.5, value=8.0, label="⏱️ 时间步变换 (Shift)")

                    gr.Markdown("#### 🎙️ 数字人底层参数")
                    with gr.Row():
                        motion_frame = gr.Slider(minimum=1, maximum=25, step=1, value=5, label="🎞️ 运动帧数")
                        drop_frame = gr.Slider(minimum=1, maximum=25, step=1, value=12, label="🗑️ 丢弃帧数")
                    with gr.Row():
                        frame_num = gr.Slider(minimum=17, maximum=201, step=8, value=81, label="📐 窗口帧数")
                        max_frames_num = gr.Slider(minimum=81, maximum=5000, step=81, value=5000, label="📏 最大帧数")
                    connection_prompt = gr.Textbox(
                        label="连接提示词", value="a person is talking",
                        placeholder="用于保持人物姿态一致性的提示词",
                    )

                    gr.Markdown("#### 🎨 其他")
                    negative_prompt = gr.Textbox(
                        label="负向提示词", lines=2,
                        placeholder="描述不希望在视频中出现的元素...",
                    )

                    # 提示词模板 (所有任务模板预加载，不做动态更新)
                    gr.Markdown("#### 📋 提示词模板")
                    all_prompt_choices = ["自定义"]
                    for tk in ["reference_to_video", "single_shot_extension", "shot_switching_extension", "talking_avatar"]:
                        task_names = {
                            "reference_to_video": "🖼️ 参考图",
                            "single_shot_extension": "🎬 单镜头",
                            "shot_switching_extension": "🎥 镜头切换",
                            "talking_avatar": "🗣️ 数字人",
                        }
                        prefix = task_names[tk]
                        templates = PROMPT_TEMPLATES.get(tk, [])
                        all_prompt_choices.append(f"--- {prefix} ---")
                        for t in templates:
                            all_prompt_choices.append(f"[{prefix}] {t}")
                    prompt_template = gr.Dropdown(
                        choices=all_prompt_choices,
                        value="自定义", label="📝 正向提示词模板 (带任务前缀)",
                        allow_custom_value=True,
                    )

                    # 负向提示词模板 (所有任务模板预加载)
                    gr.Markdown("#### 🚫 负向提示词模板")
                    all_neg_choices = ["自定义", "使用底层默认 (数字人)"]
                    for tk in ["reference_to_video", "single_shot_extension", "shot_switching_extension", "talking_avatar"]:
                        task_names = {
                            "reference_to_video": "🖼️ 参考图",
                            "single_shot_extension": "🎬 单镜头",
                            "shot_switching_extension": "🎥 镜头切换",
                            "talking_avatar": "🗣️ 数字人",
                        }
                        prefix = task_names[tk]
                        neg_templates = NEGATIVE_PROMPT_TEMPLATES.get(tk, [])
                        for i, nt in enumerate(neg_templates):
                            all_neg_choices.append(f"[{prefix}] 负向模板 {i+1}")
                    negative_prompt_template = gr.Dropdown(
                        choices=all_neg_choices,
                        value="自定义", label="选择负向提示词模板",
                        allow_custom_value=True,
                    )

                    # connection_prompt 模板 (仅数字人有效)
                    gr.Markdown("#### 🔗 姿态一致性提示词模板 (仅数字人模式)")
                    connection_prompt_template = gr.Dropdown(
                        choices=list(CONNECTION_PROMPT_TEMPLATES.keys()),
                        value="默认", label="选择 connection_prompt 模板",
                        allow_custom_value=True,
                    )

                    # 参数预设
                    gr.Markdown("#### ⚡ 参数预设")
                    param_preset = gr.Radio(
                        choices=list(PARAM_PRESETS.keys()) + ["自定义"],
                        value="自定义", label="选择参数预设",
                    )

                    # 模型路径覆盖
                    model_id_override = gr.Textbox(label="自定义模型路径", placeholder="留空使用默认模型")

                # 生成按钮
                generate_btn = gr.Button("🚀 开始生成", variant="primary", size="lg")
                cancel_btn = gr.Button("⏹ 取消生成", variant="stop", size="lg", visible=False)

            # ===== 右侧：输出区域 =====
            with gr.Column(scale=1):
                gr.Markdown("### 📺 输出区域")

                # 视频输出
                video_output = gr.Video(label="生成结果", format="mp4")

                # 状态消息
                status_text = gr.Textbox(label="状态", interactive=False, lines=2)

                # 实时进度条
                gr.Markdown("### 📊 实时进度")
                progress_bar = gr.Slider(minimum=0, maximum=100, value=0, label="生成进度", interactive=False)
                progress_eta = gr.Textbox(label="预计剩余时间", interactive=False)

                # 日志输出
                gr.Markdown("### 📋 实时运行日志")
                log_output = gr.Textbox(label="日志 (实时更新)", lines=15, max_lines=30,
                                       interactive=False, elem_classes=["log-box"])

                # 统计信息
                with gr.Row():
                    gen_time = gr.Textbox(label="⏱️ 耗时", interactive=False)
                    output_path_text = gr.Textbox(label="📁 输出路径", interactive=False)

                # 系统监控
                gr.Markdown("### 🖥️ 系统监控")
                system_monitor = gr.Textbox(label="GPU 状态", interactive=False, elem_classes=["system-monitor"])

                # 生成历史
                gr.Markdown("### 📜 生成历史")
                history_list = gr.Dataframe(
                    headers=["ID", "时间", "任务", "提示词", "耗时"],
                    label="历史记录", interactive=False,
                )
                with gr.Row():
                    clear_history_btn = gr.Button("🗑 清理历史", variant="secondary")
                    refresh_history_btn = gr.Button("🔄 刷新历史", variant="secondary")

        # ---- 事件处理 ----
        task_map = {
            "🖼️ 参考图生成视频": "reference_to_video",
            "🎬 单镜头视频扩展": "single_shot_extension",
            "🎥 镜头切换扩展": "shot_switching_extension",
            "🗣️ 数字人说话视频": "talking_avatar",
        }

        def update_task_info(task_display):
            task_key = task_map.get(task_display, "reference_to_video")
            info = TASK_INFO[task_key]
            return f"**{info['icon']} {info['name']}**\n\n{info['description']}"

        def update_visibility(task_display, num_chars):
            task_key = task_map.get(task_display, "reference_to_video")
            if task_key in ["single_shot_extension", "shot_switching_extension"]:
                if task_key == "single_shot_extension":
                    dur_update = gr.Slider(minimum=5, maximum=30, step=5, value=5)
                else:
                    dur_update = gr.Slider(minimum=2, maximum=5, step=1, value=5)
                return (
                    gr.Group(visible=True), gr.Group(visible=False), gr.Group(visible=False),
                    dur_update,
                )
            elif task_key == "reference_to_video":
                return (
                    gr.Group(visible=False), gr.Group(visible=True), gr.Group(visible=False),
                    gr.Slider(minimum=5, maximum=30, step=5, value=5),
                )
            elif task_key == "talking_avatar":
                return (
                    gr.Group(visible=False), gr.Group(visible=False), gr.Group(visible=True),
                    gr.Slider(minimum=5, maximum=30, step=5, value=5),
                )

        def update_avatar_visibility(num_chars):
            """更新数字人角色输入可见性"""
            vis = []
            for i in range(1, 5):
                vis.append(gr.Accordion(visible=int(num_chars) >= i))
            return vis

        def set_default_prompt(task_display):
            task_key = task_map.get(task_display, "reference_to_video")
            prompts = {
                "single_shot_extension": "延续当前场景，保持人物动作和环境的自然连贯。",
                "shot_switching_extension": "[ZOOM_IN_CUT] 镜头推近，聚焦到人物面部特写。",
                "reference_to_video": "描述场景中的动作和氛围，保持参考图中人物/物体的一致性。",
                "talking_avatar": "A person is speaking confidently. Use a static shot.",
            }
            return prompts.get(task_key, "")

        def update_prompt_template_dropdown(task_key):
            """根据任务类型返回 gr.Dropdown.update() 对象，动态更新提示词模板选项"""
            templates = PROMPT_TEMPLATES.get(task_key, [])
            choices = ["自定义"]

            # 数字人模板按角色数量分类
            if task_key == "talking_avatar":
                choices.append("--- 单人模式 ---")
                for t in templates[:22]:
                    choices.append(t)
                choices.append("--- 双人对话 ---")
                for t in templates[22:28]:
                    choices.append(t)
                choices.append("--- 三人讨论 ---")
                for t in templates[28:32]:
                    choices.append(t)
                choices.append("--- 四人会议 ---")
                for t in templates[32:]:
                    choices.append(t)
            elif task_key == "reference_to_video":
                choices.append("--- 人物场景 ---")
                for t in templates[:6]:
                    choices.append(t)
                choices.append("--- 产品展示 ---")
                for t in templates[6:10]:
                    choices.append(t)
                choices.append("--- 风景/城市 ---")
                for t in templates[10:14]:
                    choices.append(t)
                choices.append("--- 电影/艺术 ---")
                for t in templates[14:]:
                    choices.append(t)
            elif task_key == "single_shot_extension":
                choices.append("--- 自然延续 ---")
                for t in templates[:3]:
                    choices.append(t)
                choices.append("--- 动作推进 ---")
                for t in templates[3:6]:
                    choices.append(t)
                choices.append("--- 氛围变化 ---")
                for t in templates[6:9]:
                    choices.append(t)
                choices.append("--- 镜头运动 ---")
                for t in templates[9:]:
                    choices.append(t)
            elif task_key == "shot_switching_extension":
                choices.append("--- 官方 5 种前缀 ---")
                for t in templates[:5]:
                    choices.append(t)
                choices.append("--- 推近变体 ---")
                for t in templates[5:8]:
                    choices.append(t)
                choices.append("--- 拉远变体 ---")
                for t in templates[8:10]:
                    choices.append(t)
                choices.append("--- 正反打变体 ---")
                for t in templates[10:]:
                    choices.append(t)

            return gr.Dropdown(choices=choices, value="自定义")

        def update_negative_prompt_dropdown(task_key):
            """返回 gr.Dropdown.update() 对象，动态更新负向提示词选项"""
            choices = ["自定义", "使用底层默认"]
            if task_key == "talking_avatar":
                choices.append("底层默认 (from talking_avatar_19B.py)")
                choices.append("口型同步相关")
                choices.append("画面质量相关")
            elif task_key == "reference_to_video":
                choices.append("通用质量负向")
                choices.append("静态/绘画风格负向")
                choices.append("压缩/噪点负向")
            elif task_key in ["single_shot_extension", "shot_switching_extension"]:
                choices.append("场景连续性负向")
                choices.append("运动/过渡负向")
                choices.append("一致性负向")
            return gr.Dropdown(choices=choices, value="自定义")

        def apply_prompt_template(template, task_key):
            """应用正向提示词模板，支持 [任务前缀] 格式"""
            if template == "自定义" or template.startswith("--- "):
                return ""
            # 去掉任务前缀 [参考图] / [数字人] 等
            import re
            clean = re.sub(r'^\[[^\]]+\]\s*', '', template)
            # 在所有任务模板中搜索匹配
            for tk, templates in PROMPT_TEMPLATES.items():
                for t in templates:
                    if clean == t or clean in t:
                        return t
            return clean if clean else ""

        def apply_negative_prompt_template(template, task_key):
            """应用负向提示词模板，支持 [任务前缀] 格式"""
            if template == "自定义":
                return ""
            if template == "使用底层默认 (数字人)":
                return NEGATIVE_PROMPT_TEMPLATES["talking_avatar"][0]
            # 解析 [任务前缀] 负向模板 N 格式
            import re
            match = re.match(r'^\[[^\]]+\]\s*负向模板\s*(\d+)', template)
            if match:
                idx = int(match.group(1)) - 1
                neg_templates = NEGATIVE_PROMPT_TEMPLATES.get(task_key, [])
                if idx < len(neg_templates):
                    return neg_templates[idx]
            # 兼容旧格式
            choice_map = {
                "底层默认 (from talking_avatar_19B.py)": ("talking_avatar", 0),
                "口型同步相关": ("talking_avatar", 1),
                "画面质量相关": ("talking_avatar", 2),
                "通用质量负向": ("reference_to_video", 0),
                "静态/绘画风格负向": ("reference_to_video", 1),
                "压缩/噪点负向": ("reference_to_video", 2),
                "场景连续性负向": ("single_shot_extension", 0),
                "运动/过渡负向": ("single_shot_extension", 1),
                "一致性负向": ("single_shot_extension", 2),
            }
            mapping = choice_map.get(template)
            if mapping:
                tk, idx = mapping
                neg_templates = NEGATIVE_PROMPT_TEMPLATES.get(tk, [])
                if idx < len(neg_templates):
                    return neg_templates[idx]
            return ""

        def apply_connection_prompt_template(template):
            """应用 connection_prompt 模板"""
            return CONNECTION_PROMPT_TEMPLATES.get(template, "a person is talking")

        def apply_param_preset(preset):
            if preset == "自定义":
                return None, None, None
            p = PARAM_PRESETS.get(preset, {})
            return p.get("sampling_steps"), p.get("num_inference_steps"), p.get("resolution")

        def extract_gpu_id(gpu_str):
            if gpu_str and gpu_str.startswith("GPU "):
                try:
                    return int(gpu_str.split(":")[0].replace("GPU ", ""))
                except (ValueError, IndexError):
                    return 0
            return 0

        def update_history():
            """更新历史记录表格"""
            records = history_mgr.get_recent(20)
            if not records:
                return []
            rows = []
            for r in records:
                rows.append([
                    r["id"],
                    r["timestamp"][:19],
                    r["task_type"],
                    r["prompt"][:50] + "...",
                    r["elapsed"],
                ])
            return rows

        def update_system_monitor():
            """更新系统监控信息"""
            return get_gpu_stats()

        def run_with_logging_generator(
            task_type, prompt, duration, resolution, seed,
            use_offload, use_low_vram, gpu_select_value,
            input_video, ref_imgs, avatar_img_1, avatar_audio_1,
            avatar_img_2, avatar_audio_2, avatar_img_3, avatar_audio_3,
            avatar_img_4, avatar_audio_4, model_id_override,
            input_video_url, ref_img_urls,
            sampling_steps, text_guide_scale, audio_guide_scale,
            negative_prompt, output_fps,
            # 高级参数
            guidance_scale, guidance_scale_img, num_inference_steps,
            max_sequence_length, shift, motion_frame, drop_frame,
            frame_num, max_frames_num, connection_prompt,
            num_characters,
        ):
            """Generator 包装函数 - 完整参数版本"""
            task_key = task_map.get(task_type, "reference_to_video")
            gpu_id = extract_gpu_id(gpu_select_value)

            # 确定实际输入
            actual_video = input_video or input_video_url
            actual_ref_imgs = ref_imgs if ref_imgs else (
                [u.strip() for u in ref_img_urls.split(",") if u.strip()] if ref_img_urls else None
            )

            # 数字人角色输入
            avatar_imgs = [avatar_img_1, avatar_img_2, avatar_img_3, avatar_img_4]
            avatar_audios = [avatar_audio_1, avatar_audio_2, avatar_audio_3, avatar_audio_4]
            num_chars = int(num_characters)
            portrait_images = [img for img in avatar_imgs[:num_chars] if img]
            audio_files = [aud for aud in avatar_audios[:num_chars] if aud]

            # 参数校验
            seed_value = int(seed) if seed and int(seed) > 0 else 0

            import queue as queue_module
            result_queue = queue_module.Queue(maxsize=1)

            def _run_in_background():
                try:
                    final_result = None
                    for result in run_generation_wrapper(
                        task_key=task_key,
                        prompt=prompt,
                        duration=int(duration),
                        resolution=resolution,
                        seed=seed_value,
                        use_offload=use_offload,
                        use_low_vram=use_low_vram,
                        gpu_id=gpu_id,
                        input_video=actual_video,
                        ref_imgs=actual_ref_imgs,
                        portrait_images=portrait_images if task_key == "talking_avatar" else None,
                        audio_files=audio_files if task_key == "talking_avatar" else None,
                        model_id_override=model_id_override or None,
                        sampling_steps=int(sampling_steps),
                        text_guide_scale=float(text_guide_scale),
                        audio_guide_scale=float(audio_guide_scale),
                        negative_prompt=negative_prompt,
                        output_fps=int(output_fps),
                        # 高级参数
                        guidance_scale=float(guidance_scale),
                        guidance_scale_img=float(guidance_scale_img),
                        num_inference_steps=int(num_inference_steps),
                        max_sequence_length=int(max_sequence_length),
                        shift=float(shift),
                        motion_frame=int(motion_frame),
                        drop_frame=int(drop_frame),
                        frame_num=int(frame_num),
                        max_frames_num=int(max_frames_num),
                        connection_prompt=connection_prompt,
                        num_characters=num_chars,
                    ):
                        final_result = result
                    result_queue.put(("ok", final_result))
                except Exception as e:
                    result_queue.put(("error", str(e)))

            bg_thread = threading.Thread(target=_run_in_background, daemon=True)
            bg_thread.start()

            last_log_len = 0
            try:
                while True:
                    try:
                        status, result = result_queue.get_nowait()
                        yield (result[0], result[1], result[2], result[3], result[4], result[5])
                        return
                    except queue_module.Empty:
                        pass
                    current_log = gen_logger.get_all()
                    if len(current_log) > last_log_len:
                        last_log_len = len(current_log)
                        yield (None, None, None, None, current_log, None)
                    time.sleep(1.0)
            except GeneratorExit:
                pass

        def run_generation_wrapper(**kwargs):
            """统一调用入口"""
            task_key = kwargs.pop("task_key")
            if task_key == "reference_to_video":
                yield from run_reference_to_video(
                    ref_imgs=kwargs["ref_imgs"],
                    prompt=kwargs["prompt"],
                    duration=kwargs["duration"],
                    resolution=kwargs["resolution"],
                    seed=kwargs["seed"],
                    use_offload=kwargs["use_offload"],
                    use_low_vram=kwargs["use_low_vram"],
                    gpu_id=kwargs["gpu_id"],
                    model_id_override=kwargs["model_id_override"],
                    guidance_scale=kwargs["guidance_scale"],
                    guidance_scale_img=kwargs["guidance_scale_img"],
                    num_inference_steps=kwargs["num_inference_steps"],
                    max_sequence_length=kwargs["max_sequence_length"],
                    negative_prompt=kwargs["negative_prompt"],
                )
            elif task_key == "single_shot_extension":
                yield from run_single_shot_extension(
                    input_video=kwargs["input_video"],
                    prompt=kwargs["prompt"],
                    duration=kwargs["duration"],
                    resolution=kwargs["resolution"],
                    seed=kwargs["seed"],
                    use_offload=kwargs["use_offload"],
                    use_low_vram=kwargs["use_low_vram"],
                    gpu_id=kwargs["gpu_id"],
                    model_id_override=kwargs["model_id_override"],
                    guidance_scale=kwargs["guidance_scale"],
                    shift=kwargs["shift"],
                    num_inference_steps=kwargs["num_inference_steps"],
                    negative_prompt=kwargs["negative_prompt"],
                )
            elif task_key == "shot_switching_extension":
                yield from run_shot_switching_extension(
                    input_video=kwargs["input_video"],
                    prompt=kwargs["prompt"],
                    duration=kwargs["duration"],
                    resolution=kwargs["resolution"],
                    seed=kwargs["seed"],
                    use_offload=kwargs["use_offload"],
                    use_low_vram=kwargs["use_low_vram"],
                    gpu_id=kwargs["gpu_id"],
                    model_id_override=kwargs["model_id_override"],
                    guidance_scale=kwargs["guidance_scale"],
                    shift=kwargs["shift"],
                    num_inference_steps=kwargs["num_inference_steps"],
                    negative_prompt=kwargs["negative_prompt"],
                )
            elif task_key == "talking_avatar":
                yield from run_talking_avatar(
                    portrait_images=kwargs["portrait_images"],
                    audio_files=kwargs["audio_files"],
                    prompt=kwargs["prompt"],
                    duration=kwargs["duration"],
                    resolution=kwargs["resolution"],
                    seed=kwargs["seed"],
                    use_offload=kwargs["use_offload"],
                    use_low_vram=kwargs["use_low_vram"],
                    gpu_id=kwargs["gpu_id"],
                    model_id_override=kwargs["model_id_override"],
                    sampling_steps=kwargs["sampling_steps"],
                    text_guide_scale=kwargs["text_guide_scale"],
                    audio_guide_scale=kwargs["audio_guide_scale"],
                    output_fps=kwargs["output_fps"],
                    negative_prompt=kwargs["negative_prompt"],
                    shift=kwargs["shift"],
                    motion_frame=kwargs["motion_frame"],
                    drop_frame=kwargs["drop_frame"],
                    frame_num=kwargs["frame_num"],
                    max_frames_num=kwargs["max_frames_num"],
                    connection_prompt=kwargs["connection_prompt"],
                    num_characters=kwargs["num_characters"],
                )

        # 绑定事件
        task_type.change(fn=update_task_info, inputs=[task_type], outputs=[task_desc])
        task_type.change(fn=update_visibility, inputs=[task_type, num_characters],
                        outputs=[video_input_section, ref_img_section, avatar_section, duration])
        task_type.change(fn=set_default_prompt, inputs=[task_type], outputs=[prompt])
        # 提示词模板已预加载所有选项，无需动态更新
        num_characters.change(fn=update_avatar_visibility, inputs=[num_characters],
                             outputs=[avatar_section])

        random_seed_btn.click(fn=generate_seed, outputs=[seed])
        prompt_template.change(fn=lambda t, tk: apply_prompt_template(t, task_map.get(tk, "reference_to_video")),
                              inputs=[prompt_template, task_type], outputs=[prompt])
        # 负向提示词模板选择事件
        negative_prompt_template.change(fn=lambda t, tk: apply_negative_prompt_template(t, task_map.get(tk, "reference_to_video")),
                                       inputs=[negative_prompt_template, task_type], outputs=[negative_prompt])
        # connection_prompt 模板选择事件
        connection_prompt_template.change(fn=apply_connection_prompt_template,
                                         inputs=[connection_prompt_template], outputs=[connection_prompt])
        param_preset.change(fn=apply_param_preset, inputs=[param_preset],
                           outputs=[sampling_steps, num_inference_steps, resolution])

        refresh_history_btn.click(fn=update_history, outputs=[history_list])
        clear_history_btn.click(fn=lambda: (history_mgr.clear(), []), outputs=[history_list])

        generate_btn.click(
            fn=run_with_logging_generator,
            inputs=[
                task_type, prompt, duration, resolution, seed,
                use_offload, use_low_vram, gpu_select,
                input_video, ref_img_upload, avatar_img_1, avatar_audio_1,
                avatar_img_2, avatar_audio_2, avatar_img_3, avatar_audio_3,
                avatar_img_4, avatar_audio_4, model_id_override,
                input_video_url, ref_img_urls,
                sampling_steps, text_guide_scale, audio_guide_scale,
                negative_prompt, output_fps,
                guidance_scale, guidance_scale_img, num_inference_steps,
                max_sequence_length, shift, motion_frame, drop_frame,
                frame_num, max_frames_num, connection_prompt,
                num_characters,
            ],
            outputs=[video_output, status_text, gen_time, output_path_text, log_output, progress_bar],
        )

        # 初始化
        demo.load(fn=update_task_info, inputs=[task_type], outputs=[task_desc])
        demo.load(fn=update_history, outputs=[history_list])
        # 提示词模板已预加载，无需动态初始化

        # 页脚
        gr.Markdown(
            '<div style="text-align:center;color:#999;font-size:0.85em;margin-top:20px;">'
            'SkyReels-V3 增强版 · 完整参数暴露 · 多角色数字人解锁'
            '</div>',
        )

    return demo


# ============================================================
# 主入口
# ============================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="SkyReels-V3 增强版 Web 界面")
    parser.add_argument("port", type=int, nargs="?", default=7861, help="Web 服务端口号 (默认: 7861)")
    args = parser.parse_args()

    print("🚀 启动 SkyReels-V3 增强版 Web 界面...")
    print(f"📡 访问地址: http://localhost:{args.port}")

    demo = create_interface()
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=False)
