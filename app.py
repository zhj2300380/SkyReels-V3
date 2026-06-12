"""
SkyReels-V3 Web 管理控制界面
基于 Gradio 6.x 构建的中文可视化界面 (单显卡优化版)
"""
import os
import sys
import time
import random
import logging
import subprocess
import threading
from datetime import datetime
from functools import partial
from collections import deque
from tqdm import tqdm as _orig_tqdm

import gradio as gr
import imageio
import torch

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from skyreels_v3.configs import WAN_CONFIGS
from skyreels_v3.modules import download_model
from skyreels_v3.pipelines import (
    ReferenceToVideoPipeline,
    ShotSwitchingExtensionPipeline,
    SingleShotExtensionPipeline,
    TalkingAvatarPipeline,
)
from skyreels_v3.utils.avatar_preprocess import preprocess_audio
from diffusers.utils import load_image
import wget

# ============================================================
# 实时日志系统
# ============================================================

class RealtimeLogHandler(logging.Handler):
    """
    自定义日志处理器：将 logging 输出实时捕获到线程安全的队列中
    解决 Pipeline 内部 logging.info() 无法实时显示到 Gradio UI 的问题
    """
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
    """
    生成任务日志管理器
    - 线程安全的日志队列
    - 支持实时捕获 logging 和 print 输出
    """
    def __init__(self, max_logs=200):
        self.log_queue = deque(maxlen=max_logs)
        self.lock = threading.Lock()
        self.handler = None

    def start_capture(self):
        """开始捕获日志"""
        self.log_queue.clear()
        # 创建自定义 handler
        self.handler = RealtimeLogHandler(self.log_queue)
        self.handler.setFormatter(logging.Formatter(
            "[%(asctime)s] %(levelname)s - %(message)s",
            datefmt="%H:%M:%S"
        ))
        # 获取 root logger 和 skyreels logger
        root_logger = logging.getLogger()
        skyreels_logger = logging.getLogger("skyreels_v3")
        # 添加 handler 到两个 logger
        root_logger.addHandler(self.handler)
        skyreels_logger.addHandler(self.handler)
        # 设置日志级别为 INFO，确保能捕获所有 info 日志
        root_logger.setLevel(logging.INFO)
        skyreels_logger.setLevel(logging.INFO)
        # 桥接 tqdm 进度 → 日志系统
        global _tqdm_log_callback
        _tqdm_log_callback = self.add
        self.patch_tqdm()

    def stop_capture(self):
        """停止捕获日志"""
        if self.handler:
            root_logger = logging.getLogger()
            skyreels_logger = logging.getLogger("skyreels_v3")
            root_logger.removeHandler(self.handler)
            skyreels_logger.removeHandler(self.handler)
            self.handler = None
        # 恢复原始 tqdm
        self.restore_tqdm()
        global _tqdm_log_callback
        _tqdm_log_callback = None

    def add(self, msg, level="INFO"):
        """添加一条日志"""
        ts = datetime.now().strftime("%H:%M:%S")
        formatted = f"[{ts}] {msg}"
        with self.lock:
            self.log_queue.append(formatted)
        # 同时输出到终端，方便调试
        print(formatted, flush=True)

    def get_all(self):
        """获取所有日志"""
        with self.lock:
            return "\n".join(list(self.log_queue))

    def get_recent(self, n=50):
        """获取最近 n 条日志"""
        with self.lock:
            logs = list(self.log_queue)
            return "\n".join(logs[-n:])

    def patch_tqdm(self):
        """
        将 pipeline 模块中的 tqdm 替换为 TqdmProgressLogger，
        使生成进度能实时输出到 Web 界面日志
        """
        self._orig_tqdm_refs = {}
        pipeline_modules = [
            "skyreels_v3.pipelines.single_shot_extension_pipeline",
            "skyreels_v3.pipelines.shot_switching_extension_pipeline",
            "skyreels_v3.pipelines.talking_avatar_pipeline",
            "skyreels_v3.pipelines.reference_to_video_pipeline",
        ]
        for modname in pipeline_modules:
            try:
                mod = sys.modules.get(modname)
                if mod and hasattr(mod, "tqdm"):
                    self._orig_tqdm_refs[modname] = mod.tqdm
                    mod.tqdm = TqdmProgressLogger
            except Exception:
                pass

    def restore_tqdm(self):
        """恢复 pipeline 模块中的原始 tqdm"""
        for modname, orig in self._orig_tqdm_refs.items():
            try:
                mod = sys.modules.get(modname)
                if mod:
                    mod.tqdm = orig
            except Exception:
                pass
        self._orig_tqdm_refs = {}


# Tqdm 进度 → 实时日志桥接器
# 将 Pipeline 内部的 tqdm 进度条输出转发到 gen_logger
_tqdm_log_callback = None  # 外部设置: gen_logger.add


class TqdmProgressLogger(_orig_tqdm):
    """
    自定义 tqdm 子类：
    - 不在终端渲染进度条 (避免 Gradio 下乱码)
    - 将进度百分比实时转发到 gen_logger
    """

    def __init__(self, *args, **kwargs):
        # 重定向输出到 /dev/null，避免在 Gradio 环境下终端输出乱码
        import os as _os
        self._devnull_fd = open(_os.devnull, "w")
        kwargs.setdefault("file", self._devnull_fd)
        kwargs.setdefault("disable", False)
        kwargs.setdefault("leave", False)
        super().__init__(*args, **kwargs)
        self._prev_pct = -1

    def display(self, *args, **kwargs):
        # 完全跳过终端渲染
        pass

    def update(self, n=1):
        super().update(n)
        total = getattr(self, "total", None)
        if total and total > 0 and _tqdm_log_callback is not None:
            pct = int(self.n / total * 100)
            if pct != self._prev_pct and pct % 5 == 0:  # 每 5% 记录一次，避免日志刷屏
                self._prev_pct = pct
                desc = getattr(self, "desc", "") or "生成进度"
                _tqdm_log_callback(f"🔄 {desc}: {pct}% ({self.n}/{total})")

    def close(self):
        # 确保最终 100% 被记录（避免重复）
        total = getattr(self, "total", None)
        if total and total > 0 and self.n > 0 and _tqdm_log_callback is not None:
            if self._prev_pct < 95:  # 只有还没记录到 95%+ 时才补记 100%
                _tqdm_log_callback(f"🔄 {getattr(self, 'desc', '') or '生成进度'}: 100% ({self.n}/{total})")
            elif self._prev_pct == 100:
                pass  # 已经记录过 100%
            else:
                # 记录到了 95% 但没到 100%
                _tqdm_log_callback(f"🔄 {getattr(self, 'desc', '') or '生成进度'}: 100% ({self.n}/{total})")
        super().close()
        # 关闭 /dev/null 文件句柄
        if hasattr(self, "_devnull_fd") and self._devnull_fd:
            self._devnull_fd.close()
            self._devnull_fd = None


# 全局日志管理器
gen_logger = GenerationLogger(max_logs=300)


class ProgressPoller:
    """
    后台轮询器：在 Pipeline 阻塞执行期间，定期将 gen_logger 中的新日志
    yield 到 Gradio UI，让用户实时看到生成进度。
    """
    def __init__(self, logger, interval=1.5):
        self.logger = logger
        self.interval = interval
        self._running = False
        self._thread = None
        self._queue = None  # queue.Queue 用于向 generator 发送更新

    def start(self, update_queue):
        """启动后台轮询线程"""
        self._queue = update_queue
        self._running = True
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self):
        """停止轮询"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        self._thread = None
        self._queue = None

    def _poll(self):
        """定期读取日志并放入队列"""
        import queue
        last_count = 0
        while self._running:
            current_count = self.logger.log_queue.__len__()
            if current_count > last_count:
                try:
                    self._queue.put_nowait(True)  # 信号：有新日志
                except queue.Full:
                    pass
                last_count = current_count
            time.sleep(self.interval)


# 全局进度轮询器
progress_poller = ProgressPoller(gen_logger, interval=1.5)


# ============================================================
# 全局配置
# ============================================================

# 使用相对路径，基于 app.py 所在目录
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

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
        "description": "支持电影级转场效果（推近、拉远、正反打、多视角、空镜头），限 5 秒。",
        "icon": "🎥",
    },
    "reference_to_video": {
        "name": "参考图生成视频",
        "description": "输入 1-4 张参考图（人物、物体、背景），结合文字提示生成连贯视频。",
        "icon": "🖼️",
    },
    "talking_avatar": {
        "name": "数字人说话视频",
        "description": "输入人物肖像和音频，生成逼真的说话视频，支持多语言，最长 200 秒。",
        "icon": "🗣️",
    },
}

# 结果存储目录
RESULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result")
os.makedirs(RESULT_DIR, exist_ok=True)


# ============================================================
# 工具函数
# ============================================================

def maybe_download(path_or_url, save_dir):
    """如果是本地路径直接返回，否则下载到 save_dir"""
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
    """生成随机种子"""
    return random.randint(1, 4294967294)


def format_time(seconds):
    """格式化时间"""
    if seconds < 60:
        return f"{seconds}秒"
    return f"{seconds//60}分{seconds%60}秒"


def get_available_gpus():
    """获取可用的 GPU 列表"""
    if not torch.cuda.is_available():
        return []
    gpus = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        mem_gb = props.total_memory / (1024**3)
        gpus.append({
            "id": i,
            "name": props.name,
            "memory": f"{mem_gb:.1f}GB",
        })
    return gpus


# ============================================================
# 核心生成函数 (Generator 版本 - 支持实时日志输出)
# ============================================================

def run_generation_generator(
    task_type,
    prompt,
    duration,
    resolution,
    seed,
    use_offload,
    use_low_vram,
    gpu_id,
    input_video=None,
    ref_imgs=None,
    input_image=None,
    input_audio=None,
    model_id_override=None,
    # 新增高级参数
    sampling_steps=4,
    text_guide_scale=1.0,
    audio_guide_scale=1.0,
    negative_prompt="",
    output_fps=24,
):
    """
    执行视频生成的核心函数 (Generator 版本)
    每次 yield 返回: (视频路径, 状态消息, 耗时, 输出路径, 完整日志)
    视频生成前多次 yield 更新日志，生成后 yield 最终结果
    """
    start_time = time.time()

    # 开始捕获日志
    gen_logger.start_capture()

    try:
        gen_logger.add(f"🚀 开始任务: {TASK_INFO[task_type]['name']}")

        # 确定模型路径
        model_id = model_id_override if model_id_override else MODEL_ID_CONFIG[task_type]
        gen_logger.add(f"📦 加载模型: {model_id}")
        model_path = download_model(model_id)

        # 设置随机种子
        if seed is None or seed == 0:
            seed = random.randint(1, 4294967294)
        random.seed(seed)
        gen_logger.add(f"🎲 随机种子: {seed}")

        # 设置 GPU 设备
        device = f"cuda:{gpu_id}"
        gen_logger.add(f"🖥️  使用 GPU: {device} ({torch.cuda.get_device_name(gpu_id)})")
        gen_logger.add(f"💾 GPU 显存: {torch.cuda.get_device_properties(gpu_id).total_memory / 1024**3:.1f}GB")
        gen_logger.add(f"⚙️  Offload: {use_offload} | Low VRAM: {use_low_vram}")

        # 初始 yield - 让 UI 显示开始状态
        yield (None, "⏳ 正在初始化...", "", "", gen_logger.get_all())

        video_out = None

        # ---- 任务 1: 单镜头视频扩展 ----
        if task_type == "single_shot_extension":
            if not input_video:
                gen_logger.add("❌ 请提供输入视频！")
                yield (None, "❌ 请提供输入视频！", "", "", gen_logger.get_all())
                return
            input_video = maybe_download(input_video, os.path.join(_PROJECT_ROOT, "input_video"))
            gen_logger.add(f"📹 输入视频: {input_video}")
            gen_logger.add(f"⏱️  扩展时长: {duration}秒")

            gen_logger.add("📦 正在加载 Pipeline...")
            pipe = SingleShotExtensionPipeline(
                model_path=model_path,
                device=device,
                use_usp=False,
                offload=use_offload,
                low_vram=use_low_vram,
            )
            # yield 更新日志
            yield (None, "⏳ Pipeline 已加载，开始生成...", "", "", gen_logger.get_all())

            gen_logger.add("⚙️  正在生成视频...")
            yield (None, "⏳ 正在生成视频，请耐心等待...", "", "", gen_logger.get_all())
            video_out = pipe.extend_video(input_video, prompt, duration, seed, resolution=resolution)

        # ---- 任务 2: 镜头切换扩展 ----
        elif task_type == "shot_switching_extension":
            if not input_video:
                gen_logger.add("❌ 请提供输入视频！")
                yield (None, "❌ 请提供输入视频！", "", "", gen_logger.get_all())
                return
            input_video = maybe_download(input_video, os.path.join(_PROJECT_ROOT, "input_video"))
            gen_logger.add(f"📹 输入视频: {input_video}")

            gen_logger.add("📦 正在加载 Pipeline...")
            pipe = ShotSwitchingExtensionPipeline(
                model_path=model_path,
                device=device,
                use_usp=False,
                offload=use_offload,
                low_vram=use_low_vram,
            )
            yield (None, "⏳ Pipeline 已加载，开始生成...", "", "", gen_logger.get_all())

            gen_logger.add("⚙️  正在生成视频...")
            yield (None, "⏳ 正在生成视频，请耐心等待...", "", "", gen_logger.get_all())
            video_out = pipe.extend_video(input_video, prompt, duration, seed, resolution=resolution)

        # ---- 任务 3: 参考图生成视频 ----
        elif task_type == "reference_to_video":
            if not ref_imgs:
                gen_logger.add("❌ 请提供至少一张参考图！")
                yield (None, "❌ 请提供至少一张参考图！", "", "", gen_logger.get_all())
                return

            if isinstance(ref_imgs, list):
                ref_img_paths = [maybe_download(p, os.path.join(_PROJECT_ROOT, "ref_imgs")) for p in ref_imgs if p]
            else:
                ref_img_paths = [maybe_download(ref_imgs, os.path.join(_PROJECT_ROOT, "ref_imgs"))]

            if not ref_img_paths:
                gen_logger.add("❌ 参考图无效！")
                yield (None, "❌ 参考图无效！", "", "", gen_logger.get_all())
                return

            gen_logger.add(f"🖼️  参考图数量: {len(ref_img_paths)}")
            ref_images = [load_image(p) for p in ref_img_paths]

            gen_logger.add("📦 正在加载 Pipeline...")
            pipe = ReferenceToVideoPipeline(
                model_path=model_path,
                device=device,
                use_usp=False,
                offload=use_offload,
                low_vram=use_low_vram,
            )
            yield (None, "⏳ Pipeline 已加载，开始生成...", "", "", gen_logger.get_all())

            gen_logger.add("⚙️  正在生成视频...")
            yield (None, "⏳ 正在生成视频，请耐心等待...", "", "", gen_logger.get_all())
            video_out = pipe.generate_video(ref_images, prompt, duration, seed, resolution=resolution)

        # ---- 任务 4: 数字人说话视频 ----
        elif task_type == "talking_avatar":
            if not input_image:
                gen_logger.add("❌ 请提供人物肖像图片！")
                yield (None, "❌ 请提供人物肖像图片！", "", "", gen_logger.get_all())
                return
            if not input_audio:
                gen_logger.add("❌ 请提供驱动音频！")
                yield (None, "❌ 请提供驱动音频！", "", "", gen_logger.get_all())
                return

            input_image = maybe_download(input_image, os.path.join(_PROJECT_ROOT, "input_image"))
            input_audio = maybe_download(input_audio, os.path.join(_PROJECT_ROOT, "input_audio"))
            gen_logger.add(f"👤 输入图片: {input_image}")
            gen_logger.add(f"🎵 输入音频: {input_audio}")

            config = WAN_CONFIGS["talking-avatar-19B"]
            gen_logger.add("📦 正在加载 Pipeline...")
            pipe = TalkingAvatarPipeline(
                config=config,
                model_path=model_path,
                device_id=gpu_id,
                rank=0,
                use_usp=False,
                offload=use_offload,
                low_vram=use_low_vram,
            )
            yield (None, "⏳ Pipeline 已加载，预处理音频...", "", "", gen_logger.get_all())

            input_data = {
                "prompt": prompt,
                "cond_image": input_image,
                "cond_audio": {"person1": input_audio},
            }
            gen_logger.add("🔊 预处理音频...")
            input_data, _ = preprocess_audio(model_path, input_data, os.path.join(_PROJECT_ROOT, "processed_audio"))

            # 数字人只支持 480P 和 720P，将 540P 自动映射为 480P
            avatar_resolution = "480P" if resolution == "540P" else resolution
            if resolution == "540P":
                gen_logger.add("⚠️  数字人不支持 540P，自动切换为 480P")

            kwargs = {
                "input_data": input_data,
                "size_buckget": avatar_resolution,
                "motion_frame": 5,
                "frame_num": 81,
                "drop_frame": 12,
                "shift": 11,
                "text_guide_scale": float(text_guide_scale),
                "audio_guide_scale": float(audio_guide_scale),
                "seed": seed,
                "sampling_steps": int(sampling_steps),
                "max_frames_num": 5000,
            }
            if negative_prompt:
                kwargs["n_prompt"] = negative_prompt
            gen_logger.add("⚙️  正在生成视频...")
            yield (None, "⏳ 正在生成视频，请耐心等待...", "", "", gen_logger.get_all())
            video_out = pipe.generate(**kwargs)

        else:
            gen_logger.add(f"❌ 无效的任务类型: {task_type}")
            yield (None, f"❌ 无效的任务类型: {task_type}", "", "", gen_logger.get_all())
            return

        # 保存视频
        save_dir = os.path.join(RESULT_DIR, task_type)
        os.makedirs(save_dir, exist_ok=True)

        current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        video_out_file = f"{seed}_{current_time}.mp4"
        output_path = os.path.join(save_dir, video_out_file)

        fps = int(output_fps)
        gen_logger.add(f"💾 保存视频到: {output_path}")
        imageio.mimwrite(
            output_path,
            video_out,
            fps=fps,
            quality=8,
            output_params=["-loglevel", "error"],
        )

        # 数字人任务：合并音频
        final_path = output_path
        if task_type == "talking_avatar":
            video_with_audio_path = os.path.join(save_dir, video_out_file.replace(".mp4", "_with_audio.mp4"))
            audio_path = kwargs["input_data"]["video_audio"]
            cmd = f'ffmpeg -y -i "{output_path}" -i "{audio_path}" -map 0:v -map 1:a -c:v copy -shortest "{video_with_audio_path}"'
            try:
                subprocess.run(cmd, shell=True, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                final_path = video_with_audio_path
                os.remove(output_path)
                gen_logger.add(f"🎵 已合并音频: {video_with_audio_path}")
            except Exception as e:
                gen_logger.add(f"⚠️  音频合并失败: {e}")

        elapsed = time.time() - start_time
        gen_logger.add(f"✅ 生成完成！耗时: {format_time(elapsed)}")

        # 最终 yield - 返回完整结果
        yield (
            final_path,
            f"✅ 生成成功！耗时 {format_time(elapsed)}",
            f"{elapsed:.1f}秒",
            final_path,
            gen_logger.get_all(),
        )

    except Exception as e:
        elapsed = time.time() - start_time
        error_msg = f"❌ 生成失败: {str(e)}"
        gen_logger.add(error_msg)
        import traceback
        gen_logger.add(traceback.format_exc())

        yield (
            None,
            error_msg,
            f"{elapsed:.1f}秒",
            "",
            gen_logger.get_all(),
        )

    finally:
        # 停止日志捕获
        gen_logger.stop_capture()


# ============================================================
# Gradio 界面构建 (兼容 Gradio 6.x - 单显卡优化版)
# ============================================================

# 全局 CSS 样式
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
"""

def create_interface():
    """创建 Gradio 界面"""

    # 检测可用 GPU
    available_gpus = get_available_gpus()
    gpu_choices = [f"GPU {g['id']}: {g['name']} ({g['memory']})" for g in available_gpus]
    default_gpu = gpu_choices[0] if gpu_choices else "GPU 0: CUDA Unavailable"

    with gr.Blocks(title="SkyReels-V3 视频生成平台") as demo:

        # ---- 标题区域 ----
        gr.Markdown("# 🎬 SkyReels-V3 视频生成平台", elem_classes=["header-title"])
        gr.Markdown("多模态视频生成模型 - Web 管理控制界面 (单显卡优化版)", elem_classes=["header-subtitle"])

        # GPU 信息展示
        if available_gpus:
            gpu_info_text = " | ".join([f"GPU {g['id']}: {g['name']} ({g['memory']})" for g in available_gpus])
            gr.Markdown(f"💻 **检测到 {len(available_gpus)} 张显卡**: {gpu_info_text}", elem_classes=["gpu-info"])
        else:
            gr.Markdown("⚠️ **未检测到 CUDA 显卡**，请检查 GPU 驱动和 CUDA 配置", elem_classes=["gpu-info"])

        with gr.Row():
            # ===== 左侧：控制面板 =====
            with gr.Column(scale=1):
                gr.Markdown("### ⚙️ 控制面板")

                # 任务类型选择
                task_type = gr.Radio(
                    choices=[
                        "🖼️ 参考图生成视频",
                        "🎬 单镜头视频扩展",
                        "🎥 镜头切换扩展",
                        "🗣️ 数字人说话视频",
                    ],
                    value="🖼️ 参考图生成视频",
                    label="🎯 选择任务类型",
                )

                # 任务描述（动态显示）
                task_desc = gr.Markdown(elem_classes=["task-desc"])

                # ---- GPU 选择 ----
                gr.Markdown("#### 🖥️ 显卡选择")
                gpu_select = gr.Dropdown(
                    choices=gpu_choices if gpu_choices else [default_gpu],
                    value=default_gpu if gpu_choices else None,
                    label="选择运行显卡",
                    interactive=True,
                )
                gr.Markdown("*💡 选择用于视频生成的显卡，多卡用户可指定使用哪一张*")

                # ---- 通用参数 ----
                gr.Markdown("#### 📝 通用参数")

                prompt = gr.Textbox(
                    label="文字提示词",
                    lines=3,
                    placeholder="描述你想要的视频内容...",
                )
                gr.Markdown("*💡 详细的提示词有助于生成更准确的结果*")

                with gr.Row():
                    duration = gr.Slider(
                        minimum=5, maximum=30, step=5, value=5,
                        label="⏱️ 视频时长 (秒)",
                    )
                    resolution = gr.Dropdown(
                        choices=["720P", "540P", "480P"],
                        value="720P",
                        label="📐 输出分辨率",
                    )
                gr.Markdown("*💡 单镜头扩展: 5-30秒 | 镜头切换: 2-5秒 | 显存不足可降低分辨率*")

                with gr.Row():
                    seed = gr.Number(
                        label="🎲 随机种子",
                        value=42,
                        precision=0,  # 不允许小数
                    )
                    random_seed_btn = gr.Button("🎰 随机种子", variant="secondary")
                gr.Markdown("*💡 固定种子可复现结果，0 或负数表示随机*")

                # ---- 性能选项 ----
                gr.Markdown("#### 💻 性能选项")

                with gr.Row():
                    use_offload = gr.Checkbox(
                        label="启用模型卸载 (Offload)",
                        value=False,
                    )
                    use_low_vram = gr.Checkbox(
                        label="低显存模式 (Low VRAM)",
                        value=False,
                    )
                gr.Markdown("*💡 Offload: 32GB显存建议关闭以提速 | Low VRAM: FP8量化适合<24GB显存*")

                # ---- 任务特定输入 ----
                gr.Markdown("#### 📂 任务输入")

                # 视频扩展输入 - 使用 visible 控制显示/隐藏
                video_input_section = gr.Group(visible=False)
                with video_input_section:
                    gr.Markdown("📹 **视频扩展输入** (单镜头/镜头切换)")
                    gr.Markdown("上传要扩展的视频文件或输入URL")
                    input_video = gr.Video(label="输入视频", format="mp4")
                    input_video_url = gr.Textbox(
                        label="或输入视频 URL",
                        placeholder="https://example.com/video.mp4",
                    )

                # 参考图输入
                ref_img_section = gr.Group(visible=True)
                with ref_img_section:
                    gr.Markdown("🖼️ **参考图输入** (参考图生成视频)")
                    gr.Markdown("上传 1-4 张参考图（人物肖像、物体、背景图片）")
                    ref_img_upload = gr.Files(
                        label="上传参考图 (1-4张)",
                        file_types=["image"],
                        type="filepath",
                    )
                    ref_img_urls = gr.Textbox(
                        label="或输入参考图 URL (多张用逗号分隔)",
                        placeholder="https://example.com/img1.png,https://example.com/img2.png",
                    )

                # 数字人输入
                avatar_section = gr.Group(visible=False)
                with avatar_section:
                    gr.Markdown("👤 **数字人输入** (说话视频)")
                    gr.Markdown("上传人物肖像图片和驱动音频")
                    input_image = gr.Image(label="人物肖像图片", type="filepath")
                    input_audio = gr.Audio(label="驱动音频", type="filepath")

                    # 数字人高级参数
                    gr.Markdown("#### 🎙️ 数字人生成参数")
                    with gr.Row():
                        sampling_steps = gr.Slider(
                            minimum=1, maximum=10, step=1, value=4,
                            label="📊 采样步数",
                        )
                        output_fps = gr.Slider(
                            minimum=15, maximum=30, step=1, value=25,
                            label="🎬 输出帧率 (FPS)",
                        )
                    gr.Markdown("*💡 采样步数：1-10，越高质量越好但越慢 | 帧率：数字人推荐25fps*")

                    with gr.Row():
                        text_guide_scale = gr.Slider(
                            minimum=0.1, maximum=5.0, step=0.1, value=1.0,
                            label="📝 文本引导强度",
                        )
                        audio_guide_scale = gr.Slider(
                            minimum=0.1, maximum=5.0, step=0.1, value=1.0,
                            label="🎵 音频引导强度",
                        )
                    gr.Markdown("*💡 文本引导：控制提示词影响力 | 音频引导：控制口型准确度*")

                # 模型路径覆盖（高级选项）
                with gr.Accordion("🔧 高级选项", open=False):
                    model_id_override = gr.Textbox(
                        label="自定义模型路径",
                        placeholder="留空使用默认模型",
                    )
                    gr.Markdown("*💡 可指定本地模型路径或 HuggingFace 模型 ID*")

                    negative_prompt = gr.Textbox(
                        label="负向提示词",
                        lines=2,
                        placeholder="描述不希望在视频中出现的元素... (留空使用默认负向提示词)",
                    )
                    gr.Markdown("*💡 负向提示词：描述不希望在生成结果中出现的元素*")

                # 生成按钮
                generate_btn = gr.Button("🚀 开始生成", variant="primary", size="lg")

            # ===== 右侧：输出区域 =====
            with gr.Column(scale=1):
                gr.Markdown("### 📺 输出区域")

                # 视频输出
                video_output = gr.Video(label="生成结果", format="mp4")

                # 状态消息
                status_text = gr.Textbox(label="状态", interactive=False, lines=2)

                # 日志输出 - 添加实时日志样式
                gr.Markdown("### 📋 实时运行日志")
                log_output = gr.Textbox(
                    label="日志 (实时更新)",
                    lines=15,
                    max_lines=30,
                    interactive=False,
                    elem_classes=["log-box"],
                )

                # 统计信息
                with gr.Row():
                    gen_time = gr.Textbox(label="⏱️ 耗时", interactive=False)
                    output_path_text = gr.Textbox(label="📁 输出路径", interactive=False)

        # ---- 事件处理 ----

        # 任务类型映射
        task_map = {
            "🖼️ 参考图生成视频": "reference_to_video",
            "🎬 单镜头视频扩展": "single_shot_extension",
            "🎥 镜头切换扩展": "shot_switching_extension",
            "🗣️ 数字人说话视频": "talking_avatar",
        }

        def update_task_info(task_display):
            """更新任务描述"""
            task_key = task_map.get(task_display, "reference_to_video")
            info = TASK_INFO[task_key]
            return f"**{info['icon']} {info['name']}**\n\n{info['description']}"

        def update_visibility(task_display):
            """根据任务类型显示/隐藏相关输入"""
            task_key = task_map.get(task_display, "reference_to_video")
            if task_key in ["single_shot_extension", "shot_switching_extension"]:
                if task_key == "single_shot_extension":
                    dur_update = gr.Slider(minimum=5, maximum=30, step=5, value=5)
                else:
                    # 镜头切换扩展支持 2-5 秒 (SHOT_NUM_CONDITION_FRAMES_MAP: {2,3,4,5})
                    dur_update = gr.Slider(minimum=2, maximum=5, step=1, value=5)
                return (
                    gr.Group(visible=True),
                    gr.Group(visible=False),
                    gr.Group(visible=False),
                    dur_update,
                )
            elif task_key == "reference_to_video":
                return (
                    gr.Group(visible=False),
                    gr.Group(visible=True),
                    gr.Group(visible=False),
                    gr.Slider(minimum=5, maximum=30, step=5, value=5),
                )
            elif task_key == "talking_avatar":
                return (
                    gr.Group(visible=False),
                    gr.Group(visible=False),
                    gr.Group(visible=True),
                    gr.Slider(minimum=5, maximum=30, step=5, value=5),
                )

        def set_default_prompt(task_display):
            """设置默认提示词"""
            task_key = task_map.get(task_display, "reference_to_video")
            prompts = {
                "single_shot_extension": "延续当前场景，保持人物动作和环境的自然连贯。",
                "shot_switching_extension": "[ZOOM_IN_CUT] 镜头推近，聚焦到人物面部特写，保持场景氛围一致。",
                "reference_to_video": "描述场景中的动作和氛围，保持参考图中人物/物体的一致性。",
                "talking_avatar": "A person is speaking confidently. Use a static shot.",
            }
            return prompts.get(task_key, "")

        def extract_gpu_id(gpu_str):
            """从 GPU 选择字符串中提取 GPU ID"""
            if gpu_str and gpu_str.startswith("GPU "):
                try:
                    return int(gpu_str.split(":")[0].replace("GPU ", ""))
                except (ValueError, IndexError):
                    return 0
            return 0

        def run_with_logging_generator(
            task_type, prompt, duration, resolution, seed,
            use_offload, use_low_vram, gpu_select_value,
            input_video, ref_imgs, input_image, input_audio, model_id_override,
            input_video_url, ref_img_urls,
            sampling_steps, text_guide_scale, audio_guide_scale,
            negative_prompt, output_fps,
        ):
            """
            Generator 包装函数 - 实现实时日志 + 进度输出
            将实际生成放到后台线程，主线程定期 yield 日志更新到 Gradio UI
            """
            # 转换任务显示名为内部键
            task_key = task_map.get(task_type, "reference_to_video")

            # 提取 GPU ID
            gpu_id = extract_gpu_id(gpu_select_value)

            # 确定实际使用的输入
            actual_video = input_video or input_video_url
            actual_ref_imgs = ref_imgs if ref_imgs else (
                [u.strip() for u in ref_img_urls.split(",") if u.strip()] if ref_img_urls else None
            )

            # 参数校验与修正
            # seed 必须为正整数，0 或负数表示随机
            seed_value = int(seed) if seed and int(seed) > 0 else 0
            # 数字人专属参数：非数字人任务时使用默认值
            if task_key != "talking_avatar":
                sampling_steps = 4
                text_guide_scale = 1.0
                audio_guide_scale = 1.0
                output_fps = 24  # 非数字人任务固定24fps

            # ---- 将实际生成放到后台线程执行 ----
            import queue as queue_module

            result_queue = queue_module.Queue(maxsize=1)

            def _run_in_background():
                """在后台线程中运行完整的生成流程"""
                try:
                    # 消费 inner generator 的所有 yield，取最后一个（最终结果）
                    final_result = None
                    for result in run_generation_generator(
                        task_type=task_key,
                        prompt=prompt,
                        duration=int(duration),
                        resolution=resolution,
                        seed=seed_value,
                        use_offload=use_offload,
                        use_low_vram=use_low_vram,
                        gpu_id=gpu_id,
                        input_video=actual_video,
                        ref_imgs=actual_ref_imgs,
                        input_image=input_image,
                        input_audio=input_audio,
                        model_id_override=model_id_override or None,
                        sampling_steps=sampling_steps,
                        text_guide_scale=text_guide_scale,
                        audio_guide_scale=audio_guide_scale,
                        negative_prompt=negative_prompt,
                        output_fps=output_fps,
                    ):
                        final_result = result
                    result_queue.put(("ok", final_result))
                except Exception as e:
                    result_queue.put(("error", str(e)))

            bg_thread = threading.Thread(target=_run_in_background, daemon=True)
            bg_thread.start()

            # ---- 主线程：定期 yield 日志更新，等待后台完成 ----
            last_log_len = 0
            try:
                while True:
                    # 非阻塞检查结果
                    try:
                        status, result = result_queue.get_nowait()
                        # result = (video_path, status_msg, elapsed, output_path, logs)
                        yield (result[0], result[1], result[2], result[3], result[4])
                        return
                    except queue_module.Empty:
                        pass

                    # 有新日志就 yield 更新
                    current_log = gen_logger.get_all()
                    if len(current_log) > last_log_len:
                        last_log_len = len(current_log)
                        # yield (video, status, elapsed, output_path, logs)
                        yield (None, None, None, None, current_log)

                    time.sleep(1.0)

            except GeneratorExit:
                # Gradio 用户取消了，等待后台线程自然结束（daemon 线程会随主进程退出）
                pass

        # 绑定事件
        task_type.change(
            fn=update_task_info,
            inputs=[task_type],
            outputs=[task_desc],
        )
        task_type.change(
            fn=update_visibility,
            inputs=[task_type],
            outputs=[video_input_section, ref_img_section, avatar_section, duration],
        )
        task_type.change(
            fn=set_default_prompt,
            inputs=[task_type],
            outputs=[prompt],
        )

        random_seed_btn.click(
            fn=generate_seed,
            outputs=[seed],
        )

        generate_btn.click(
            fn=run_with_logging_generator,
            inputs=[
                task_type, prompt, duration, resolution, seed,
                use_offload, use_low_vram, gpu_select,
                input_video, ref_img_upload, input_image, input_audio, model_id_override,
                input_video_url, ref_img_urls,
                sampling_steps, text_guide_scale, audio_guide_scale,
                negative_prompt, output_fps,
            ],
            outputs=[video_output, status_text, gen_time, output_path_text, log_output],
        )

        # 初始化默认任务描述
        demo.load(
            fn=update_task_info,
            inputs=[task_type],
            outputs=[task_desc],
        )

        # ---- 页脚版权信息 ----
        gr.Markdown(
            '<div style="text-align:center;color:#999;font-size:0.85em;margin-top:20px;">'
            'Powered by <a href="https://github.com/zhj2300380/SkyReels-V3" target="_blank">SkyReels-V3</a> · '
            '© 2026'
            '</div>',
            elem_classes=["footer"],
        )

    return demo


# ============================================================
# 主入口
# ============================================================

if __name__ == "__main__":
    # 解析命令行参数：python app.py [端口号]
    import argparse
    parser = argparse.ArgumentParser(description="SkyReels-V3 Web 管理控制界面")
    parser.add_argument(
        "port",
        type=int,
        nargs="?",
        default=7860,
        help="Web 服务端口号 (默认: 7860)",
    )
    args = parser.parse_args()

    demo = create_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=False,
        css=custom_css,
        theme=gr.themes.Soft(),
    )
