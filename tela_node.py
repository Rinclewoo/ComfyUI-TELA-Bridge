"""ComfyUI bridge node for the local sfumato TELA CLI (pi-H3 / MiniMax-H3).

TELA is a native C++/CUDA engine driven by a command line. This node:
  1. receives ComfyUI IMAGE / AUDIO tensors,
  2. writes them to temporary files on disk,
  3. calls ``tela render`` with pi-H3 flags,
  4. decodes the produced mp4 back into ComfyUI IMAGE + AUDIO tensors.

No model weights are downloaded or duplicated; TELA reads the same ComfyUI
model folder through the COMFYUI_MODELS environment variable.
"""

import base64
import io
import json
import os
import queue
import re
import subprocess
import tempfile
import threading
import time
import uuid

import numpy as np
import torch
from PIL import Image

try:
    import folder_paths
except Exception:  # pragma: no cover - only when imported outside ComfyUI
    folder_paths = None

try:
    from . import tela_env, tela_native_graph
except ImportError:  # pragma: no cover - direct import outside package
    import tela_env
    import tela_native_graph

TELA_EXE = tela_env.find_tela_exe()
TELA_MODELS = tela_env.tela_models()
COMFYUI_MODELS = tela_env.comfyui_models()
TELA_CACHE = tela_env.tela_cache()
OUTPUT_DIR = tela_env.tela_output(TELA_EXE)
SCRATCH = os.path.join(TELA_CACHE, "tela_bridge")
# Create this file to abort a running TELA render immediately (one-shot).
STOP_FILE = os.path.join(SCRATCH, "STOP.txt")

DEFAULT_CHECKPOINT = os.path.join(
    COMFYUI_MODELS, "diffusion_models", "MinimaxH3",
    "minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors",
)
DEFAULT_DWD_ADAPTER = os.path.join(
    COMFYUI_MODELS, "loras", "minimax_h3", "pi_h3_4step_dwd_adapter_int8_convrot.safetensors"
)

ASSET_ROOTS = {
    "auto": [
        os.path.join(COMFYUI_MODELS, "diffusion_models"),
        os.path.join(TELA_MODELS, "diffusion_models"),
        os.path.join(COMFYUI_MODELS, "text_encoders"),
        os.path.join(COMFYUI_MODELS, "vae"),
        os.path.join(COMFYUI_MODELS, "loras"),
    ],
    "checkpoint": [
        os.path.join(TELA_MODELS, "diffusion_models"),
        os.path.join(COMFYUI_MODELS, "diffusion_models"),
    ],
    "clip": [os.path.join(COMFYUI_MODELS, "text_encoders")],
    "text_encoder": [os.path.join(COMFYUI_MODELS, "text_encoders")],
    "vae": [os.path.join(COMFYUI_MODELS, "vae")],
    "lora": [os.path.join(COMFYUI_MODELS, "loras")],
    "dwd_adapter": [os.path.join(COMFYUI_MODELS, "loras")],
    "image": [tela_env.comfyui_input(COMFYUI_MODELS)],
    "audio": [tela_env.comfyui_input(COMFYUI_MODELS)],
    "video": [tela_env.comfyui_input(COMFYUI_MODELS)],
}

# Mirror ComfyUI's extra_model_paths.yaml directories (e.g. E:/ComfyUI_models/models)
# so TELA can resolve models newly downloaded to the secondary drive too.
# ComfyUI's own folders stay first in each list to preserve existing priority.
if folder_paths is not None:
    try:
        _folder_map = getattr(folder_paths, "folder_names_and_paths", {})
        _kind_to_folders = {
            "checkpoint": ("checkpoints",),
            "clip": ("text_encoders", "clip"),
            "text_encoder": ("text_encoders", "clip"),
            "vae": ("vae",),
            "lora": ("loras",),
            "dwd_adapter": ("loras",),
        }
        for _kind, _fkeys in _kind_to_folders.items():
            _roots = ASSET_ROOTS.get(_kind)
            if _roots is None:
                continue
            for _fk in _fkeys:
                for _p in _folder_map.get(_fk, ([], None))[0]:
                    _ap = os.path.abspath(_p)
                    if _ap not in _roots:
                        _roots.append(_ap)
        _extra_roots = []
        for _paths, _exts in _folder_map.values():
            for _p in _paths:
                _ap = os.path.abspath(_p)
                if _ap not in _extra_roots:
                    _extra_roots.append(_ap)
        ASSET_ROOTS["auto"] = list(dict.fromkeys(
            ASSET_ROOTS["auto"]
            + [_p for _p in _extra_roots if os.path.isdir(_p)]
        ))
    except Exception:
        pass

PASS_THROUGH_PATHS = {"", "auto", "none", "off"}


def _normalize_size(size):
    """Accept '608x1056', '608 x 1056', '0.92mp' -> TELA-safe string."""
    s = str(size).strip().lower()
    s = re.sub(r"\s+", "", s)
    if re.fullmatch(r"\d+x\d+", s):
        return s
    if re.fullmatch(r"\d*\.?\d+mp", s):
        return s
    raise RuntimeError("Invalid size %r; use WxH (e.g. 608x1056) or <float>mp" % size)


def _resolve_asset_path(name, kind="auto", root=""):
    """Turn a ComfyUI loader filename / relative path into an absolute path.

    The original CLIPLoader / VAELoader / LoraLoaderModelOnly nodes expose only
    a filename widget. WidgetToString reads that value, and this helper maps it
    to the model file TELA can open. Absolute paths are left alone.
    """
    n = str(name or "").strip().strip('"')
    if n.lower() in PASS_THROUGH_PATHS:
        return n
    if os.path.isabs(n):
        return os.path.normpath(n)
    if kind in ("image", "audio", "video") and folder_paths is not None:
        try:
            abs_path = folder_paths.get_absolute_path(n)
            if abs_path and os.path.isfile(abs_path):
                return os.path.normpath(abs_path)
        except Exception:
            pass

    rel = n.replace("/", os.sep).replace("\\", os.sep)
    search_roots = []
    if root and root.strip():
        search_roots.append(root.strip())
    search_roots.extend(ASSET_ROOTS.get(kind, ASSET_ROOTS["auto"]))

    for r in search_roots:
        candidate = os.path.normpath(os.path.join(r, rel))
        if os.path.isfile(candidate):
            return candidate
        candidate2 = os.path.normpath(os.path.join(r, os.path.basename(rel)))
        if os.path.isfile(candidate2):
            return candidate2

    base = os.path.basename(rel).lower()
    for r in search_roots:
        if not os.path.isdir(r):
            continue
        for dp, _dn, fn in os.walk(r):
            for f in fn:
                if f.lower() == base:
                    return os.path.normpath(os.path.join(dp, f))

    raise RuntimeError(
        "Model file not found: %s (kind=%s, searched: %s)"
        % (name, kind, ", ".join(search_roots))
    )


def _parse_lora_specs(value):
    """Split one STRING widget into repeatable TELA --lora specs.

    Accepts a single spec, several specs separated by '|' or newline, and
    the special words none/auto/off (which mean: no extra LoRA).
    """
    s = str(value or "").strip()
    if not s or s.lower() in ("none", "off", "auto"):
        return []
    parts = re.split(r"[|\r\n]+", s)
    out = []
    for p in parts:
        p = p.strip()
        if p and p.lower() not in ("none", "off", "auto"):
            out.append(p)
    return out


def _save_image(image, path):
    """ComfyUI IMAGE [B,H,W,C] float 0..1 -> first frame PNG."""
    from PIL import Image

    arr = image[0].detach().cpu().numpy()
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)
    return path


def _save_audio(audio, path, target_sr=32000):
    """ComfyUI AUDIO dict -> 32k stereo WAV (what TELA expects)."""
    import soundfile as sf

    wav = audio["waveform"].detach().cpu().float()
    sr = int(audio.get("sample_rate", 32000))
    if wav.ndim == 3:
        wav = wav[0]
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    # [C,T] -> [T,C]
    data = wav.transpose(0, 1).numpy()
    if sr != target_sr:
        n = int(round(data.shape[0] * target_sr / sr))
        idx = np.linspace(0, data.shape[0] - 1, n).astype(np.int64)
        data = data[idx]
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    sf.write(path, data, target_sr)
    return path


def _save_video(images, path, fps=24):
    """ComfyUI IMAGE [B,H,W,C] frame sequence -> H.264 mp4 for --ref."""
    import imageio

    writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=7, macro_block_size=1)
    try:
        for frame in images:
            arr = frame.detach().cpu().numpy()
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            writer.append_data(arr)
    finally:
        writer.close()
    return path


def _probe_dimensions(path):
    """Return (width, height) of the first video stream via ffprobe JSON."""
    cmd = [
        tela_env.find_media_tool("ffprobe"),
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "json",
        path,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError("ffprobe failed: " + r.stderr[:300])
    data = json.loads(r.stdout)
    streams = data.get("streams") or []
    if not streams:
        raise RuntimeError("ffprobe found no video stream in " + path)
    w = int(streams[0]["width"])
    h = int(streams[0]["height"])
    return w, h


def _decode_video(path):
    """Decode mp4 -> ComfyUI IMAGE [1,H,W,C] float 0..1."""
    w, h = _probe_dimensions(path)

    cmd = [
        tela_env.find_media_tool("ffmpeg"),
        "-v", "error",
        "-i", path,
        "-map", "0:v:0",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-",
    ]
    r = subprocess.run(cmd, capture_output=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg decode failed: " + r.stderr.decode("utf-8", "replace")[:500])
    raw = r.stdout
    stride = w * h * 3
    n = len(raw) // stride
    if n == 0:
        raise RuntimeError("no video frames decoded")
    arr = np.frombuffer(raw[: n * stride], dtype=np.uint8).reshape(n, h, w, 3)
    return torch.frombuffer(bytearray(arr.tobytes()), dtype=torch.uint8).reshape(n, h, w, 3).float() / 255.0


def _decode_audio(path):
    """Decode mp4 audio -> ComfyUI AUDIO dict at 32 kHz stereo."""
    cmd = [
        tela_env.find_media_tool("ffmpeg"),
        "-v", "error",
        "-i", path,
        "-map", "0:a:0",
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-ac", "2",
        "-ar", "32000",
        "-",
    ]
    r = subprocess.run(cmd, capture_output=True, timeout=300)
    if r.returncode != 0 or len(r.stdout) < 4:
        return None
    data = np.frombuffer(r.stdout, dtype="<f4").reshape(-1, 2).T.copy()
    return {"waveform": torch.from_numpy(data).unsqueeze(0), "sample_rate": 32000}


_QUEUE_END = object()
_QUEUE_EMPTY = object()
_PROGRESS_KEYS = ("ready in", "LoRAs", "weights", "render ", "stages ", "[tela:perf]", "clip i=")


def _send_live_preview(data=None, state=None, width=0, height=0):
    """Push a live render preview frame or state to the ComfyUI frontend."""
    try:
        from server import PromptServer
        ps = PromptServer.instance
        if ps is None:
            return
        payload = {"state": state} if state else {"image": data, "w": width, "h": height}
        ps.send_sync("tela_live_preview", payload)
    except Exception:
        pass


class _KittyPreviewDecoder:
    """Decode TELA's live Kitty Graphics preview frames (f=24 RGB) from stderr."""

    APC_START = b"\x1b_G"
    APC_END = b"\x1b\\"

    def __init__(self, emit, min_interval=0.2, max_frames=0):
        self.emit = emit
        self.min_interval = min_interval
        self.max_frames = max(0, int(max_frames or 0))
        self.emitted = 0
        self.buf = b""
        self.frags = {}
        self.last_id = "0"
        self.last_emit = 0.0

    def feed(self, chunk):
        self.buf += chunk
        while True:
            s = self.buf.find(self.APC_START)
            if s < 0:
                tail = self.buf[-8:]
                cut = tail.rfind(b"\x1b")
                self.buf = tail[cut:] if cut >= 0 else b""
                return
            start = s + len(self.APC_START)
            e = self.buf.find(self.APC_END, start)
            if e < 0:
                self.buf = self.buf[s:]
                if len(self.buf) > 8 * 1024 * 1024:
                    self.buf = b""
                return
            apc = self.buf[start:e]
            self.buf = self.buf[e + 2:]
            self._handle(apc)

    def _handle(self, apc):
        params_b, sep, payload = apc.partition(b";")
        if not sep or not payload:
            return
        try:
            params = dict(
                kv.split("=", 1)
                for kv in params_b.decode("ascii").split(",")
                if "=" in kv
            )
        except Exception:
            return
        try:
            part = base64.b64decode(payload + b"=" * (-len(payload) % 4))
        except Exception:
            return
        # Kitty continuation chunks carry only m=1/m=0 and omit i; they belong
        # to the most recently started image id.
        img_id = params.get("i", self.last_id)
        if "i" in params:
            self.last_id = img_id
        frag = self.frags.get(img_id)
        if frag is None:
            frag = {"params": params, "data": bytearray()}
            self.frags[img_id] = frag
        frag["data"].extend(part)
        if params.get("m", "0") != "0":
            return
        self.frags.pop(img_id, None)
        p = frag["params"]
        try:
            w = int(p.get("s", 0))
            h = int(p.get("v", 0))
            f = int(p.get("f", 24))
        except Exception:
            return
        raw = bytes(frag["data"])
        if w <= 0 or h <= 0 or f != 24 or len(raw) < w * h * 3:
            return
        if self.max_frames and self.emitted >= self.max_frames:
            return
        now = time.time()
        if now - self.last_emit < self.min_interval:
            return
        try:
            img = Image.frombytes("RGB", (w, h), raw[:w * h * 3])
            bio = io.BytesIO()
            img.save(bio, format="JPEG", quality=78)
            b64 = base64.b64encode(bio.getvalue()).decode("ascii")
            self.last_emit = now
            self.emitted += 1
            self.emit("data:image/jpeg;base64," + b64, w, h)
        except Exception:
            pass


def _comfy_mm():
    try:
        import comfy.model_management as mm
        return mm
    except Exception:
        return None


def _terminate_process_tree(proc):
    """Kill tela.exe and any child processes so GPU/VRAM is released at once."""
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                timeout=15,
            )
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _total_steps_from_cmd(cmd):
    """Sum --steps (supports split specs like '2+2')."""
    total = 0
    for i, a in enumerate(cmd):
        if a == "--steps" and i + 1 < len(cmd):
            try:
                total += sum(int(float(x)) for x in str(cmd[i + 1]).split("+") if x.strip())
            except ValueError:
                pass
    return total


def _match_dwd_adapter_for_steps(path, steps):
    """Pick the pi-H3 1.5 2step/4step DWD adapter matching the actual step count.

    In Video VAE overlay mode (``--lora <DWD adapter>``), a step/adapter
    mismatch (e.g. 2step adapter with 4 total steps) produces a strong green
    color cast and over-sharpened contrast. The DWD head decoder is tolerant,
    but the Video VAE overlay is not, so always pair by step count.
    """
    if not path:
        return path
    p = str(path)
    low = p.lower()
    want = "4step" if int(steps or 0) > 2 else "2step"
    other = "2step" if want == "4step" else "4step"
    if other in low and want not in low:
        idx = low.find(other)
        cand = p[:idx] + want + p[idx + len(other):]
        if os.path.isfile(cand):
            return cand
    return p


def _windowed_compatible_cmd(cmd, dwd_adapter, video_vae, target_size=None):
    """Rebuild a DWD command for TELA's windowed (long-clip) renderer.

    TELA's ``render_windowed`` cannot use the DWD head decoder, but the pi-H3
    DWD weights still work as an ``adapter_overlay`` via ``--lora``. Decode then
    falls back to the Video VAE (fp16 when available). TELA also forbids split
    ``--latent-upscaler`` with context windowing, so when ``target_size`` is
    given the split lift is dropped and ``--size`` becomes the full target size.
    Short single-pass clips keep the original DWD head + split path.
    """
    out = []
    i = 0
    while i < len(cmd):
        a = cmd[i]
        if a in ("--dwd-adapter", "--latent-upscaler") or (
            a == "--quant"
            and i + 1 < len(cmd)
            and str(cmd[i + 1]).startswith("vae-video-dec=")
        ):
            i += 2
            continue
        if a == "--size" and target_size:
            out += [a, target_size]
            i += 2
            continue
        if (
            a == "--lora"
            and i + 1 < len(cmd)
            and str(cmd[i + 1]).strip().lower() in ("none", "off", "")
        ):
            i += 2
            continue
        out.append(a)
        i += 1
    ins = []
    if video_vae and "int8" not in os.path.basename(str(video_vae)).lower():
        ins += ["--quant", "vae-video-dec=fp16"]
    if dwd_adapter:
        steps = _total_steps_from_cmd(out)
        matched = _match_dwd_adapter_for_steps(dwd_adapter, steps)
        if matched != dwd_adapter:
            print(
                "[TELA] windowed fallback: DWD adapter matched to %d steps -> %s"
                % (steps, os.path.basename(matched)),
                flush=True,
            )
        ins += ["--lora", matched]
    if "--quant" in out:
        j = out.index("--quant")
        while j + 1 < len(out) and out[j] == "--quant":
            j += 2
    else:
        j = out.index("render") + 1 if "render" in out else 1
    out[j:j] = ins
    return out


def _run_tela_interruptible(cmd, env, log_path, preview_fps=6, preview_frames=0):
    """Run tela with live progress, ComfyUI Stop button and STOP.txt support.

    ComfyUI's Stop button only sets ``comfy.model_management.interrupt_processing``;
    a blocking ``subprocess.run`` never observes it. Here we poll that flag (and
    the one-shot STOP.txt file) while streaming stdout, kill the whole process
    tree on abort, then raise ComfyUI's InterruptProcessingException so the job
    is marked Interrupted cleanly instead of leaving a zombie GPU process.
    """
    mm = _comfy_mm()
    _send_live_preview(state="start")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
        env=env,
        creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0),
    )
    q = queue.Queue()
    # Follow the requested preview fps: 0.9/fps leaves headroom above the
    # throttle so e.g. fps=24 is not capped at the old 5 fps (0.2s) limit.
    min_interval = max(0.0, 0.9 / max(1, int(preview_fps)))
    decoder = _KittyPreviewDecoder(
        lambda data, w, h: _send_live_preview(data=data, width=w, height=h),
        min_interval=min_interval,
        max_frames=preview_frames,
    )
    ansi_re = re.compile(rb"\x1b_[^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[[0-9;?]*[ -/]*[@-~]")

    def _reader():
        try:
            pending = b""
            while True:
                chunk = proc.stdout.read(65536)
                if not chunk:
                    break
                decoder.feed(chunk)
                clean = ansi_re.sub(b"", chunk)
                pending += clean
                parts = pending.split(b"\n")
                pending = parts.pop()
                for ln in parts:
                    q.put(ln.replace(b"\r", b"").decode("utf-8", "replace"))
            if pending.strip():
                q.put(pending.replace(b"\r", b"").decode("utf-8", "replace"))
            decoder.frags.clear()
        except Exception as e:
            q.put("[TELA reader error] %s\n" % e)
        finally:
            q.put(_QUEUE_END)

    threading.Thread(target=_reader, daemon=True).start()

    lines = []
    reason = None
    eof = False
    exited_at = None
    while True:
        try:
            item = q.get(timeout=0.25)
        except queue.Empty:
            item = _QUEUE_EMPTY

        if item is _QUEUE_END:
            # Sticky EOF: the reader puts this exactly once. If proc.poll() is
            # still None at this moment, consuming the token without latching
            # would leave the loop polling an empty queue forever.
            eof = True
            item = _QUEUE_EMPTY
        elif item is not _QUEUE_EMPTY:
            lines.append(item)
            if any(k in item for k in _PROGRESS_KEYS):
                print("[TELA] " + item.rstrip(), flush=True)

        if mm is not None and mm.processing_interrupted():
            reason = "ComfyUI Stop"
        elif os.path.isfile(STOP_FILE):
            reason = "STOP.txt"
            try:
                os.remove(STOP_FILE)
            except Exception:
                pass

        if reason:
            if proc.poll() is None:
                print("[TELA] interrupted by %s; killing process tree (pid=%s)" % (reason, proc.pid), flush=True)
                _terminate_process_tree(proc)
            else:
                print("[TELA] interrupted by %s (process already exited)" % reason, flush=True)
            try:
                proc.wait(timeout=15)
            except Exception:
                pass
            break

        if eof:
            try:
                proc.wait(timeout=30)
            except Exception:
                if proc.poll() is None:
                    _terminate_process_tree(proc)
            break

        if proc.poll() is not None:
            # Safety net: process exited but stdout EOF was never delivered.
            if exited_at is None:
                exited_at = time.time()
            elif time.time() - exited_at > 5.0:
                break
        else:
            exited_at = None

    _send_live_preview(state="end")
    stdout = "".join(lines)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("CMD:\n" + " ".join(cmd) + "\n\nSTDOUT:\n" + stdout)
        if reason:
            f.write("\n\nINTERRUPTED: " + reason + "\n")

    if reason and mm is not None:
        mm.interrupt_current_processing(True)
        mm.throw_exception_if_processing_interrupted()
    return proc.returncode, stdout, log_path


SAMPLER_INPUT_TYPES = {
    "required": {
        "noise": ("NOISE",),
        "guider": ("GUIDER",),
        "sampler": ("SAMPLER",),
        "sigmas": ("SIGMAS",),
        "latent_image": ("LATENT",),
    },
    "optional": {
        "decode_mode": ("STRING", {"forceInput": True}),
        "tela_exe": ("STRING", {"forceInput": True}),
    },
    "hidden": {
        "PROMPT": "PROMPT",
        "UNIQUE_ID": "UNIQUE_ID",
    },
}


class TelaPiH3Render:
    """Drop-in SamplerCustomAdvanced replacement powered by local TELA.

    Standard 5-socket sampler interface (noise / guider / sampler / sigmas /
    latent_image), zero widgets.  Every model, CLIP, VAE, LoRA, prompt,
    reference media and sampling parameter is resolved from the native ComfyUI
    graph via hidden PROMPT / UNIQUE_ID, so this single node can be lifted out
    and paired with pi-H3 or any other H3 acceleration workflow.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return SAMPLER_INPUT_TYPES

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("images", "audio", "video_path")
    FUNCTION = "sample"
    CATEGORY = "TELA"
    DESCRIPTION = (
        "TELA 通用极简采样器（SamplerCustomAdvanced 同款 5 输入，0 widget）。"
        "所有模型/CLIP/VAE/LoRA/提示词/参考素材/采样参数从原生 ComfyUI 图反查，"
        "可单独拿出来配 pi-H3 或其他加速方案。可选 decode_mode 输入接 TELA/参数 "
        "「解码模式」节点：auto（有 pi-H3 DWD 适配器走 DWD，否则走 Video VAE）/ "
        "dwd / video_vae，不连线默认 auto；可选 tela_exe 输入用于临时覆盖 "
        "TELA 可执行文件（默认按 TELA_EXE/TELA_BIN→PATH→常见目录自动发现）。"
        "支持停止按钮终止 tela.exe 与生成中实时预览。"
    )

    def sample(self, noise, guider, sampler, sigmas, latent_image, PROMPT=None, UNIQUE_ID=None,
               decode_mode=None, tela_exe=None):
        kw = {}
        if decode_mode is not None:
            kw["decode_mode"] = decode_mode
        if tela_exe is not None:
            kw["tela_exe"] = tela_exe
        return self._sample(PROMPT, UNIQUE_ID, two_stage=False, kwargs=(kw or None))

    @staticmethod
    def _effective_setting(prompt, ins, key, default=None):
        """Resolve a two-stage widget, including Primitive* nodes connected to it."""
        val = ins.get(key)
        if tela_native_graph._is_link(val):
            src = (prompt or {}).get(tela_native_graph._link_id(val))
            if not isinstance(src, dict):
                return default
            s_ins = src.get("inputs") or {}
            for k in ("value", key):
                if k in s_ins and not tela_native_graph._is_link(s_ins[k]):
                    return s_ins[k]
            if isinstance(src.get("widgets_values"), list) and src["widgets_values"]:
                return src["widgets_values"][0]
            return default
        return val if val is not None else default

    def _two_stage_widgets(self, prompt):
        """Read two-stage step + high-res memory-saving widgets from the native graph."""
        out = {}
        for node in (prompt or {}).values():
            if not isinstance(node, dict):
                continue
            if node.get("class_type") not in (
                "H3SelfLiftDualStageSampler",
                "TelaPiH3TwoStageSampler",
                "TelaShadowSelfLift",
            ):
                continue
            ins = node.get("inputs", {}) or {}
            for key in (
                "transition_step", "highres_extra_steps", "lowres_scale",
                "upscaler_model", "highres_tiling",
                "highres_tiling_mode", "highres_token_chunk",
                "highres_weight_cache_gb", "hard_reset", "aimdo_headroom_gb",
            ):
                if key in ins:
                    out[key] = self._effective_setting(prompt, ins, key)
        return out

    def _two_stage_params(self, prompt):
        """Legacy 3-tuple view of the two-stage step/tiling settings."""
        w = self._two_stage_widgets(prompt)
        return w.get("transition_step"), w.get("highres_extra_steps"), w.get("highres_tiling")

    @staticmethod
    def _vram_budget_mib(headroom_gb, cache_gb=0.0):
        """Translate the reference flow's headroom into a TELA --vram-budget."""
        try:
            import torch
            if torch.cuda.is_available():
                total_mib = torch.cuda.get_device_properties(0).total_memory // (1024 * 1024)
            else:
                return None
        except Exception:
            return None
        headroom_mib = max(0.0, float(headroom_gb or 0.0)) * 1024
        # The weight cache lives inside the VRAM planner; do not double-subtract it.
        budget = int(total_mib - headroom_mib)
        return max(3072, min(int(total_mib), budget))

    @staticmethod
    def _host_ram_state():
        """Return (total_gb, available_gb) of host RAM on Windows, else (None, None)."""
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            m = MEMORYSTATUSEX()
            m.dwLength = ctypes.sizeof(m)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return None, None
            return m.ullTotalPhys / 1024 ** 3, m.ullAvailPhys / 1024 ** 3
        except Exception:
            return None, None

    @classmethod
    def _auto_ram_budget_gb(cls):
        """Clamp reported RAM so TELA's ~12.5% reserve fits in actually free RAM."""
        total_gb, avail_gb = cls._host_ram_state()
        if not total_gb or not avail_gb:
            return None
        # Default reserve is ~12.5% of reported total. Cap the reported total
        # at ~4x available RAM so the reserve stays <= half of what is free.
        budget = int(min(total_gb, max(6.0, avail_gb * 4)))
        return budget if budget < total_gb - 1 else None

    def _sample(self, PROMPT, UNIQUE_ID, two_stage=False, kwargs=None):
        prompt_graph = PROMPT if isinstance(PROMPT, dict) else {}
        native = tela_native_graph.resolve_native_sampling(
            prompt_graph, UNIQUE_ID, _resolve_asset_path
        )

        prompt_text = str(native.get("prompt") or "").strip()
        if not prompt_text:
            raise RuntimeError(
                "No prompt found upstream of TELA sampler; connect TE_prompt_text / "
                "MiniMaxH3ReferenceToVideo as in the reference workflow."
            )

        sampler_name = str(native.get("sampler") or "piflow")
        steps = int(native.get("steps") or 4)
        cfg = float(native.get("cfg") if native.get("cfg") is not None else 1.0)
        shift = str(native.get("shift") or "12/3")
        seed = int(native.get("seed") if native.get("seed") is not None else 0)
        size = _normalize_size(native.get("size") or "1280x736")
        target_size = size
        frames = int(native.get("frames") or 0)
        checkpoint = native.get("checkpoint") or DEFAULT_CHECKPOINT
        text_encoder = native.get("text_encoder")
        video_vae = native.get("video_vae")
        lora_specs = _parse_lora_specs(native.get("lora"))

        knots = ""
        kw = kwargs or {}

        override_exe = kw.get("tela_exe")
        exe = tela_env.find_tela_exe(override_exe)
        if not exe:
            raise RuntimeError(
                "tela.exe not found (override=%r). Set TELA_EXE / TELA_BIN, "
                "add TELA to PATH, or connect a valid path to the sampler's "
                "tela_exe input." % override_exe
            )
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        os.makedirs(SCRATCH, exist_ok=True)
        os.makedirs(TELA_MODELS, exist_ok=True)
        os.makedirs(TELA_CACHE, exist_ok=True)

        # Decode pipeline is an explicit choice, never forced by the sampler:
        #   auto      -> DWD when the graph carries a pi-H3 DWD adapter, else Video VAE
        #   dwd       -> force DWD (falls back to bundled 4-step DWD adapter)
        #   video_vae -> force normal Video VAE decoding even inside a pi-H3 graph
        decode_mode = str(kw.get("decode_mode") or "auto").strip().lower()
        if decode_mode not in ("auto", "dwd", "video_vae"):
            decode_mode = "auto"
        dwd_found = bool(native.get("dwd_adapter"))
        use_dwd = decode_mode == "dwd" or (decode_mode == "auto" and dwd_found)
        pipeline = "dwd" if use_dwd else "video_vae"
        if use_dwd:
            cfg = 1.0
        dwd_adapter = (native.get("dwd_adapter") or DEFAULT_DWD_ADAPTER) if use_dwd else None
        if kw.get("seed") is not None:
            try:
                seed = int(kw["seed"])
            except (TypeError, ValueError):
                pass
        stage_widgets = {}
        latent_upscaler = ""
        if two_stage:
            # True two-stage SelfLift: low-res prefix at --size, learned latent
            # lift to the target resolution, then high-res refinement steps.
            # Driven by the reference H3SelfLiftDualStageSampler widgets.
            stage_widgets = self._two_stage_widgets(prompt_graph)
            low_steps = stage_widgets.get("transition_step")
            extra_steps = stage_widgets.get("highres_extra_steps")
            if kw.get("transition_step") is not None:
                low_steps = int(kw["transition_step"])
            if kw.get("highres_extra_steps") is not None:
                extra_steps = int(kw["highres_extra_steps"])
            # Widget semantics (matching the workflow labels):
            #   728 total steps = low steps (733) + high steps (default)
            #   731 highres_extra_steps = extra high-res refinement steps on top
            # so 总步数4/低采2 runs true 2+2. The old formula ignored the total
            # and used max(1, extra) as the high-res steps, which turned
            # 低采2/高采2 (extra=0) into 2+1 (--steps 3) silently.
            total_steps = max(1, int(steps))
            extra = max(0, int(0 if extra_steps is None else extra_steps))
            s1 = max(1, int(2 if low_steps is None else low_steps))
            s2 = max(1, total_steps - s1) + extra
            try:
                tw, th = (int(v) for v in str(size).lower().split("x")[:2])
            except (TypeError, ValueError):
                tw, th = 1376, 768
            scale = float(stage_widgets.get("lowres_scale") or 0.5)
            scale = min(1.0, max(0.25, scale))
            lw = max(32, int(round(tw * scale / 32)) * 32)
            lh = max(32, int(round(th * scale / 32)) * 32)
            if lw >= tw or lh >= th:
                lw = max(32, int(round(tw * 0.5 / 32)) * 32)
                lh = max(32, int(round(th * 0.5 / 32)) * 32)
            target_size = "%dx%d" % (tw, th)
            size = "%dx%d" % (lw, lh)
            steps = s1 + s2
            # TELA split mode uses :S1+S2:size=WxH instead of --knots.
            # Verified compatible with --dwd-adapter on v0.5.26.
            knots = ""
            upscaler = str(
                stage_widgets.get("upscaler_model")
                or "minimax_h3_latent_upscaler_3d_fp16_V2.safetensors"
            ).strip()
            if not upscaler or upscaler.lower() in ("none", "off"):
                upscaler = "minimax_h3_latent_upscaler_3d_fp16_V2.safetensors"
            latent_upscaler = "%s:%d+%d:size=%dx%d" % (
                os.path.basename(upscaler.replace("/", os.sep)), s1, s2, tw, th
            )

        # Keep the DWD adapter paired with the actual total step count: the
        # workflow's adapter subgraph picks 4step from 总步数 (728), while the
        # two-stage split above may produce a different real total.
        if use_dwd and dwd_adapter:
            matched = _match_dwd_adapter_for_steps(dwd_adapter, steps)
            if matched != dwd_adapter:
                print(
                    "[TELA] DWD adapter matched to %d steps -> %s"
                    % (steps, os.path.basename(matched)),
                    flush=True,
                )
                dwd_adapter = matched

        work = os.path.join(SCRATCH, uuid.uuid4().hex[:12])
        os.makedirs(work, exist_ok=True)
        prompt_file = os.path.join(work, "prompt.txt")
        with open(prompt_file, "w", encoding="utf-8") as f:
            f.write(prompt_text)

        cmd = [
            exe,
            "render",
            "--checkpoint", checkpoint,
            "--quant", "dit=int8",
            "--quant", "text=auto",
            "--sampler", sampler_name,
        ]
        if text_encoder and text_encoder.lower() not in ("auto", "", "none"):
            cmd += ["--text-encoder", text_encoder]
        if video_vae and video_vae.lower() not in ("auto", "", "none"):
            cmd += ["--video-vae", video_vae]
        cmd += [
            "--steps", str(steps),
            "--shift", shift,
            "--cfg", str(cfg),
            "--size", size,
            "--frames", str(frames),
            "--seed", str(seed),
            "--spark", "on",
            "--prompt", "@" + prompt_file,
        ]
        if knots:
            cmd += ["--knots", knots]
        if latent_upscaler:
            cmd += ["--latent-upscaler", latent_upscaler]

        # ComfyUI keeps the H3 text encoder / diffusion weights resident in
        # host RAM while TELA (a separate process) renders and decodes. Nothing
        # downstream of this sampler uses those weights, so unload them here to
        # reclaim host RAM before measuring the budget and spawning tela.exe;
        # otherwise long clips can be rejected at decode for low host-RAM
        # headroom (e.g. "h3 decoded video frames: needs 0.37 GiB host RAM").
        _mm = _comfy_mm()
        if _mm is not None:
            try:
                _mm.unload_all_models()
                _mm.soft_empty_cache(force=True)
            except Exception:
                pass
        try:
            import gc as _gc
            _gc.collect()
        except Exception:
            pass

        # ComfyUI shares host RAM with tela.exe. Clamp TELA's reported RAM when
        # free memory cannot cover its default ~12.5% reserve.
        ram_budget = self._auto_ram_budget_gb()
        if ram_budget:
            cmd += ["--ram-budget", "%dgb" % ram_budget]

        # High-res memory-saving switch (#754 -> highres_tiling) mapped to native
        # TELA VRAM knobs. Off = zero change to the sampling knobs above.
        if two_stage and bool(stage_widgets.get("highres_tiling")):
            try:
                chunk = int(float(stage_widgets.get("highres_token_chunk", 4096)))
                chunk = max(256, min(16384, (chunk // 64) * 64))
                cmd += ["--qkv-chunk", str(chunk)]
            except (TypeError, ValueError):
                pass
            budget = self._vram_budget_mib(stage_widgets.get("aimdo_headroom_gb", 1.5))
            if budget:
                cmd += ["--vram-budget", "%dmib" % budget]
            # H3 text refiner in host RAM needs ~1.5 GiB free; skip when tight.
            _, avail_gb = self._host_ram_state()
            if avail_gb is None or avail_gb >= 8.0:
                cmd += ["--refiner-residency", "host"]

        if use_dwd:
            cmd += ["--dwd-adapter", dwd_adapter]
        else:
            # An explicit fp16 VAE path cannot be combined with int8 decoder
            # quant (TELA would look for a missing *_int8_convrot.safetensors).
            if not (video_vae and "int8" not in os.path.basename(video_vae).lower()):
                cmd += ["--quant", "vae-video-dec=int8"]

        if lora_specs:
            for spec in lora_specs:
                cmd += ["--lora", spec]
        else:
            cmd += ["--lora", "none"]

        # Reference media resolved from the native MiniMaxH3ReferenceToVideo graph.
        ref_images = [p for p in (native.get("ref_images") or []) if p]
        ref_audios = [p for p in (native.get("ref_audios") or []) if p]
        ref_video = native.get("ref_video")

        if ref_images:
            cmd += ["--first-frame", ref_images[0]]
            for p in ref_images:
                cmd += ["--ref", p]
        if ref_video:
            cmd += ["--ref", ref_video]

        cmd += ["--audio", "generate"]
        for p in ref_audios:
            cmd += ["--audio", p]

        pv = tela_native_graph.resolve_preview_settings(prompt_graph)
        env_preview = os.environ.get("TELA_BRIDGE_LIVE_PREVIEW", "1").lower()
        if env_preview in ("0", "off", "false", "none"):
            preview = "off"
        else:
            preview = ("on:fps=%d" % pv["fps"]) if pv["on"] else "off"
        if preview != "off":
            cmd += ["--preview", preview, "--preview-scale", "1.0"]

        stamp = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        # By default TELA's mp4 is only an intermediate file: write it into the
        # per-run scratch dir and remove it after decoding into ComfyUI tensors,
        # so the finished video lives only in ComfyUI/output (via SaveVideo).
        # Set TELA_KEEP_OUTPUT=1 to restore the legacy <tela-root>/output copy.
        keep_tela_copy = os.environ.get("TELA_KEEP_OUTPUT", "0").lower() in ("1", "true", "yes", "on")
        out = os.path.join(OUTPUT_DIR if keep_tela_copy else work,
                           "tela_pih3_%s.mp4" % stamp)
        cmd += ["-o", out]

        env = os.environ.copy()
        env["TELA_MODELS"] = TELA_MODELS
        env["COMFYUI_MODELS"] = COMFYUI_MODELS
        env["TELA_CACHE"] = TELA_CACHE
        env["TELA_PREVIEW_PROTO"] = "kitty"
        env["TELA_OFFLINE"] = "1"
        env["PATH"] = os.path.dirname(exe) + os.pathsep + env.get("PATH", "")

        def _run_tela_with_87_retry(tela_cmd, log_path):
            # TELA 0.5.26 startup race: PreviewHud re-binds stderr (fd 2) on the
            # main thread while the async input loader spawns ffprobe using a
            # PROC_THREAD_ATTRIBUTE_HANDLE_LIST built from GetStdHandle(STD_ERROR).
            # If that handle is closed in between, CreateProcessW fails with
            # ERROR_INVALID_PARAMETER (87) before any real work is done, so an
            # immediate retry is safe.
            rc_, out_, lp_ = _run_tela_interruptible(
                tela_cmd, env, log_path,
                preview_fps=pv["fps"],
                preview_frames=(pv["frames"] if preview != "off" else 0),
            )
            for attempt in range(1, 3):
                if rc_ == 0 or "CreateProcessW failed (win32 error 87)" not in (out_ or ""):
                    break
                print("[TELA] startup race hit CreateProcessW 87; retrying (%d/2)" % attempt, flush=True)
                rc_, out_, lp_ = _run_tela_interruptible(
                    tela_cmd, env, remap_log(log_path, attempt),
                    preview_fps=pv["fps"],
                    preview_frames=(pv["frames"] if preview != "off" else 0),
                )
            return rc_, out_, lp_

        def remap_log(base_log, attempt):
            root, ext = os.path.splitext(base_log)
            return "%s.retry%d%s" % (root, attempt, ext)

        log = os.path.join(work, "tela.log")
        rc, stdout, log = _run_tela_with_87_retry(cmd, log)
        # Long clips make TELA auto-switch to render_windowed, which cannot use
        # the DWD head decoder or split latent-upscaler. Retry once keeping the
        # pi-H3 DWD weights as an adapter_overlay LoRA with Video VAE decode,
        # at the full target resolution when a split lift had to be dropped.
        win_err = ("does not support --dwd-adapter" in (stdout or "")) or (
            "cannot run with context windowing" in (stdout or "")
        )
        if rc != 0 and use_dwd and win_err:
            fallback = _windowed_compatible_cmd(
                cmd, dwd_adapter, video_vae,
                target_size=(target_size if latent_upscaler else None),
            )
            rc, stdout, log = _run_tela_with_87_retry(
                fallback, os.path.join(work, "tela.windowed.log"))
        if rc != 0 or not os.path.isfile(out):
            raise RuntimeError(
                "tela render failed (rc=%s). Log: %s\n%s"
                % (rc, log, stdout[-1200:])
            )

        images_out = _decode_video(out)
        audio_out = _decode_audio(out)
        if audio_out is None:
            audio_out = {
                "waveform": torch.zeros((1, 2, images_out.shape[0] * 1334), dtype=torch.float32),
                "sample_rate": 32000,
            }
        if not keep_tela_copy:
            try:
                os.remove(out)
            except OSError:
                pass
            out = ""
        return (images_out, audio_out, out)


def _two_stage_fallback_upscaler():
    """Upscaler combo for the built-in two-stage signature.

    Keeps the shipped workflow's default filename selectable even before the
    model is downloaded, plus any local latent-upscale models.
    """
    models = ["none", "minimax_h3_latent_upscaler_3d_fp16_V2.safetensors"]
    seen = set(models)
    roots = []
    try:
        if folder_paths is not None:
            roots.extend(folder_paths.get_folder_paths("latent_upscale_models") or [])
    except Exception:
        pass
    roots.append(os.path.join(COMFYUI_MODELS, "latent_upscale_models"))
    for root in roots:
        try:
            if os.path.isdir(root):
                for fn in sorted(os.listdir(root)):
                    if fn.lower().endswith(".safetensors") and fn not in seen:
                        seen.add(fn)
                        models.append(fn)
        except OSError:
            pass
    h3 = [m for m in models if "h3" in m.lower()]
    return (models, {"default": h3[0] if h3 else "none"})


def TWO_STAGE_FALLBACK_INPUT_TYPES():
    """Exact widget mirror of H3SelfLiftDualStageSampler.INPUT_TYPES().

    Field order must stay identical to ComfyUI-H3-SelfLift-DualStage/nodes.py,
    because workflow widgets_values are stored positionally.
    """
    return {
        "required": {
            "low_res_model": ("MODEL",),
            "positive": ("CONDITIONING",),
            "negative": ("CONDITIONING",),
            "vae": ("VAE",),
            "latent_image": ("LATENT",),
            "sampler": ("SAMPLER",),
            "sigmas": ("SIGMAS",),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "cfg": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
            "transition_step": ("INT", {"default": 6, "min": 1, "max": 10000}),
            "lowres_scale": ("FLOAT", {"default": 0.5, "min": 0.25, "max": 1.0, "step": 0.05}),
            "rho": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            "w_min": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
            "w_max": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            "upscaler_model": _two_stage_fallback_upscaler(),
        },
        "optional": {
            "high_res_model": ("MODEL",),
            "highres_tiling": ("BOOLEAN", {"default": False, "label_on": "高分辨率省显存：开启", "label_off": "高分辨率省显存：关闭"}),
            "tiling_mode": (["auto", "manual"], {"default": "auto"}),
            "tiling_tiles": ([2, 4, 6, 8], {"default": 2}),
            "tiling_axis": (["auto", "width", "height"], {"default": "auto"}),
            "highres_tiling_mode": (["spatial", "global_stream", "global", "global_ram"], {"default": "spatial"}),
            "highres_extra_steps": ("INT", {"default": 0, "min": 0, "max": 15, "step": 1}),
            "highres_sigma_spacing": (["cosine", "linear", "exponential"], {"default": "cosine"}),
            "highres_token_chunk": ("INT", {"default": 4096, "min": 128, "max": 16384, "step": 128}),
            "highres_weight_cache_gb": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 64.0, "step": 0.5}),
            "hard_reset": ("BOOLEAN", {"default": True, "label_on": "on", "label_off": "off"}),
            "aimdo_headroom_gb": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 8.0, "step": 0.25}),
            "decode_mode": ("STRING", {"forceInput": True}),
            "tela_exe": ("STRING", {"forceInput": True}),
        },
        "hidden": {"PROMPT": "PROMPT", "UNIQUE_ID": "UNIQUE_ID"},
    }


class TelaPiH3TwoStageSampler(TelaPiH3Render):
    """Drop-in replacement for H3SelfLiftDualStageSampler (reference two-stage wiring).

    Input signature mirrors H3SelfLiftDualStageSampler exactly, so the whole
    reference two-stage branch (transition_step / highres_extra_steps /
    highres_tiling / ...) plugs in without rewiring.  TELA executes a true
    two-stage SelfLift split: low-res prefix at --size, learned latent upscaler
    to the target size, then high-res refinement steps, still with DWD decode.
    """

    @classmethod
    def INPUT_TYPES(cls):
        # Self-contained signature: uses the built-in mirror of
        # H3SelfLiftDualStageSampler.INPUT_TYPES() instead of dynamically
        # looking up an external plugin. Field order matches the frozen
        # reference workflow positionally, so no third-party node package is
        # required to load or run the TELA two-stage sampler.
        return TWO_STAGE_FALLBACK_INPUT_TYPES()

    FUNCTION = "sample_two_stage"
    DESCRIPTION = (
        "TELA 二采极简采样器：输入签名与 H3SelfLiftDualStageSampler 完全一致，"
        "可直接顶替参考流二采节点；用 TELA --latent-upscaler 真两段潜空间放大"
        "（低采 → 放大 → 高采细化，保留 DWD 解码），其余参数由原生图反查。"
    )

    def sample_two_stage(self, **kwargs):
        PROMPT = kwargs.pop("PROMPT", None)
        UNIQUE_ID = kwargs.pop("UNIQUE_ID", None) or kwargs.pop("unique_id", None)
        return self._sample(PROMPT, UNIQUE_ID, two_stage=True, kwargs=kwargs)


class TelaStopSwitch:
    """Manual stop switch for a TELA render already in progress.

    ComfyUI's Stop button now interrupts TELA directly. This node is an extra
    hard switch: while TELA is running, right-click this node and run just this
    node with stop=True (it writes STOP.txt, which TELA polls every 0.25s).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "stop": ("BOOLEAN", {"default": False, "tooltip": "Write STOP.txt to abort the running TELA render"}),
                "clear": ("BOOLEAN", {"default": False, "tooltip": "Remove a leftover STOP.txt"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)
    FUNCTION = "apply"
    CATEGORY = "TELA"
    DESCRIPTION = (
        "External stop switch. During a render, run this node alone with stop=True "
        "to kill tela.exe immediately; clear=True removes a leftover stop file."
    )

    def apply(self, stop, clear):
        os.makedirs(SCRATCH, exist_ok=True)
        if stop:
            with open(STOP_FILE, "w", encoding="utf-8") as f:
                f.write("stop\n")
            return ("STOP requested: " + STOP_FILE,)
        if clear:
            try:
                os.remove(STOP_FILE)
            except FileNotFoundError:
                pass
            return ("cleared",)
        return ("idle",)


class TelaLivePreview:
    """Standalone live preview panel for a TELA render in progress.

    Keeps the TELA samplers widget-free: preview on/off and fps live here and
    are read by the sampler through the hidden prompt graph. Link the
    sampler's ``video_path`` output (optional) so this node runs after it.
    Frames are decoded from TELA's Kitty preview stream by the backend and
    pushed into this node by ``web/tela_live_preview.js``.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "preview_on": ("BOOLEAN", {"default": True, "label_on": "预览开", "label_off": "预览关"}),
                "preview_fps": ("INT", {"default": 6, "min": 1, "max": 24, "step": 1, "tooltip": "生成中预览帧率（1-24）"}),
                "preview_frames": ("INT", {"default": 0, "min": 0, "max": 240, "step": 1, "tooltip": "最多推送预览帧数（0=不限）"}),
                "preview_width": ("INT", {
                    "default": 768, "min": 0, "max": 3840, "step": 16,
                    "tooltip": "预览窗口宽度 px（0=跟随节点宽度，可手动拖拽节点缩放）",
                }),
                "preview_height": ("INT", {
                    "default": 432, "min": 0, "max": 2160, "step": 16,
                    "tooltip": "预览画面高度 px（0=跟随节点高度，可手动拖拽节点缩放）",
                }),
            },
            "optional": {
                "video_path": ("STRING", {"forceInput": True}),
                "video_path_2": ("STRING", {"forceInput": True}),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "show"
    CATEGORY = "TELA"
    OUTPUT_NODE = True
    DESCRIPTION = (
        "TELA 生成中实时预览（独立节点）。preview_on / preview_fps(1-24) / "
        "preview_frames(0=不限) 控制实时预览；preview_width / preview_height "
        "设置预览显示分辨率（px，0=跟随节点大小），节点右下角可自由拖大。"
    )

    def show(self, preview_on=True, preview_fps=6, preview_frames=0,
             preview_width=768, preview_height=432, video_path=None, video_path_2=None):
        return {"ui": {}}


NODE_CLASS_MAPPINGS = {
    "TelaPiH3Render": TelaPiH3Render,
    "TelaPiH3TwoStageSampler": TelaPiH3TwoStageSampler,
    "TelaLivePreview": TelaLivePreview,
    "TelaStopSwitch": TelaStopSwitch,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TelaPiH3Render": "TELA 极简采样器 (单采)",
    "TelaPiH3TwoStageSampler": "TELA 极简采样器 (二采 SelfLift)",
    "TelaLivePreview": "TELA 实时预览 (生成中)",
    "TelaStopSwitch": "TELA 停止开关",
}
