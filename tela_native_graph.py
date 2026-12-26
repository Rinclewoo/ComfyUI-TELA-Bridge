"""Native ComfyUI graph support for the TELA pi-H3 bridge.

The TELA workflow reuses the exact node wiring of the reference flow
``▶MinimaxH3-piH3-1.5-省显存音频参考文武极速流``::

    UNETLoader -> Power Lora Loader (rgthree) -> pi-H3 Adapter (2 or 4 steps)
               -> MiniMaxH3SigmaShift -> SolAttnPatch -> ... -> BasicGuider
    CLIPLoader / VAELoader(video) / VAELoader(audio) / TE_prompt_text /
    LoadImage x8 + ImageScaleToMaxDimension / VHS_LoadVideo / LoadAudio x3 /
    ResolutionSelector / PrimitiveFloat + ComfyMathExpression
               -> MiniMaxH3ReferenceToVideo -> LATENT
    RandomNoise / BasicGuider / KSamplerSelect / pi-Flow Scheduler / LATENT
               -> TELA 极简采样器

TELA runs as a separate process, so weights/tensors loaded by ComfyUI cannot be
shared. ``install_shadow_handler`` therefore swaps only the upstream nodes of
the TELA sampler to tiny zero-VRAM "shadow" classes with identical output types.
The original widgets stay in ``PROMPT`` and are read back by
``resolve_native_sampling`` / ``resolve_from_prompt`` through ComfyUI's hidden
``PROMPT`` / ``UNIQUE_ID`` inputs.

Set ``TELA_BRIDGE_NATIVE_LOADERS=0`` to disable shadowing (real ComfyUI loaders
will then run and hold weights in VRAM).
"""

import math
import os
import re

try:
    from . import tela_env
except ImportError:  # pragma: no cover - direct import outside package
    import tela_env

SHADOW_ENV = "TELA_BRIDGE_NATIVE_LOADERS"

PI_H3_ADAPTER_TYPE = "e8a22803-eba2-4af0-93de-f4a1501162ae"

# original class_type -> (shadow class_type, output types)
# One distinct shadow class per original class_type: each shadow clones the
# exact INPUT_TYPES of its original so ComfyUI prompt validation never mixes
# widget signatures between different node types.
SHADOW_MAP = {
    "UNETLoader": ("TelaShadowUNETLoader", ("MODEL",)),
    "CheckpointLoaderSimple": ("TelaShadowCheckpointLoader", ("MODEL", "CLIP", "VAE")),
    "CLIPLoader": ("TelaShadowCLIPLoader", ("CLIP",)),
    "DualCLIPLoader": ("TelaShadowDualCLIPLoader", ("CLIP",)),
    "CLIPLoaderGGUF": ("TelaShadowCLIPLoaderGGUF", ("CLIP",)),
    "VAELoader": ("TelaShadowVAELoader", ("VAE",)),
    "VAELoaderKJ": ("TelaShadowVAELoaderKJ", ("VAE",)),
    "LoraLoader": ("TelaShadowLora", ("MODEL", "CLIP")),
    "LoraLoaderModelOnly": ("TelaShadowLoraModelOnly", ("MODEL",)),
    "LoraLoaderBypassModelOnly": ("TelaShadowLoraBypassModelOnly", ("MODEL",)),
    "Power Lora Loader (rgthree)": ("TelaShadowPowerLora", ("MODEL", "CLIP")),
    # Expanded pi-H3 adapter subgraph submissions include real adapter loader
    # nodes; shadow them too so ComfyUI never loads extra weights.
    "Load LakonLab Adapter": ("TelaShadowLakonAdapter", ("MODEL",)),
    # pi-H3 / reference-conditioning / sampling nodes: TELA reads their widgets
    # from PROMPT and does the work in its own process, so no ComfyUI VRAM needed.
    PI_H3_ADAPTER_TYPE: ("TelaShadowPiH3Adapter", ("INT", "FLOAT", "MODEL")),
    "MiniMaxH3SigmaShift": ("TelaShadowSigmaShift", ("MODEL",)),
    "SolAttnPatch": ("TelaShadowSolAttnPatch", ("MODEL",)),
    "MiniMaxLowVRAMAttention": ("TelaShadowLowVramAttn", ("MODEL",)),
    "MiniMaxChunkFeedForward": ("TelaShadowChunkFF", ("MODEL",)),
    "ModelPreviewOverrideKJ": ("TelaShadowPreviewOverride", ("MODEL",)),
    "ConditioningZeroOut": ("TelaShadowConditioningZeroOut", ("CONDITIONING",)),
    "MiniMaxH3ReferenceToVideo": ("TelaShadowRefToVideo", ("CONDITIONING", "LATENT")),
    "KSamplerSelect": ("TelaShadowKSamplerSelect", ("SAMPLER",)),
    "RandomNoise": ("TelaShadowRandomNoise", ("NOISE",)),
    "pi-Flow Scheduler": ("TelaShadowPiFlowScheduler", ("SIGMAS",)),
    "BasicGuider": ("TelaShadowBasicGuider", ("GUIDER",)),
    "H3SelfLiftDualStageSampler": ("TelaShadowSelfLift", ("LATENT",)),
    "SamplerCustomAdvanced": ("TelaShadowSamplerCustomAdvanced", ("LATENT", "LATENT")),
    "DWD Decode": ("TelaShadowDWDDecode", ("IMAGE",)),
    "VAEDecodeAudio": ("TelaShadowVAEDecodeAudio", ("AUDIO",)),
    # Media loaders: TELA resolves the file paths from PROMPT directly.
    "LoadImage": ("TelaShadowLoadImage", ("IMAGE", "MASK")),
    "ImageScaleToMaxDimension": ("TelaShadowImageScale", ("IMAGE",)),
    "LoadAudio": ("TelaShadowLoadAudio", ("AUDIO",)),
    "VHS_LoadVideo": ("TelaShadowVHSLoadVideo", ("IMAGE", "INT", "AUDIO", "VHS_VIDEOINFO")),
}

SHADOW_TO_ORIGINAL = {v[0]: k for k, v in SHADOW_MAP.items()}

CHECKPOINT_FIELDS = {
    "UNETLoader": "unet_name",
    "TelaShadowUNETLoader": "unet_name",
    "CheckpointLoaderSimple": "ckpt_name",
    "TelaShadowCheckpointLoader": "ckpt_name",
    "UnetLoaderGGUF": "unet_name",
}

CLIP_FIELDS = {
    "CLIPLoader": "clip_name",
    "TelaShadowCLIPLoader": "clip_name",
    "DualCLIPLoader": "clip_name1",
    "CLIPLoaderGGUF": "clip_name",
}

VAE_FIELDS = {
    "VAELoader": "vae_name",
    "TelaShadowVAELoader": "vae_name",
    "VAELoaderKJ": "vae_name",
}

LORA_TYPES = {
    "Power Lora Loader (rgthree)",
    "TelaShadowPowerLora",
    "LoraLoaderModelOnly",
    "TelaShadowLoraModelOnly",
    "LoraLoaderBypassModelOnly",
    "LoraLoader",
    "TelaShadowLora",
}

# Keys along which the shadow handler walks upstream from a TELA sampler node.
UPSTREAM_KEYS = (
    "model", "clip", "vae", "audio_vae", "guider", "conditioning", "latent_image",
    "noise", "sampler", "sigmas", "ref_images", "ref_audios", "ref_videos",
    "ref_video_audios", "image", "audio", "video",
)

ASPECT_RATIOS = {
    "1:1 (Square)": (1, 1),
    "2:3 (Portrait Photo)": (2, 3),
    "3:2 (Photo)": (3, 2),
    "3:4 (Portrait Standard)": (3, 4),
    "4:3 (Standard)": (4, 3),
    "9:16 (Portrait Widescreen)": (9, 16),
    "16:9 (Widescreen)": (16, 9),
    "21:9 (Ultrawide)": (21, 9),
}


def _make_shadow_class(class_name, outputs, original_cls=None):
    """Build a zero-VRAM placeholder node with the same output type signature."""
    n_out = len(outputs)

    def _types():
        if original_cls is not None:
            try:
                return original_cls.INPUT_TYPES()
            except Exception:
                pass
        return {
            "required": {},
            "optional": {
                "model": ("MODEL",), "clip": ("CLIP",), "vae": ("VAE",),
                "conditioning": ("CONDITIONING",), "latent_image": ("LATENT",),
                "noise": ("NOISE",), "sampler": ("SAMPLER",), "sigmas": ("SIGMAS",),
            },
        }

    class _ShadowNode:
        @classmethod
        def INPUT_TYPES(cls):
            return _types()

        RETURN_TYPES = outputs
        RETURN_NAMES = outputs
        FUNCTION = "passthrough"
        CATEGORY = "_TELA_INTERNAL"
        DESCRIPTION = "Internal zero-VRAM shadow node used by the TELA bridge."

        def passthrough(self, **kwargs):
            return (None,) * n_out

    _ShadowNode.__name__ = class_name
    _ShadowNode.__qualname__ = class_name
    return _ShadowNode


def _lookup_original_class(orig_name):
    try:
        import nodes
        return nodes.NODE_CLASS_MAPPINGS.get(orig_name)
    except Exception:
        return None


def build_shadow_classes():
    """Return NODE_CLASS_MAPPINGS entries for all shadow classes."""
    out = {}
    for shadow_name, outputs in {v[0]: v[1] for v in SHADOW_MAP.values()}.items():
        orig_name = SHADOW_TO_ORIGINAL.get(shadow_name)
        out[shadow_name] = _make_shadow_class(
            shadow_name, outputs, _lookup_original_class(orig_name)
        )
    return out


class PiH3AdapterCompat:
    """Reference-flow compatible ``pi-H3 Adapter (2 or 4 steps)`` node.

    The reference workflow uses comfy-core UUID ``e8a22803-eba2-4af0-93de-f4a1501162ae``.
    Registering this compatible implementation keeps the pi-H3 adapter as a
    separate, unmodified-looking workflow node (never baked into the TELA
    sampler) and passes its adapter filenames / step count to TELA via PROMPT.
    """

    @classmethod
    def INPUT_TYPES(cls):
        adapter_root = os.path.join(
            tela_env.comfyui_models(), "loras", "minimax_h3"
        )
        options = []
        if os.path.isdir(adapter_root):
            for f in sorted(os.listdir(adapter_root)):
                if "dwd_adapter" in f.lower() and f.lower().endswith(".safetensors"):
                    options.append(os.path.join("minimax_h3", f))
        if not options:
            options = [
                r"minimax_h3\pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors",
                r"minimax_h3\pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors",
            ]
        return {
            "required": {
                "model": ("MODEL",),
                "steps": ("INT", {"default": 4, "min": 1, "max": 64, "step": 1}),
                "2-step adapter": (options, {"default": options[0]}),
                "4-step adapter": (options, {"default": options[-1]}),
            }
        }

    RETURN_TYPES = ("INT", "FLOAT", "MODEL")
    RETURN_NAMES = ("steps", "max_raw_t", "output")
    FUNCTION = "apply"
    CATEGORY = "TELA/pi-H3"
    DESCRIPTION = (
        "Reference-flow pi-H3 DWD adapter (2 or 4 steps). Kept as an independent "
        "node; TELA reads the selected adapter from this node's PROMPT widget."
    )

    def apply(self, model, steps, **kwargs):
        steps = int(steps)
        # max_raw_t only feeds ComfyUI's pi-Flow Scheduler when shadowed.
        max_raw_t = 0.93 if steps <= 2 else 0.5
        return (steps, max_raw_t, model)


def _is_link(val):
    return (
        isinstance(val, (list, tuple))
        and len(val) == 2
        and isinstance(val[0], (str, int))
        and isinstance(val[1], int)
    )


def _link_id(val):
    return str(val[0])


def _shadow_enabled():
    return os.environ.get(SHADOW_ENV, "1").lower() not in ("0", "off", "false", "none")


def install_shadow_handler():
    """Replace upstream nodes feeding a TelaPiH3Render with zero-VRAM shadows."""
    if not _shadow_enabled():
        return
    try:
        from server import PromptServer
    except Exception:
        return

    server = PromptServer.instance
    if getattr(server, "_tela_shadow_installed", False):
        return

    def _handler(json_data):
        if not isinstance(json_data, dict):
            return json_data
        prompt = json_data.get("prompt")
        if not isinstance(prompt, dict):
            return json_data

        tela_nodes = [
            nid for nid, n in prompt.items()
            if isinstance(n, dict) and n.get("class_type") == "TelaPiH3Render"
        ]
        if not tela_nodes:
            return json_data

        # Copy the prompt first so resolution (which reads original widgets)
        # is never confused by shadow class_type swaps.
        json_data["prompt"] = dict(prompt)

        replace = set()
        stack = []
        for tid in tela_nodes:
            ins = prompt[tid].get("inputs", {}) or {}
            for key in ("model", "clip", "vae", "guider", "sampler", "sigmas", "noise", "latent_image"):
                if _is_link(ins.get(key)):
                    stack.append(_link_id(ins[key]))

        seen = set()
        while stack:
            nid = stack.pop()
            if nid in seen or nid not in prompt:
                continue
            seen.add(nid)
            node = prompt[nid]
            if not isinstance(node, dict):
                continue
            ctype = node.get("class_type")
            if ctype in SHADOW_MAP:
                replace.add(nid)
            ins = node.get("inputs", {}) or {}
            for key in UPSTREAM_KEYS:
                val = ins.get(key)
                if _is_link(val):
                    stack.append(_link_id(val))
                elif key.startswith("ref_images.") or key.startswith("ref_audios.") or key.startswith("ref_videos.") or key.startswith("ref_video_audios."):
                    if _is_link(val):
                        stack.append(_link_id(val))
            # Router / switch branches inside expanded subgraphs (the frontend
            # decomposes pi-H3 Adapter into Load LakonLab Adapter + ComfySwitchNode).
            for key in ("on_true", "on_false", "true", "false", "switch", "input", "input1", "input2"):
                val = ins.get(key)
                if _is_link(val):
                    stack.append(_link_id(val))
            # Dynamic COMFY_AUTOGROW_V3 inputs use dotted keys such as ref_images.ref_image_0.
            for key, val in ins.items():
                if "." in key and _is_link(val):
                    stack.append(_link_id(val))

        for nid in replace:
            orig = prompt[nid]["class_type"]
            json_data["prompt"][nid] = dict(prompt[nid])
            json_data["prompt"][nid]["class_type"] = SHADOW_MAP[orig][0]

        return json_data

    server.add_on_prompt_handler(_handler)
    server._tela_shadow_installed = True


def _extract_loras(node):
    """Return [(filename, strength)] from a LoRA node's prompt inputs."""
    ins = node.get("inputs", {}) or {}
    ctype = node.get("class_type")
    out = []

    if ctype in ("Power Lora Loader (rgthree)", "TelaShadowPowerLora"):
        for key in sorted(ins.keys()):
            if not key.lower().startswith("lora_"):
                continue
            val = ins[key]
            if not isinstance(val, dict):
                continue
            if not val.get("on"):
                continue
            name = val.get("lora")
            if not name:
                continue
            try:
                strength = float(val.get("strength", 1.0))
            except (TypeError, ValueError):
                strength = 1.0
            if strength != 0:
                out.append((name, strength))
    elif ctype in ("LoraLoaderModelOnly", "TelaShadowLoraModelOnly", "LoraLoaderBypassModelOnly", "LoraLoader", "TelaShadowLora"):
        name = ins.get("lora_name")
        if name:
            try:
                strength = float(ins.get("strength_model", ins.get("strength", 1.0)))
            except (TypeError, ValueError):
                strength = 1.0
            if strength != 0:
                out.append((name, strength))
    return out


def _walk_model_chain(prompt, start_id, seen=None):
    """DFS upstream of a MODEL link, returning (checkpoint, [(lora, strength)])."""
    if seen is None:
        seen = set()
    nid = str(start_id)
    if nid in seen or nid not in prompt:
        return None, []
    seen.add(nid)
    node = prompt[nid]
    if not isinstance(node, dict):
        return None, []
    ctype = node.get("class_type")
    ins = node.get("inputs", {}) or {}

    if ctype in CHECKPOINT_FIELDS:
        return ins.get(CHECKPOINT_FIELDS[ctype]), []

    if ctype in LORA_TYPES:
        ckpt, loras = (None, [])
        if _is_link(ins.get("model")):
            ckpt, loras = _walk_model_chain(prompt, _link_id(ins["model"]), seen)
        return ckpt, loras + _extract_loras(node)

    if _is_link(ins.get("model")):
        return _walk_model_chain(prompt, _link_id(ins["model"]), seen)

    # Generic pass-through branches: expanded adapter subgraphs end in a
    # ComfySwitchNode (on_true / on_false) or an adapter loader with "model".
    # Follow the routing links until a real model branch is found.
    for key in ("on_true", "on_false", "true", "false", "input", "input1", "input2"):
        if _is_link(ins.get(key)):
            ckpt, loras = _walk_model_chain(prompt, _link_id(ins[key]), seen)
            if ckpt:
                return ckpt, loras
    return None, []


def _resolve_int_value(prompt, val, depth=0):
    """Follow linked INT providers (Int / PrimitiveInt / expression links)."""
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return int(val)
    if depth > 10 or not _is_link(val):
        return None
    node = prompt.get(_link_id(val))
    if not isinstance(node, dict):
        return None
    ins = node.get("inputs") or {}
    for key in ("value", "int", "steps", "input", "a"):
        if key not in ins:
            continue
        v = ins[key]
        if _is_link(v):
            got = _resolve_int_value(prompt, v, depth + 1)
            if got is not None:
                return got
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            return int(v)
    return None


def _find_adapter_name(prompt, steps):
    """Pick the dwd adapter name from the (possibly expanded) prompt graph."""
    want4 = int(steps or 4) > 2
    names = []
    for n in prompt.values():
        if not isinstance(n, dict):
            continue
        ctype = str(n.get("class_type") or "")
        ins = n.get("inputs") or {}
        if ctype == "Load LakonLab Adapter" or "adapter" in ctype.lower():
            name = ins.get("adapter_name")
            if isinstance(name, str) and name.strip():
                names.append(name.strip())
    if not names:
        return None
    plausible = [n for n in names if "dwd" in n.lower() or "pi_h3" in n.lower() or "pi-h3" in n.lower()]
    pool = plausible or names
    for n in pool:
        low = n.lower()
        is4 = "4step" in low or "4-step" in low or "4_step" in low
        is2 = "2step" in low or "2-step" in low or "2_step" in low
        if want4 and is4:
            return n
        if (not want4) and is2:
            return n
    return pool[0]


def _find_asset(prompt, start_id, field_map, kind, resolve_fn):
    """DFS upstream of a CLIP / VAE link for the first matching loader."""
    seen = set()
    stack = [str(start_id)]
    while stack:
        nid = stack.pop()
        if nid in seen or nid not in prompt:
            continue
        seen.add(nid)
        node = prompt[nid]
        if not isinstance(node, dict):
            continue
        ctype = node.get("class_type")
        ins = node.get("inputs", {}) or {}
        if ctype in field_map and ins.get(field_map[ctype]):
            return resolve_fn(ins[field_map[ctype]], kind)
        for key in ("clip", "vae", "model"):
            if _is_link(ins.get(key)):
                stack.append(_link_id(ins[key]))
    return None


def resolve_from_prompt(prompt, unique_id, resolve_fn, fold="fold"):
    """Extract TELA asset specs from the native ComfyUI graph.

    Returns a dict with keys: checkpoint, text_encoder, video_vae,
    dwd_adapter, lora.  Entries not driven by connected loaders are ``None``.
    """
    if not isinstance(prompt, dict) or unique_id is None:
        return {}
    node = prompt.get(str(unique_id))
    if not isinstance(node, dict):
        return {}
    ins = node.get("inputs", {}) or {}

    result = {
        "checkpoint": None,
        "text_encoder": None,
        "video_vae": None,
        "dwd_adapter": None,
        "lora": None,
    }

    # Model chain: checkpoint + ordered LoRA stack. Start from guider.model when
    # the TELA sampler itself does not expose a MODEL socket.
    model_start = None
    if _is_link(ins.get("model")):
        model_start = _link_id(ins["model"])
    elif _is_link(ins.get("guider")):
        g = prompt.get(_link_id(ins["guider"]))
        if isinstance(g, dict) and _is_link((g.get("inputs") or {}).get("model")):
            model_start = _link_id(g["inputs"]["model"])
    if model_start:
        ckpt_name, loras = _walk_model_chain(prompt, model_start)
        if ckpt_name:
            result["checkpoint"] = resolve_fn(ckpt_name, "checkpoint")
        specs = []
        for lora_name, strength in loras:
            low = str(lora_name).lower()
            path = resolve_fn(lora_name, "lora")
            if not path:
                continue
            if "dwd_adapter" in low or "_dwd_" in low or "pi_h3_4step_dwd" in low:
                if result["dwd_adapter"] is None:
                    result["dwd_adapter"] = path
                continue
            specs.append("%s:%.4f:%s" % (path, strength, fold))
        result["lora"] = "|".join(specs) if specs else "none"

    # CLIP / VAE from direct sockets or from MiniMaxH3ReferenceToVideo.
    clip_start = _link_id(ins["clip"]) if _is_link(ins.get("clip")) else None
    vae_start = _link_id(ins["vae"]) if _is_link(ins.get("vae")) else None
    ref_node = _find_node_by_type_from_prompt(prompt, ins, "latent_image", "MiniMaxH3ReferenceToVideo")
    if ref_node:
        rif = ref_node.get("inputs", {}) or {}
        if not clip_start and _is_link(rif.get("clip")):
            clip_start = _link_id(rif["clip"])
        if not vae_start and _is_link(rif.get("vae")):
            vae_start = _link_id(rif["vae"])

    if clip_start:
        result["text_encoder"] = _find_asset(prompt, clip_start, CLIP_FIELDS, "clip", resolve_fn)
    if vae_start:
        result["video_vae"] = _find_asset(prompt, vae_start, VAE_FIELDS, "vae", resolve_fn)

    return result


def _find_node_by_type_from_prompt(prompt, ins, key, class_type):
    if not _is_link(ins.get(key)):
        return None
    seen = set()
    stack = [_link_id(ins[key])]
    while stack:
        nid = stack.pop()
        if nid in seen or nid not in prompt:
            continue
        seen.add(nid)
        node = prompt[nid]
        if not isinstance(node, dict):
            continue
        if node.get("class_type") == class_type or node.get("class_type") == "TelaShadowRefToVideo":
            return node
        for v in (node.get("inputs") or {}).values():
            if _is_link(v):
                stack.append(_link_id(v))
    return None


def _node_by_type(prompt, class_types, preferred_link=None):
    """Find the first node of one of ``class_types``, preferring an upstream link."""
    def _matches(n):
        return isinstance(n, dict) and n.get("class_type") in class_types

    if preferred_link and _is_link(preferred_link):
        seen = set()
        stack = [_link_id(preferred_link)]
        while stack:
            nid = stack.pop()
            if nid in seen or nid not in prompt:
                continue
            seen.add(nid)
            node = prompt[nid]
            if _matches(node):
                return node
            for v in (node.get("inputs") or {}).values():
                if _is_link(v):
                    stack.append(_link_id(v))
    for nid, node in prompt.items():
        if _matches(node):
            return node
    return None


def _const_or_upstream(prompt, node, key, wanted=None, depth=0):
    """Return a widget value for ``key`` or walk to an upstream numeric source."""
    if not isinstance(node, dict) or depth > 8:
        return None
    ins = node.get("inputs", {}) or {}
    if key in ins:
        val = ins[key]
        if _is_link(val) and (wanted is None or _matches_type(prompt, _link_id(val), wanted)):
            return _const_or_upstream(prompt, prompt.get(_link_id(val)), None, wanted, depth + 1)
        if not _is_link(val) and val is not None:
            return val
    return None


def _matches_type(prompt, nid, class_types):
    n = prompt.get(str(nid))
    return isinstance(n, dict) and n.get("class_type") in class_types


def _resolve_size_from_resolution_selector(prompt, node):
    ins = node.get("inputs", {}) or {}
    ar = str(ins.get("aspect_ratio", "1:1 (Square)"))
    mp = float(ins.get("megapixels", 1.0))
    multiple = max(8, int(ins.get("multiple", 8)))
    rw, rh = ASPECT_RATIOS.get(ar, (1, 1))
    total = mp * 1024 * 1024
    scale = math.sqrt(total / float(rw * rh))
    w = max(multiple, int(round(rw * scale / multiple)) * multiple)
    h = max(multiple, int(round(rh * scale / multiple)) * multiple)
    return "%dx%d" % (w, h), w, h


def _safe_eval_math(expr, values):
    allowed_names = {"max": max, "min": min, "round": round, "abs": abs, "int": int, "float": float}
    safe = {"__builtins__": {}}
    safe.update(allowed_names)
    safe.update(values)
    return eval(expr, safe, {})  # noqa: S307 - restricted to numeric expression from local workflow


def _resolve_frames(prompt, ref_node):
    """Derive frame count from MiniMaxH3ReferenceToVideo.length chain."""
    if not isinstance(ref_node, dict):
        return 0
    ins = ref_node.get("inputs", {}) or {}
    length = ins.get("length")
    if _is_link(length):
        src = prompt.get(_link_id(length))
        if isinstance(src, dict):
            ctype = src.get("class_type")
            s_ins = src.get("inputs", {}) or {}
            if ctype in ("ComfyMathExpression",):
                expr = str(s_ins.get("expression", ""))
                vals = s_ins.get("values") or s_ins.get("values.a") or {}
                nums = {}
                if isinstance(vals, dict):
                    for k, v in vals.items():
                        if _is_link(v):
                            up = prompt.get(_link_id(v))
                            if isinstance(up, dict):
                                u_ins = up.get("inputs", {}) or {}
                                nums[str(k).split(".")[-1]] = float(u_ins.get("value", 0))
                        elif isinstance(v, (int, float)):
                            nums[str(k).split(".")[-1]] = float(v)
                if s_ins.get("values.a"):
                    a = s_ins["values.a"]
                    if _is_link(a):
                        up = prompt.get(_link_id(a))
                        if isinstance(up, dict):
                            nums["a"] = float((up.get("inputs") or {}).get("value", 0))
                    else:
                        nums["a"] = float(a)
                if expr and nums:
                    try:
                        return int(round(_safe_eval_math(expr, nums)))
                    except Exception:
                        pass
            if ctype in ("Int", "PrimitiveInt", "TelaDuration"):
                v = s_ins.get("value", s_ins.get("frames"))
                if isinstance(v, (int, float)) and v > 0:
                    return int(v)
    elif isinstance(length, (int, float)) and length > 0:
        return int(length)
    return 0


def _resolve_prompt_text(prompt, ref_node, fallback=""):
    """Walk the prompt chain back to TE_prompt_text / TextConcatenator / STRING."""
    if not isinstance(ref_node, dict):
        return fallback
    p = (ref_node.get("inputs") or {}).get("prompt")

    def _walk(val, depth=0, path=None):
        if depth > 8:
            return ""
        path = set(path or ())
        if _is_link(val):
            nid = _link_id(val)
            if nid in path or nid not in prompt:
                return ""
            path.add(nid)
            node = prompt[nid]
            if not isinstance(node, dict):
                return ""
            ctype = node.get("class_type")
            ins = node.get("inputs", {}) or {}
            if ctype in ("TE_prompt_text", "TelaShadowTEPromptText"):
                t = ins.get("text")
                return _walk(t, depth + 1, path) if _is_link(t) else str(t or "")
            if ctype == "TextConcatenator":
                sep = ins.get("separator", ",")
                sep = str(sep) if not _is_link(sep) else ","
                parts = []
                for k in sorted(ins.keys()):
                    if not k.startswith("text"):
                        continue
                    v = ins[k]
                    if v is None or v == "":
                        continue
                    s = _walk(v, depth + 1, path)
                    if s:
                        parts.append(s)
                return sep.join(parts)
            for k in ("text", "string", "prompt", "text1"):
                if k in ins:
                    got = _walk(ins[k], depth + 1, path)
                    if got:
                        return got
            return ""
        if isinstance(val, str):
            return val
        return ""

    return _walk(p) or fallback


def _resolve_media_paths(prompt, ref_node, resolve_fn):
    """Collect reference image / audio / video file paths from the native graph."""
    images, audios, videos = [], [], []
    if not isinstance(ref_node, dict):
        return images, audios, videos
    ins = ref_node.get("inputs", {}) or {}

    def _media_from_link(link):
        seen = set()
        stack = [_link_id(link)] if _is_link(link) else []
        while stack:
            nid = stack.pop()
            if nid in seen or nid not in prompt:
                continue
            seen.add(nid)
            node = prompt[nid]
            if not isinstance(node, dict):
                continue
            ctype = node.get("class_type")
            n_ins = node.get("inputs", {}) or {}
            if ctype in ("LoadImage", "TelaShadowLoadImage") and n_ins.get("image"):
                return resolve_fn(n_ins["image"], "image")
            if ctype in ("LoadAudio", "TelaShadowLoadAudio") and n_ins.get("audio"):
                return resolve_fn(n_ins["audio"], "audio")
            if ctype in ("VHS_LoadVideo", "TelaShadowVHSLoadVideo") and n_ins.get("video"):
                return resolve_fn(n_ins["video"], "video")
            for v in n_ins.values():
                if _is_link(v):
                    stack.append(_link_id(v))
        return None

    for key in sorted(ins.keys()):
        val = ins[key]
        if not _is_link(val):
            continue
        path = None
        try:
            path = _media_from_link(val)
        except Exception:
            path = None
        if not path or str(path).strip().lower() in ("none", "auto", "off", ""):
            continue
        if key.startswith("ref_images.") or key == "ref_images":
            images.append((key, path))
        elif key.startswith("ref_audios.") or key == "ref_audios":
            audios.append((key, path))
        elif key.startswith("ref_videos.") or key == "ref_videos":
            videos.append((key, path))
    return images, audios, videos


def resolve_native_sampling(prompt, unique_id, resolve_fn):
    """Derive every TELA CLI parameter from the reference ComfyUI workflow graph.

    ``resolve_fn(name, kind)`` maps a ComfyUI widget filename to an absolute
    path; ``kind`` is one of checkpoint / clip / vae / lora / dwd_adapter /
    image / audio / video.
    """
    out = {}
    if not isinstance(prompt, dict) or unique_id is None:
        return out
    node = prompt.get(str(unique_id))
    if not isinstance(node, dict):
        return out
    ins = node.get("inputs", {}) or {}

    assets = resolve_from_prompt(prompt, unique_id, resolve_fn, fold="fold")
    out.update(assets)

    ref_node = _find_node_by_type_from_prompt(prompt, ins, "latent_image", "MiniMaxH3ReferenceToVideo")
    sampler_node = _node_by_type(prompt, ("KSamplerSelect", "TelaShadowKSamplerSelect"), ins.get("sampler"))
    noise_node = _node_by_type(prompt, ("RandomNoise", "TelaShadowRandomNoise"), ins.get("noise"))
    sched_node = _node_by_type(prompt, ("pi-Flow Scheduler", "TelaShadowPiFlowScheduler"), ins.get("sigmas"))
    shift_node = _node_by_type(prompt, ("MiniMaxH3SigmaShift", "TelaShadowSigmaShift"))
    adapter_node = _node_by_type(prompt, (PI_H3_ADAPTER_TYPE, "TelaShadowPiH3Adapter"))
    res_node = _node_by_type(prompt, ("ResolutionSelector",))

    def _first_value(n, *keys):
        if not isinstance(n, dict):
            return None
        ni = n.get("inputs", {}) or {}
        for k in keys:
            v = ni.get(k)
            if v is not None and not _is_link(v):
                return v
        return None

    if sampler_node:
        out["sampler"] = str(_first_value(sampler_node, "sampler_name") or "piflow")
    if noise_node:
        out["seed"] = int(_first_value(noise_node, "noise_seed") or 0)
    steps = None
    for n in (sched_node, adapter_node):
        if not isinstance(n, dict):
            continue
        v = (n.get("inputs") or {}).get("steps")
        if v is None:
            v = _first_value(n, "steps")
        s = _resolve_int_value(prompt, v)
        if s is not None:
            steps = s
            break
    if steps is not None:
        out["steps"] = int(steps)

    sv = _first_value(shift_node, "shift_video")
    sa = _first_value(shift_node, "shift_audio")
    if sv is not None and sa is not None:
        out["shift"] = "%s/%s" % (
            str(int(sv)) if float(sv).is_integer() else str(sv),
            str(int(sa)) if float(sa).is_integer() else str(sa),
        )

    if res_node:
        try:
            size, w, h = _resolve_size_from_resolution_selector(prompt, res_node)
            out["size"] = size
            out["width"] = w
            out["height"] = h
        except Exception:
            pass

    frames = _resolve_frames(prompt, ref_node)
    if frames > 0:
        out["frames"] = frames

    prompt_text = _resolve_prompt_text(prompt, ref_node)
    if prompt_text:
        out["prompt"] = prompt_text

    # pi-H3 DWD adapter: from the single pi-H3 Adapter node, or from the
    # expanded subgraph (Load LakonLab Adapter + ComfySwitchNode) that the
    # ComfyUI frontend submits for the same node.  Detection is purely
    # informational here: whether DWD or Video VAE decoding is used is decided
    # by the sampler's optional `decode_mode` input (auto / dwd / video_vae),
    # so the same sampler also works in non-pi-H3 workflows.
    pih3_present = adapter_node is not None
    adapter_name = None
    if adapter_node:
        a_ins = adapter_node.get("inputs", {}) or {}
        key = "4-step adapter" if int(out.get("steps", 4)) > 2 else "2-step adapter"
        adapter_name = a_ins.get(key) or a_ins.get("4-step adapter") or a_ins.get("2-step adapter")
    if not adapter_name:
        adapter_name = _find_adapter_name(prompt, out.get("steps", 4))
        if adapter_name:
            pih3_present = True
    if adapter_name and str(adapter_name).lower() not in ("none", ""):
        try:
            out["dwd_adapter"] = resolve_fn(str(adapter_name), "dwd_adapter")
        except Exception:
            pass
    out["pih3_present"] = bool(pih3_present or out.get("dwd_adapter"))

    # Generic CFGGuider support for non-pi-H3 graphs (DWD overrides cfg to 1.0
    # in the sampler when DWD decoding is actually selected).
    cfg_node = _node_by_type(prompt, ("CFGGuider",), ins.get("guider"))
    cfg_val = _first_value(cfg_node, "cfg")
    if cfg_val is None and isinstance(cfg_node, dict):
        cfg_val = (cfg_node.get("inputs") or {}).get("cfg")
    if isinstance(cfg_val, (int, float)) and not isinstance(cfg_val, bool):
        out["cfg"] = float(cfg_val)

    try:
        imgs, auds, vids = _resolve_media_paths(prompt, ref_node, resolve_fn)
        out["ref_images"] = [p for _k, p in imgs]
        out["ref_audios"] = [p for _k, p in auds]
        out["ref_video"] = vids[0][1] if vids else None
    except Exception:
        pass

    return out


def resolve_preview_settings(prompt, default_on=True, default_fps=6, default_frames=0):
    """Read the standalone TelaLivePreview node's widgets from the prompt.

    The TELA sampler stays widget-free: preview on/off, fps (1-24) and the
    optional max frame count live on the separate preview node and are
    resolved here. Missing node -> defaults.
    """
    on, fps, frames = bool(default_on), int(default_fps), int(default_frames)
    if not isinstance(prompt, dict):
        return {"on": on, "fps": fps, "frames": frames}
    for _nid, n in prompt.items():
        if not isinstance(n, dict) or n.get("class_type") != "TelaLivePreview":
            continue
        ins = n.get("inputs") or {}
        v = ins.get("preview_on", on)
        if isinstance(v, bool):
            on = v
        elif isinstance(v, str):
            on = v.strip().lower() in ("1", "true", "on", "yes")
        try:
            f = int(ins.get("preview_fps", fps))
            if 1 <= f <= 24:
                fps = f
        except (TypeError, ValueError):
            pass
        try:
            mf = int(ins.get("preview_frames", frames))
            if 0 <= mf <= 240:
                frames = mf
        except (TypeError, ValueError):
            pass
        break
    return {"on": on, "fps": fps, "frames": frames}
