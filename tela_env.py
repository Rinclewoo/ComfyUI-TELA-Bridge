"""Portable path discovery for the local TELA CLI.

No machine-specific paths are required. Resolution order for the executable:
  1. explicit override (optional `tela_exe` input on the sampler)
  2. TELA_EXE / TELA_BIN environment variables
  3. PATH lookup
  4. common install directories (~/.tela/bin, D:\\TELA\\bin, /opt/tela/bin, ...)

Model / cache / output roots follow TELA's own environment variables, falling
back to ComfyUI's folder_paths and the user home directory.
"""

import os
import shutil

EXE_NAME = "tela.exe" if os.name == "nt" else "tela"


def _clean(path):
    if path is None:
        return ""
    return os.path.expandvars(os.path.expanduser(str(path).strip().strip('"\'')))


def _as_exe(path):
    p = _clean(path)
    if not p:
        return None
    if os.path.isdir(p):
        p = os.path.join(p, EXE_NAME)
    if os.path.isfile(p):
        return os.path.abspath(p)
    return None


def find_tela_exe(explicit=None):
    """Return an absolute path to the TELA executable, or ``None``.

    An invalid explicit override or environment variable fails loudly instead
    of silently falling back to a different TELA install.
    """
    if _clean(explicit):
        return _as_exe(explicit)
    for key in ("TELA_EXE", "TELA_BIN"):
        if _clean(os.environ.get(key)):
            return _as_exe(os.environ.get(key))
    which = shutil.which(EXE_NAME)
    if which:
        return os.path.abspath(which)

    home = os.path.expanduser("~")
    common = [
        os.path.join(home, ".tela", "bin"),
        os.path.join(home, "tela", "bin"),
        os.path.join(home, "tela-output", "bin"),
        "/opt/tela/bin",
    ]
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA", "")
        program_files = os.environ.get("ProgramFiles", "")
        common += [
            os.path.join(local, "tela", "bin") if local else "",
            os.path.join(program_files, "TELA", "bin") if program_files else "",
            r"D:\TELA\bin",
            r"C:\TELA\bin",
            r"E:\TELA\bin",
        ]
    for candidate in common:
        got = _as_exe(candidate)
        if got:
            return got
    return None


def _env_dir(key, default):
    val = _clean(os.environ.get(key))
    if val and os.path.isdir(val):
        return os.path.abspath(val)
    return os.path.abspath(default)


def comfyui_models():
    """ComfyUI's models directory (shared by TELA via COMFYUI_MODELS)."""
    val = _clean(os.environ.get("COMFYUI_MODELS"))
    if val and os.path.isdir(val):
        return os.path.abspath(val)
    try:
        import folder_paths
        d = getattr(folder_paths, "models_dir", None)
        if d and os.path.isdir(d):
            return os.path.abspath(d)
    except Exception:
        pass
    plugin_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    d = os.path.join(plugin_root, "models")
    if os.path.isdir(d):
        return os.path.abspath(d)
    return os.path.join(os.path.expanduser("~"), "ComfyUI", "models")


def comfyui_input(models_dir=None):
    """ComfyUI's input directory for reference images / audio / video."""
    try:
        import folder_paths
        d = folder_paths.get_input_directory()
        if d and os.path.isdir(d):
            return os.path.abspath(d)
    except Exception:
        pass
    return os.path.join(os.path.dirname(models_dir or comfyui_models()), "input")


def tela_models():
    return _env_dir("TELA_MODELS", os.path.join(os.path.expanduser("~"), ".tela", "models"))


def tela_cache():
    return _env_dir("TELA_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "tela"))


def find_media_tool(name):
    """Locate ffmpeg/ffprobe for the bridge.

    Order: explicit TELA_FFMPEG / TELA_FFPROBE env, the directory that holds the
    TELA executable, PATH, then the common install dirs. Falls back to the bare
    tool name so the OS can still resolve it at launch time.
    """
    key = "TELA_" + name.upper()
    val = _clean(os.environ.get(key))
    if val:
        cand = val if os.path.isfile(val) else os.path.join(val, name + ".exe")
        if os.path.isfile(cand):
            return os.path.abspath(cand)
        # explicit but missing: keep it so the error message names the bad path
        return val
    exe = find_tela_exe()
    if exe:
        cand = os.path.join(os.path.dirname(exe), name + ".exe" if os.name == "nt" else name)
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    which = shutil.which(name)
    if which:
        return os.path.abspath(which)
    if os.name == "nt":
        for d in (r"D:\TELA\bin", r"C:\TELA\bin", r"E:\TELA\bin"):
            cand = os.path.join(d, name + ".exe")
            if os.path.isfile(cand):
                return os.path.abspath(cand)
    return name + (".exe" if os.name == "nt" else "")


def tela_output(exe_path=None):
    """TELA_OUTPUT_DIR, else <tela-root>/output when present, else ~/tela-output."""
    val = _clean(os.environ.get("TELA_OUTPUT_DIR"))
    if val:
        return os.path.abspath(val)
    if exe_path:
        root = os.path.dirname(os.path.dirname(os.path.abspath(exe_path)))
        candidate = os.path.join(root, "output")
        if os.path.isdir(candidate):
            return os.path.abspath(candidate)
    return os.path.join(os.path.expanduser("~"), "tela-output")
