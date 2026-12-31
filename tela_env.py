"""Portable path discovery for the local TELA CLI.

No machine-specific paths are required. Resolution order for the executable:
  1. explicit override (optional `tela_exe` input on the sampler)
  2. TELA_EXE / TELA_BIN environment variables
  3. `tela_location.txt` next to this package (written by the green-pack linker
     bat, so TELA can live in any folder without setting env vars)
  4. PATH lookup
  5. common install directories (~/.tela/bin, D:\\TELA\\bin, /opt/tela/bin, ...)

Model / cache / output roots follow TELA's own environment variables, then the
TELA install root (<root>/models, <root>/cache, <root>/output) when the exe was
found, then the user home directory.
"""

import os
import shutil

EXE_NAME = "tela.exe" if os.name == "nt" else "tela"
LOCATOR_NAME = "tela_location.txt"


def bridge_dir():
    """Folder that holds this bridge package (custom_nodes/ComfyUI-TELA-Bridge)."""
    return os.path.dirname(os.path.abspath(__file__))


def read_tela_locator():
    """Read the TELA exe path written by the green-pack linker bat (or None).

    The .bat writes with cmd's `echo`, which uses the console/OEM code page on
    Chinese Windows (GBK), so decode the bytes tolerantly: UTF-8 first, then
    the Windows ANSI code page, then GBK.
    """
    path = os.path.join(bridge_dir(), LOCATOR_NAME)
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError:
        return None
    text = None
    for enc in ("utf-8-sig", "mbcs", "gbk", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except (UnicodeDecodeError, LookupError):
            continue
    if text is None:
        return None
    for line in text.splitlines():
        line = line.strip().strip('"\'').strip()
        if line and not line.startswith("#"):
            return line
    return None


def tela_root(exe_path):
    """Return <root> when the exe lives in <root>/bin or <root>/bin64."""
    d = os.path.dirname(os.path.abspath(exe_path))
    if os.path.basename(d).lower() in ("bin", "bin64"):
        return os.path.dirname(d)
    return d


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
    located = _as_exe(read_tela_locator())
    if located:
        return located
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
    val = _clean(os.environ.get("TELA_MODELS"))
    if val:
        return os.path.abspath(val)
    exe = find_tela_exe()
    if exe:
        return os.path.join(tela_root(exe), "models")
    return os.path.join(os.path.expanduser("~"), ".tela", "models")


def tela_cache():
    val = _clean(os.environ.get("TELA_CACHE"))
    if val:
        return os.path.abspath(val)
    exe = find_tela_exe()
    if exe:
        return os.path.join(tela_root(exe), "cache")
    return os.path.join(os.path.expanduser("~"), ".cache", "tela")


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
    """TELA_OUTPUT_DIR, else <tela-root>/output (when exe found), else ~/tela-output."""
    val = _clean(os.environ.get("TELA_OUTPUT_DIR"))
    if val:
        return os.path.abspath(val)
    exe = exe_path or find_tela_exe()
    if exe:
        return os.path.join(tela_root(exe), "output")
    return os.path.join(os.path.expanduser("~"), "tela-output")
