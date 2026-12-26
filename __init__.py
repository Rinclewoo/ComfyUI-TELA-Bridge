from .tela_node import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from . import tela_native_graph

# Only functional nodes live in this package:
#   TelaPiH3Render / TelaPiH3TwoStageSampler -> the widget-free TELA samplers
#   TelaStopSwitch                           -> external stop switch
#   TelaLivePreview                          -> standalone live preview panel
# All model / prompt / sampling parameter inputs come from native ComfyUI
# nodes and are resolved from the graph, so no TELA parameter-input nodes are
# registered anymore.

# Reference-flow pi-H3 DWD adapter as an independent, unmodified-looking node.
NODE_CLASS_MAPPINGS = dict(NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS = dict(NODE_DISPLAY_NAME_MAPPINGS)
NODE_CLASS_MAPPINGS[tela_native_graph.PI_H3_ADAPTER_TYPE] = tela_native_graph.PiH3AdapterCompat
NODE_DISPLAY_NAME_MAPPINGS[tela_native_graph.PI_H3_ADAPTER_TYPE] = "pi-H3 Adapter (2 or 4 steps)"

# Internal zero-VRAM shadow loaders (not shown as user-facing nodes).
NODE_CLASS_MAPPINGS.update(tela_native_graph.build_shadow_classes())

# Swap upstream nodes feeding TELA samplers to shadow classes so ComfyUI does
# not hold the same weights in VRAM while tela.exe renders in its own process.
tela_native_graph.install_shadow_handler()

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
