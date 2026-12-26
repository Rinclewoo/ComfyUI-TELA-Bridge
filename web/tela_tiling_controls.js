// Fold / unfold high-res memory-saving controls on the TELA two-stage sampler.
// Mirrors H3SelfLiftDualStage/web/tiling_controls.js, plus support for the
// highres_tiling switch being driven by an upstream PrimitiveBoolean node.
import { app } from "../../scripts/app.js";

const NODE_NAMES = new Set([
    "TelaPiH3TwoStageSampler",
    "TelaShadowSelfLift",
]);

const CONTROL_NAMES = new Set([
    "highres_tiling", "highres_tiling_mode", "tiling_mode", "tiling_tiles", "tiling_axis",
    "tiling_overlap", "spatial_anchor", "highres_token_chunk", "highres_weight_cache_gb",
    "highres_extra_steps", "highres_sigma_spacing",
    "hard_reset", "aimdo_headroom_gb",
]);
const SPATIAL_CONTROLS = new Set([
    "tiling_mode", "tiling_tiles", "tiling_axis", "tiling_overlap", "spatial_anchor",
]);
const GLOBAL_CONTROLS = new Set(["highres_token_chunk", "highres_weight_cache_gb"]);
const RESET_CONTROLS = new Set(["aimdo_headroom_gb"]);
const ALWAYS_VISIBLE = new Set(["highres_tiling", "highres_extra_steps", "hard_reset"]);

const originalVisibility = new WeakMap();

function setHidden(widget, hidden) {
    if (!originalVisibility.has(widget)) {
        originalVisibility.set(widget, { type: widget.type, computeSize: widget.computeSize });
    }
    const original = originalVisibility.get(widget);
    // Never change widget.type: the frontend compares it against the schema.
    widget.hidden = hidden;
    widget.computeSize = hidden ? () => [0, -4] : original.computeSize;
    const el = widget.element ?? widget.inputEl;
    if (el?.style) el.style.display = hidden ? "none" : "";
}

function widgetValue(node, name, fallback) {
    return node.widgets?.find((w) => w.name === name)?.value ?? fallback;
}

function linkedSlot(node, name) {
    return node.inputs?.find((slot) =>
        (slot.name === name || slot.widget?.name === name) && slot.link != null);
}

function upstreamValue(node, slot, fallback) {
    // A converted widget keeps its value on the slot; a real input reads the
    // widget of the connected PrimitiveBoolean / Boolean node.
    if (slot.widget && typeof slot.widget.value !== "undefined") {
        return slot.widget.value;
    }
    const link = node.graph?.links?.[slot.link] ?? app.graph?.links?.[slot.link];
    if (!link) return fallback;
    const src = node.graph?.getNodeById?.(link.origin_id) ?? app.graph?.getNodeById?.(link.origin_id);
    if (!src) return fallback;
    const w = src.widgets?.[link.origin_slot ?? 0] ?? src.widgets?.find((x) => x.name === "value");
    if (w && typeof w.value !== "undefined") return w.value;
    const arr = src.widgets_values;
    return Array.isArray(arr) ? arr[link.origin_slot ?? 0] : fallback;
}

function effectiveValue(node, name, fallback) {
    const slot = linkedSlot(node, name);
    if (slot) return upstreamValue(node, slot, fallback);
    return widgetValue(node, name, fallback);
}

function signature(node) {
    const fields = [
        "highres_tiling", "highres_tiling_mode", "highres_extra_steps", "hard_reset",
        "highres_sigma_spacing", "highres_token_chunk", "highres_weight_cache_gb",
        "tiling_mode", "tiling_tiles", "tiling_axis",
    ];
    let s = fields.map((f) => `${f}=${String(effectiveValue(node, f, ""))}`).join("|");
    for (const inp of node.inputs || []) {
        if (inp.link != null && (inp.name === "highres_tiling" || inp.widget?.name === "highres_tiling")) {
            s += `|link=${inp.link}`;
        }
    }
    return s;
}

function refresh(node) {
    const on = Boolean(effectiveValue(node, "highres_tiling", false));
    const mode = effectiveValue(node, "highres_tiling_mode", "spatial");
    const hardResetOn = Boolean(effectiveValue(node, "hard_reset", true));
    const extraSteps = Number(effectiveValue(node, "highres_extra_steps", 0)) || 0;

    for (const widget of node.widgets || []) {
        if (!CONTROL_NAMES.has(widget.name) || ALWAYS_VISIBLE.has(widget.name)) continue;
        // Converted widget inputs are owned by ComfyUI; do not hide them.
        if (String(widget.type).startsWith("converted-widget")) continue;
        if (linkedSlot(node, widget.name)) {
            setHidden(widget, false);
            continue;
        }
        let hidden = false;
        if (RESET_CONTROLS.has(widget.name)) {
            hidden = !hardResetOn;
        } else if (widget.name === "highres_sigma_spacing") {
            hidden = extraSteps <= 0;
        } else if (!on) {
            hidden = true;
        } else if (mode === "spatial") {
            hidden = GLOBAL_CONTROLS.has(widget.name);
        } else {
            hidden = SPATIAL_CONTROLS.has(widget.name)
                || (widget.name === "highres_weight_cache_gb" && mode !== "global_stream");
        }
        setHidden(widget, hidden);
    }
    const needed = node.computeSize()[1];
    if (needed > 0 && Math.abs(node.size[1] - needed) > 2) {
        node.size[1] = needed;
    }
    node.telaLastSig = signature(node);
    node.setDirtyCanvas?.(true, true);
}

function hookWidget(node, widget) {
    if (widget.telaFoldHooked) return;
    widget.telaFoldHooked = true;
    const cb = widget.callback;
    widget.callback = function () {
        const out = cb?.apply(this, arguments);
        refresh(node);
        return out;
    };
}

function hookUpstream(node) {
    const slot = linkedSlot(node, "highres_tiling");
    if (!slot) return;
    const link = node.graph?.links?.[slot.link] ?? app.graph?.links?.[slot.link];
    if (!link) return;
    const src = node.graph?.getNodeById?.(link.origin_id) ?? app.graph?.getNodeById?.(link.origin_id);
    for (const w of src?.widgets || []) hookWidget(src, w);
}

app.registerExtension({
    name: "ComfyUI-TELA-Bridge.TilingControls",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (!NODE_NAMES.has(nodeData.name)) return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const out = created?.apply(this, arguments);
            for (const w of this.widgets || []) hookWidget(this, w);
            refresh(this);
            return out;
        };
        const configure = nodeType.prototype.configure;
        nodeType.prototype.configure = function () {
            const out = configure?.apply(this, arguments);
            for (const w of this.widgets || []) hookWidget(this, w);
            refresh(this);
            return out;
        };
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const out = onConfigure?.apply(this, arguments);
            refresh(this);
            return out;
        };
        const onConnectionsChange = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function () {
            const out = onConnectionsChange?.apply(this, arguments);
            hookUpstream(this);
            refresh(this);
            return out;
        };
    },
    afterConfigureGraph() {
        for (const node of app.graph?._nodes || []) {
            if (!NODE_NAMES.has(node.type)) continue;
            for (const w of node.widgets || []) hookWidget(node, w);
            hookUpstream(node);
            refresh(node);
        }
    },
    setup() {
        // Low-cost safety net: upstream switch values can change without firing
        // this node's own callbacks. Only runs when a TELA two-stage node exists.
        setInterval(() => {
            for (const node of app.graph?._nodes || []) {
                if (!NODE_NAMES.has(node.type)) continue;
                const sig = signature(node);
                if (sig !== node.telaLastSig) {
                    hookUpstream(node);
                    refresh(node);
                }
            }
        }, 600);
    },
});
