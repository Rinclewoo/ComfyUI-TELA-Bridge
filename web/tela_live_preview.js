import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const LIVE_WIDGET = "TELA_LIVE_PREVIEW";
const PREVIEW_CLASS = "TelaLivePreview";
const MARGIN = 10; // ComfyUI DOM widget default margin on each side
const DEFAULT_CHROME = 46; // header + status bars + border

function applyPreview(host, d) {
    if (!host) return;
    if (d.state === "start") {
        host.img.removeAttribute("src");
        host.img.style.display = "none";
        host.placeholder.style.display = "flex";
        host.status.textContent = "渲染中 · 等待首帧…";
        host.status.style.color = "#7fd1a8";
        host.box.style.borderColor = "rgba(127, 209, 168, 0.45)";
    } else if (d.state === "end") {
        host.status.textContent = "渲染结束 · 等待画布最终预览";
        host.status.style.color = "#9fb4c7";
        host.box.style.borderColor = "rgba(255, 255, 255, 0.08)";
    } else if (d.image) {
        host.img.src = d.image;
        host.img.style.display = "block";
        host.placeholder.style.display = "none";
        host.frames = (host.frames || 0) + 1;
        const sec = host.startedAt ? ((Date.now() - host.startedAt) / 1000).toFixed(0) : "0";
        host.status.textContent = "渲染中 · " + (d.w || "?") + "×" + (d.h || "?") + " · " + sec + "s · 帧 " + host.frames;
        host.status.style.color = "#7fd1a8";
        host.box.style.borderColor = "rgba(127, 209, 168, 0.45)";
    }
}

app.registerExtension({
    name: "ComfyUI.TELA.LivePreview",
    async setup() {
        api.addEventListener("tela_live_preview", (event) => {
            const d = event.detail || {};
            const graph = app.graph;
            if (!graph || !graph._nodes) return;
            const targets = graph._nodes.filter((n) => n.comfyClass === PREVIEW_CLASS && n._telaLive);
            for (const node of targets) {
                if (d.state === "start") {
                    node._telaLive.startedAt = Date.now();
                    node._telaLive.frames = 0;
                }
                applyPreview(node._telaLive, d);
            }
        });
    },
    async nodeCreated(node) {
        if (node.comfyClass !== PREVIEW_CLASS) return;

        // Full-height flex box: the DOM widget fills whatever height ComfyUI
        // allocates to it, so dragging the node's bottom-right corner grows the
        // preview stage as well.
        const box = document.createElement("div");
        box.style.cssText = [
            "display:flex", "flex-direction:column",
            "width:100%", "height:100%", "min-height:0",
            "background:#0b0d11", "border:1px solid rgba(255,255,255,0.08)",
            "border-radius:6px", "overflow:hidden", "box-sizing:border-box",
            "pointer-events:none",
        ].join(";");

        const header = document.createElement("div");
        header.textContent = "TELA 生成中实时预览";
        header.style.cssText = "flex:0 0 auto;padding:4px 8px;color:#a8bacb;font:500 11px/1.3 sans-serif;background:rgba(255,255,255,0.03);border-bottom:1px solid rgba(255,255,255,0.05);";

        const stage = document.createElement("div");
        stage.style.cssText = "position:relative;flex:1 1 auto;min-height:0;width:100%;background:#0b0d11;";

        const placeholder = document.createElement("div");
        placeholder.textContent = "等待生成 · 实时预览将在这里显示";
        placeholder.style.cssText = "position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:#718394;font:12px/1.4 sans-serif;text-align:center;padding:0 12px;box-sizing:border-box;";

        const img = document.createElement("img");
        img.style.cssText = "display:none;position:absolute;inset:0;width:100%;height:100%;object-fit:contain;border:0;outline:none;background:#000;";

        stage.appendChild(placeholder);
        stage.appendChild(img);

        const status = document.createElement("div");
        status.textContent = "就绪";
        status.style.cssText = "flex:0 0 auto;padding:4px 8px;color:#8fa3b6;font:11px/1.35 sans-serif;background:rgba(255,255,255,0.02);";

        box.appendChild(header);
        box.appendChild(stage);
        box.appendChild(status);

        let minStage = 0; // preview_height widget in px (0 = follow node size)

        const chromePx = () => {
            const bh = box.getBoundingClientRect().height;
            const sh = stage.getBoundingClientRect().height;
            if (bh > 0 && sh > 0 && bh > sh) return Math.round(bh - sh);
            return DEFAULT_CHROME;
        };

        const widget = node.addDOMWidget(LIVE_WIDGET, "TELA 生成中预览", box, {
            hideOnZoom: false,
            serialize: false,
            // DOM widget element height = computedHeight - 2*MARGIN, and the
            // box inside it spends chromePx() on header + status + border.
            getMinHeight: () => Math.max(120, minStage > 0 ? minStage + chromePx() + 2 * MARGIN : 220),
            getMaxHeight: () => 4096,
            surfaces: { canvas: "shown", vueNode: "never", panel: "never" },
        });
        widget.serialize = false;
        node._telaLive = { box, img, placeholder, status, widget, startedAt: 0 };

        const getWidget = (name) => (node.widgets || []).find((w) => w.name === name);
        const widgetNum = (name, fallback) => {
            const w = getWidget(name);
            const v = parseInt(w ? w.value : NaN, 10);
            return Number.isFinite(v) ? v : fallback;
        };

        // Resize the node so the preview stage matches preview_width × preview_height.
        const applyPreviewSize = () => {
            const w = widgetNum("preview_width", 0);
            const h = widgetNum("preview_height", 0);
            minStage = h > 0 ? h : 0;
            const curW = node.size ? node.size[0] : 340;
            return new Promise((resolve) => {
                requestAnimationFrame(() => {
                    const targetW = w > 0 ? Math.max(340, w + 2 * MARGIN) : curW;
                    const minSize = node.computeSize([targetW, 0]);
                    let nw = Math.max(targetW, minSize[0]);
                    let nh = Math.max(node.size ? node.size[1] : 0, minSize[1]);
                    if (h > 0) nh = Math.max(nh, minSize[1]);
                    node.setSize([nw, nh]);
                    node.setDirtyCanvas(true, true);
                    resolve();
                });
            });
        };

        for (const name of ["preview_width", "preview_height"]) {
            const w = getWidget(name);
            if (!w) continue;
            const orig = w.callback;
            w.callback = function (value, ...args) {
                const r = orig ? orig.apply(this, [value, ...args]) : undefined;
                applyPreviewSize();
                return r;
            };
        }

        const origConfigure = node.onConfigure;
        node.onConfigure = function (info) {
            const r = origConfigure ? origConfigure.apply(this, arguments) : undefined;
            setTimeout(() => { applyPreviewSize(); }, 0);
            return r;
        };

        // New nodes (not loaded from workflow): apply widget-driven size now.
        setTimeout(() => { applyPreviewSize(); }, 0);
    },
});
