import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { ComfyWidgets } from "../../scripts/widgets.js";

/*
 * EA_LMStudio frontend extension
 *
 * Three jobs:
 *   1. Model refresh  - the refresh_models toggle re-fetches the model list and
 *                       updates both dropdowns in place, with a visible toast.
 *   2. Response preview - renders the generated text inside the node (the node
 *                       is an OUTPUT_NODE and sends a ui payload for this).
 *   3. Legacy migration - v1.x saved presence_penalty and enable_thinking into
 *                       widgets_values. Both were removed in v2.0.0 because the
 *                       LM Studio SDK silently discarded them, so every widget
 *                       after them would otherwise load one or two slots out of
 *                       alignment. See migrateLegacyWidgetValues below.
 *                       2.4.0 moved prompt first and added `enabled`; saves
 *                       from 2.0-2.3 are remapped by migratePromptFirst.
 */

const NODE_CLASS = "EA_LMStudio";
const CUSTOM_MODEL_OPTION = "-- Custom (enter below) --"; // keep in sync with model_fetcher.py
const PREVIEW_WIDGET_NAME = "response_preview";
// Node property marking a node as saved under the 2.2.0 rule "custom_model_name overrides".
const CUSTOM_OVERRIDE_FLAG = "ea_custom_overrides_dropdown";

/*
 * Widget order as serialised by v1.5.x, in LiteGraph order (required first,
 * then optional; IMAGE inputs are links, not widgets, so they never appear).
 * ComfyUI inserts a control_after_generate widget straight after an INT named
 * "seed" on some frontend versions, hence the two variants.
 */
const LEGACY_ORDER = [
    "system_message",
    "prompt",
    "model_selection",
    "custom_model_name",
    "max_tokens",
    "temperature",
    "seed",
    "image_resize",
    "draft_model_selection",
    "custom_draft_model",
    "top_p",
    "top_k",
    "repeat_penalty",
    "min_p",
    "presence_penalty",
    "enable_thinking",
    "reasoning_mode",
    "custom_open_tag",
    "custom_close_tag",
    "unload_llm",
    "unload_comfy_models",
    "refresh_models",
];
// v2.0.0 also regrouped the widgets, so the migration below cannot assume the
// old and new orders line up - it maps every legacy value onto the current
// widget of the same name, which is order-independent by construction.

const LEGACY_ORDER_WITH_SEED_CONTROL = [
    ...LEGACY_ORDER.slice(0, 7),
    "control_after_generate",
    ...LEGACY_ORDER.slice(7),
];

// v1.x values of the removed enable_thinking widget. Used to confirm an array of
// the right length really is a legacy layout before rewriting anything.
const LEGACY_ENABLE_THINKING_VALUES = ["Model default", "Enabled", "Disabled"];

/*
 * Widget order serialised by 2.0.0 - 2.3.x. 2.4.0 moved prompt to input 0 (so
 * a bypassed node passes the prompt through) and added `enabled` after seed.
 * Nodes saved before 2.4.0 lack the PROMPT_FIRST_FLAG property and are
 * remapped by name from this table. Keep it, like LEGACY_ORDER.
 */
const V2_ORDER = [
    "system_message",
    "prompt",
    "model_selection",
    "custom_model_name",
    "max_tokens",
    "temperature",
    "seed",
    "top_p",
    "top_k",
    "repeat_penalty",
    "min_p",
    "stop_strings",
    "context_overflow",
    "output_format",
    "json_schema",
    "reasoning_mode",
    "custom_open_tag",
    "custom_close_tag",
    "image_resize",
    "draft_model_selection",
    "custom_draft_model",
    "unload_llm",
    "unload_comfy_models",
    "refresh_models",
];
const V2_ORDER_WITH_SEED_CONTROL = [
    ...V2_ORDER.slice(0, 7),
    "control_after_generate",
    ...V2_ORDER.slice(7),
];
// Node property marking a node as saved in the 2.4.0 prompt-first order.
const PROMPT_FIRST_FLAG = "ea_prompt_first";

function toast(severity, summary, detail) {
    const manager = app.extensionManager?.toast;
    if (manager?.add) {
        manager.add({ severity, summary, detail, life: 5000 });
    } else if (severity === "error") {
        console.error(`[EA_LMStudio] ${summary}: ${detail}`);
    } else {
        console.log(`[EA_LMStudio] ${summary}: ${detail}`);
    }
}

/**
 * Collect each input's declared default so widgets that did not exist in v1.x
 * can be reset after a legacy remap (LiteGraph will already have filled them
 * with whatever landed at their index in the old array).
 */
function collectDefaults(nodeData) {
    const defaults = {};
    for (const group of ["required", "optional"]) {
        const inputs = nodeData?.input?.[group] ?? {};
        for (const [name, spec] of Object.entries(inputs)) {
            const [type, options] = Array.isArray(spec) ? spec : [spec, undefined];
            if (options && Object.prototype.hasOwnProperty.call(options, "default")) {
                defaults[name] = options.default;
            } else if (Array.isArray(type)) {
                defaults[name] = type[0]; // combo: first entry
            }
        }
    }
    return defaults;
}

/**
 * Repair widget values loaded from a workflow saved by v1.x.
 *
 * Returns true when a remap happened. A v2 workflow has at least 24 widget
 * values, so the 22/23 length test cannot collide with a current save; the
 * enable_thinking value check guards against a coincidence anyway.
 */
function migrateLegacyWidgetValues(node, widgetValues, defaults) {
    if (!Array.isArray(widgetValues)) return false;

    let order = null;
    if (widgetValues.length === LEGACY_ORDER.length) {
        order = LEGACY_ORDER;
    } else if (widgetValues.length === LEGACY_ORDER_WITH_SEED_CONTROL.length) {
        order = LEGACY_ORDER_WITH_SEED_CONTROL;
    }
    if (!order) return false;

    const enableThinkingValue = widgetValues[order.indexOf("enable_thinking")];
    if (!LEGACY_ENABLE_THINKING_VALUES.includes(enableThinkingValue)) return false;

    remapByName(node, order, widgetValues, defaults);

    // No toast on purpose: the realignment is silent housekeeping, and a
    // banner on every v1 workflow load was noise users just clicked away.
    // The boolean return stays - it is this function's documented contract
    // and the only way a caller can tell a migration from a no-op.
    return true;
}

/**
 * Repair widget values saved by 2.0.0 - 2.3.x (system_message first, no
 * `enabled`). Gated on the saved properties lacking PROMPT_FIRST_FLAG, plus a
 * shape check, so a current save is never touched. Silent, like the v1 path.
 */
function migratePromptFirst(node, info, defaults) {
    const saved = info?.properties?.[PROMPT_FIRST_FLAG];
    node.properties = node.properties ?? {};
    node.properties[PROMPT_FIRST_FLAG] = true;
    if (saved) return false;

    const values = info?.widgets_values;
    if (!Array.isArray(values)) return false;
    const order = [V2_ORDER, V2_ORDER_WITH_SEED_CONTROL].find((o) => o.length === values.length);
    if (!order) return false;
    const isBool = (name) => typeof values[order.indexOf(name)] === "boolean";
    if (!isBool("unload_llm") || !isBool("unload_comfy_models") || !isBool("refresh_models")) return false;
    if (order === V2_ORDER_WITH_SEED_CONTROL && typeof values[7] !== "string") return false;

    remapByName(node, order, values, defaults);
    return true;
}

/**
 * Write saved values onto the current widget of the same name; widgets the
 * saved layout did not have get their declared default (they currently hold
 * whatever value landed at their index).
 */
function remapByName(node, order, widgetValues, defaults) {
    const byName = {};
    order.forEach((name, index) => {
        byName[name] = widgetValues[index];
    });

    for (const widget of node.widgets ?? []) {
        if (widget.name === PREVIEW_WIDGET_NAME) continue;
        if (Object.prototype.hasOwnProperty.call(byName, widget.name)) {
            widget.value = byName[widget.name];
        } else if (Object.prototype.hasOwnProperty.call(defaults, widget.name)) {
            widget.value = defaults[widget.name];
        }
    }
}

/**
 * One-time fix-up for nodes saved before 2.2.0, when custom_model_name was
 * read only while model_selection was the "Custom" sentinel. It now overrides
 * the dropdown whenever filled in, and the sentinel left the main dropdown.
 *   - A real model selected beside leftover text: the text was ignored, so it
 *     is cleared - otherwise it would silently replace the selected model.
 *   - The sentinel selected: moved to the first real model so stepping and
 *     randomising work. Any custom text still wins, so behaviour is unchanged.
 * Keyed on the SAVED properties: nodeCreated has already flagged this instance.
 */
function migrateCustomOverride(node, info) {
    if (info?.properties?.[CUSTOM_OVERRIDE_FLAG]) return;
    node.properties = node.properties ?? {};
    node.properties[CUSTOM_OVERRIDE_FLAG] = true;

    const model = node.widgets?.find((w) => w.name === "model_selection");
    const custom = node.widgets?.find((w) => w.name === "custom_model_name");
    if (!model || !custom) return;

    if (model.value === CUSTOM_MODEL_OPTION) {
        const firstReal = (model.options?.values ?? []).find((v) => v !== CUSTOM_MODEL_OPTION);
        if (firstReal) model.value = firstReal;
    } else if (String(custom.value ?? "").trim()) {
        custom.value = "";
    }
}

/**
 * Grow a node that is stored smaller than its widgets need.
 *
 * A workflow stores the node's size, and LiteGraph restores it verbatim - it
 * does not re-check that the widgets still fit. Any release that adds a widget
 * therefore leaves every previously saved workflow a row or two too short, and
 * the overflowing widgets draw outside the node's frame. v2.0.0 has a net two
 * more widgets than v1.5.x, so this affects every upgraded workflow, not just
 * an unlucky few. Only ever grows - a deliberately widened node is preserved.
 */
function growToFitWidgets(node) {
    try {
        const [minWidth, minHeight] = node.computeSize();
        if (node.size[0] < minWidth || node.size[1] < minHeight) {
            node.setSize([
                Math.max(node.size[0], minWidth),
                Math.max(node.size[1], minHeight),
            ]);
        }
    } catch (err) {
        console.error("[EA_LMStudio] Could not resize node to fit widgets:", err);
    }
}

function getPreviewWidget(node) {
    let widget = node.widgets?.find((w) => w.name === PREVIEW_WIDGET_NAME);
    if (widget) return widget;

    widget = ComfyWidgets["STRING"](
        node,
        PREVIEW_WIDGET_NAME,
        ["STRING", { multiline: true }],
        app
    ).widget;

    if (widget.inputEl) {
        widget.inputEl.readOnly = true;
        widget.inputEl.style.opacity = "0.8";
        widget.inputEl.placeholder = "Response appears here after the node runs";
        // Long responses must not grow the node without bound - cap and scroll.
        widget.inputEl.style.maxHeight = "400px";
        widget.inputEl.style.overflowY = "auto";
    }
    // Never let the preview reach the prompt or the saved widget values - it is
    // display only, and a stray extra value is exactly the kind of drift this
    // extension has to migrate away from.
    widget.options = { ...(widget.options ?? {}), serialize: false };
    widget.serializeValue = () => undefined;
    return widget;
}

/**
 * Push a fresh model list into every EA_LMStudio instance on the graph.
 *
 * The combo widgets of all instances share ONE values array (each was filled
 * from the single /object_info node definition), so the array is mutated IN
 * PLACE - assigning w.options.values a new array would detach only the
 * widgets we touch and leave every other instance's dropdown stale. Returns
 * the selections that no longer exist and were therefore reset.
 */
function applyModelChoices(models) {
    const dropped = [];
    let nodes = [];
    try {
        // findNodesByType searches one graph; the root's `subgraphs` map holds
        // every subgraph definition, nested ones included.
        const graphs = [app.graph, ...(app.graph?.subgraphs?.values() ?? [])];
        nodes = graphs.flatMap((g) => g?.findNodesByType?.(NODE_CLASS) ?? []);
    } catch {
        nodes = [];
    }
    // Same lists INPUT_TYPES builds: the main dropdown holds models only (the
    // sentinel is a placeholder when there are none), the draft one keeps it as "off".
    const listFor = {
        model_selection: models.length ? models : [CUSTOM_MODEL_OPTION],
        draft_model_selection: [CUSTOM_MODEL_OPTION, ...models],
    };
    for (const n of nodes) {
        for (const [widgetName, choices] of Object.entries(listFor)) {
            const w = n.widgets?.find((ww) => ww.name === widgetName);
            if (!w || !w.options || !Array.isArray(w.options.values)) continue;
            w.options.values.length = 0;
            w.options.values.push(...choices);
            if (!choices.includes(w.value)) {
                dropped.push(`#${n.id}: ${String(w.value)}`);
                w.value = choices[0];
            }
        }
    }
    return dropped;
}

app.registerExtension({
    name: "EA_LMStudio.NodeExtras",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_CLASS) return;

        const defaults = collectDefaults(nodeData);

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            onConfigure?.apply(this, arguments);
            try {
                // A v1 remap is by name onto the current order, so it never also
                // needs the 2.x one (and their array lengths cannot coincide).
                if (!migrateLegacyWidgetValues(this, info?.widgets_values, defaults)) {
                    migratePromptFirst(this, info, defaults);
                } else {
                    this.properties[PROMPT_FIRST_FLAG] = true;
                }
                migrateCustomOverride(this, info);
            } catch (err) {
                console.error("[EA_LMStudio] Legacy workflow migration failed:", err);
            }
            growToFitWidgets(this);
        };

        /*
         * Keep the preview out of the saved workflow.
         *
         * The preview is display-only and is excluded from the API prompt, but
         * LiteGraph's serialize() still writes its text into widgets_values -
         * which would bake the last generated response into every workflow file
         * the user shares. It is always the last widget, so dropping its entry
         * cannot disturb the index of any real widget.
         */
        const onSerialize = nodeType.prototype.onSerialize;
        nodeType.prototype.onSerialize = function (info) {
            onSerialize?.apply(this, arguments);
            const index = this.widgets?.findIndex((w) => w.name === PREVIEW_WIDGET_NAME);
            if (index >= 0 && Array.isArray(info?.widgets_values) && info.widgets_values.length > index) {
                info.widgets_values.splice(index, 1);
            }
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            onExecuted?.apply(this, arguments);

            const text = Array.isArray(message?.text) ? message.text.join("") : "";
            const widget = getPreviewWidget(this);
            widget.value = text;

            growToFitWidgets(this);
            app.graph.setDirtyCanvas(true, false);
        };
    },

    async nodeCreated(node) {
        if (node.comfyClass !== NODE_CLASS) return;
        // New nodes start under the current rule; loaded ones are re-checked in onConfigure.
        node.properties = node.properties ?? {};
        node.properties[CUSTOM_OVERRIDE_FLAG] = true;
        node.properties[PROMPT_FIRST_FLAG] = true;

        const refreshWidget = node.widgets?.find((w) => w.name === "refresh_models");
        if (!refreshWidget) return;

        const originalCallback = refreshWidget.callback;

        refreshWidget.callback = async function (value) {
            if (!value) {
                if (originalCallback) originalCallback.call(this, value);
                return;
            }

            try {
                const resp = await api.fetchApi("/ea_lmstudio/refresh_models", {
                    method: "POST",
                });
                const data = await resp.json();

                if (data.success && data.models) {
                    const dropped = applyModelChoices(data.models);

                    toast("success", "LM Studio models refreshed", data.message);
                    if (dropped.length > 0) {
                        // Selections LM Studio no longer offers cannot be kept;
                        // say so instead of silently resetting them.
                        toast(
                            "warn",
                            "Stale model selections reset",
                            `${dropped.join(", ")} - pick from the refreshed list.`
                        );
                    }
                } else {
                    toast(
                        "warn",
                        "LM Studio model refresh failed",
                        data.message || "Unknown error - is LM Studio running with the server enabled?"
                    );
                }
            } catch (err) {
                toast("error", "LM Studio model refresh failed", String(err));
            }

            // Toggle back off so it acts like a one-shot button
            refreshWidget.value = false;

            if (originalCallback) originalCallback.call(this, false);
        };
    },

    /*
     * One check per page load: if the startup model fetch failed (LM Studio
     * not running yet, wrong port...), say so now instead of leaving the user
     * a silent "-- Custom --" dropdown to decode. A later successful refresh
     * clears the stored error, so this fires only while the problem stands.
     */
    async setup() {
        try {
            const resp = await api.fetchApi("/ea_lmstudio/models");
            if (!resp.ok) return;
            const data = await resp.json();
            if (!data.success && data.error) {
                toast(
                    "warn",
                    "LM Studio unreachable at startup",
                    `${data.error} The model dropdown stays empty until LM Studio is reachable - then toggle 'Refresh models'.`
                );
            }
        } catch (err) {
            console.debug("[EA_LMStudio] Startup model-status check skipped:", err);
        }
    },
});
