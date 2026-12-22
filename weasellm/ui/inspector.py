"""GlobalConfig inspector panel."""

from __future__ import annotations

import contextlib
from typing import Callable

import dearpygui.dearpygui as dpg

from weasellm.compiler.loop_regions import analyze_loops, loop_controller_times
from weasellm.compiler.loop_semantics import node_loop_spec, repeat_spec
from weasellm.hardware import PROFILE_SPECS, detect_hardware_profile, resolve_profile
from weasellm.registry.capabilities import (
    DEFAULT_MOD_ROUTING_MODE,
    EXPERIMENTAL_BADGE,
    CapabilityStatus,
    apply_linear_mechanism_constraints,
    capabilities_for,
    canonical_value_from_label,
    experimental_values,
    gui_label,
    has_gui_enum,
    hidden_values,
    is_ineffective_parameter,
    linear_mechanism_incompatibilities,
    selectable_values,
    strip_display_decoration,
)
from weasellm.registry.nodes import NODE_REGISTRY
from weasellm.ui.canvas import get_selected_node_ids
from weasellm.ui.i18n import LOOP_PARAMETERS, is_en, t
from weasellm.ui.state import AppState
from weasellm.ui.theme import draw_inverted_header, get_active_theme, get_tokens

#: Suffix appended to a selectable-but-experimental combo entry.  Presentation only: see
#: :data:`weasellm.registry.capabilities.EXPERIMENTAL_BADGE`.  Kept under this name for
#: callers/tests that imported the private constant before it moved to the registry.
_EXPERIMENTAL_BADGE = EXPERIMENTAL_BADGE


def _combo_value(
    mapping: dict[str, str] | None,
    label: object,
    *,
    node_type: str | None = None,
    parameter: str | None = None,
) -> str:
    """Resolve a combo label to the bare registry value stored on the node.

    ``mapping`` is the label -> value table built by :func:`_combo_options` from the
    capability registry.  A widget callback can still run with no table (an older
    project carries a parameter the current table does not describe, or a rebuild
    replaced the table under a live popup).  The old code called ``mapping.get(...)``
    unconditionally, so a ``None`` table raised ``AttributeError: 'NoneType' object
    has no attribute 'get'`` inside the callback and aborted the whole inspector
    refresh.

    A direct table lookup is not sufficient either: a widget may hand back a label whose
    decoration differs from the table key (DearPyGui/GUI versions vary the badge spacing
    or append a Chinese suffix), and an old project may store one of those labels.  Those
    labels are resolved back to one of the table's values (or the registry's
    :func:`selectable_values`) by :func:`canonical_value_from_label`; the badge is never
    written into a parameter.  Unknown labels still fall back to their raw text so a
    hand-written or legacy parameter is not destroyed.
    """
    text = str(label)
    if mapping and text in mapping:
        return mapping[text]
    values: tuple[str, ...] = tuple(dict.fromkeys(mapping.values())) if mapping else ()
    if node_type is not None and parameter is not None:
        values = tuple(dict.fromkeys((*values, *selectable_values(node_type, parameter))))
    resolved = canonical_value_from_label(text, values) if values else None
    if resolved is not None:
        return resolved
    if mapping:
        stripped = text.strip()
        if stripped in mapping:
            return mapping[stripped]
    # No table and no registry context: still never write an obvious display badge into a
    # parameter.  Unknown plain text (e.g. a removed legacy field) is preserved verbatim.
    return strip_display_decoration(text)


def _is_legacy_parameter(node_type: str, parameter: str) -> bool:
    """True for a string field the current node spec and capability registry do not know.

    Old projects carry parameters that a later release removed or renamed.  Nothing in
    the current registry describes them, so the inspector cannot offer a valid value
    set; showing them read-only keeps the value visible (and saved) without pretending
    an edit would change the model.
    """
    spec = NODE_REGISTRY.get(node_type)
    if spec is not None and parameter in spec.default_params:
        return False
    return not capabilities_for(node_type, parameter)


_LEGACY_PARAMETER_NOTE = (
    "{parameter}：旧工程遗留字段，当前注册表已不再认识它（可能已被移除或改名），"
    "代码生成器不会读取；这里只读展示，避免把无效果的修改存回工程。 / legacy field "
    "unknown to the current registry (removed or renamed); codegen never reads it, so "
    "it is displayed read-only."
)


def _combo_options(node_type: str, parameter: str) -> tuple[list[str], dict[str, str]]:
    """(labels, label -> value) for a capability-driven picker.

    The value list comes from :mod:`weasellm.registry.capabilities`; this module keeps
    no enum of its own.  ``NOT_IMPLEMENTED`` / ``UNEXPOSED`` values are not offered, and
    an ``EXPERIMENTAL`` value stays selectable with a visible badge.
    """
    labels: list[str] = []
    mapping: dict[str, str] = {}
    for value in selectable_values(node_type, parameter):
        label = gui_label(node_type, parameter, value)
        labels.append(label)
        mapping[label] = value
    return labels, mapping


def _option_notes(node_type: str, parameter: str) -> tuple[list[str], str]:
    """(tooltip lines, short visible summary) explaining hidden/experimental options."""
    tooltip: list[str] = []
    hidden = hidden_values(node_type, parameter)
    for row in hidden:
        tag = "未实现" if row.status is CapabilityStatus.NOT_IMPLEMENTED else "不开放"
        tooltip.append(f"{row.value} — {tag} ({row.status.value}): {row.reason}")
    experimental = experimental_values(node_type, parameter)
    for row in experimental:
        tooltip.append(f"{row.value} — 实验性 (EXPERIMENTAL): {row.caveat}")
    # A SUPPORTED value can still carry a caveat that the user must see before choosing
    # it (e.g. the leaky MoD 'legacy' router).  Never hide that behind an experiment badge.
    seen = {row.value for row in experimental}
    for row in capabilities_for(node_type, parameter):
        if row.value in seen or not row.caveat or not row.selectable:
            continue
        tooltip.append(f"{row.value} — {row.caveat}")
    if hidden:
        names = ", ".join(row.value for row in hidden)
        summary = f"不可选: {names}（{hidden[0].status.value}，悬停查看原因）"
    elif tooltip:
        summary = "实验性选项已用 [EXPERIMENTAL] 标注"
    else:
        summary = ""
    return tooltip, summary


def param_display_label(node_type: str, parameter: str) -> str:
    """Visible Inspector label for ``parameter``; the stored key is never changed.

    Loop-related parameters (``Repeat.mode``, ``body_layers``, ``times``, ...) get a bilingual
    execution-oriented label so they cannot be mistaken for a physical layer count.
    Every other parameter keeps its raw key label.
    """
    if parameter in LOOP_PARAMETERS.get(node_type, ()):
        return t(f"param.{node_type}.{parameter}.label")
    return parameter


def param_display_hint(node_type: str, parameter: str) -> str:
    """Bilingual explanation for a loop-related Inspector parameter (or ``""``)."""
    if parameter in LOOP_PARAMETERS.get(node_type, ()):
        return t(f"param.{node_type}.{parameter}.hint")
    return ""


def _find_selected_node(state: AppState):
    sel = get_selected_node_ids()
    if not sel:
        return None
    nid = sel[0]
    g = state._active_graph_obj()
    return next((n for n in g.nodes if n.id == nid), None)

_PLAIN_BLUEPRINT_NAMES: dict[str, str] = {
    "Llama-Style Baseline": "标准堆叠模型",
    "Looped Transformer": "循环共享模型",
    "Looped Transformer (16 layers × 2 passes)": "16 层 × 2 遍循环模型",
    "MoE (8x2 Experts)": "多专家分工模型",
    "PHOTON Hierarchical": "分层压缩模型",
    "YOCO (跨层 KV 共享)": "跨层 KV 共享模型",
}


def render_inspector_panel(
    parent_tag: int | str,
    state: AppState,
    on_change: Callable[[], None],
    show_header: bool = True,
) -> None:
    dpg.delete_item(parent_tag, children_only=True)
    gc = state.blueprint.global_config
    ps = gc.proxy_scale

    raw_name = state.blueprint.meta.name
    bp_name = _PLAIN_BLUEPRINT_NAMES.get(raw_name, raw_name) if (state.plain_mode and not is_en()) else raw_name
    if show_header and get_active_theme() == "amber":
        draw_inverted_header(
            parent_tag,
            "[01]",
            "模型核心参数" if not is_en() else "MODEL PARAMETERS",
            bp_name,
        )
    elif show_header:
        dpg.add_text(f"{'Blueprint' if is_en() else '当前蓝图'}: {bp_name}", parent=parent_tag, color=(180, 220, 255))
        dpg.add_separator(parent=parent_tag)
        dpg.add_text(t("panel.inspector") if (state.plain_mode or is_en()) else "Global Config ($vars)", parent=parent_tag)

    def _update_int(field: str, val: int) -> None:
        setattr(gc, field, max(1, int(val)))
        state.recompute()
        on_change()

    def _add_int_with_tip(label: str, field: str, val: int, step: int, tip: str) -> None:
        item = dpg.add_input_int(
            label=label,
            default_value=val,
            step=step,
            user_data=field,
            parent=parent_tag,
            callback=lambda s, a, f: _update_int(f, a),
        )
        with dpg.tooltip(item):
            dpg.add_text(tip)

    if is_en():
        _add_int_with_tip("d_model (width)", "d_model", gc.d_model, 64, "Vector size of each token")
        _add_int_with_tip("n_heads", "n_heads", gc.n_heads, 1, "Attention heads, must divide d_model")
        _add_int_with_tip("n_kv_heads (GQA)", "n_kv_heads", gc.n_kv_heads, 1, "KV groups, must divide n_heads")
        _add_int_with_tip("n_layers", "n_layers", gc.n_layers, 1, "Number of stacked transformer blocks")
        _add_int_with_tip("vocab_size", "vocab_size", gc.vocab_size, 1000, "Tokenizer vocabulary size")
    elif state.plain_mode:
        _add_int_with_tip("大脑宽度", "d_model", gc.d_model, 64, "每个 Token 的向量维度（模型宽度）")
        _add_int_with_tip("注意力头数", "n_heads", gc.n_heads, 1, "同时关注上下文的不同视角数量")
        _add_int_with_tip("KV 分组头数", "n_kv_heads", gc.n_kv_heads, 1, "省显存用的分组头数（需整除注意力头数）")
        _add_int_with_tip("思考层数", "n_layers", gc.n_layers, 1, "主干网络重复堆叠的层数")
        _add_int_with_tip("词汇量", "vocab_size", gc.vocab_size, 1000, "模型认识的词表大小")
    else:
        _add_int_with_tip("d_model", "d_model", gc.d_model, 64, "每个 Token 的向量维度（模型宽度）")
        _add_int_with_tip("n_heads", "n_heads", gc.n_heads, 1, "注意力头数（必须能整除 d_model）")
        _add_int_with_tip("n_kv_heads", "n_kv_heads", gc.n_kv_heads, 1, "KV 分组头数（GQA 省显存用，需整除 n_heads）")
        _add_int_with_tip("n_layers", "n_layers", gc.n_layers, 1, "主干网络重复堆叠的层数")
        _add_int_with_tip("vocab_size", "vocab_size", gc.vocab_size, 1000, "词表大小（决定嵌入层与输出头参数量）")

    prof_ids = ["auto", *PROFILE_SPECS.keys()]
    dpg.add_combo(
        label="Target GPU" if is_en() else "目标硬件配置",
        items=prof_ids,
        default_value=gc.target_profile,
        parent=parent_tag,
        callback=lambda s, a: (setattr(gc, "target_profile", a), state.recompute(), on_change()),
    )
    resolved = resolve_profile(gc.target_profile)
    _, hw_name = detect_hardware_profile()
    hw_msg = (
        f"  {resolved.label_en} | dtype={resolved.dtype}"
        if is_en()
        else f"  本机: {hw_name} -> 推荐 {resolved.dtype} ({resolved.note_zh})"
    )
    hw_col = get_tokens()["text_secondary"] if get_active_theme() == "amber" else (150, 215, 255)
    dpg.add_text(hw_msg, parent=parent_tag, wrap=340, color=hw_col)
    if not state.plain_mode:
        dpg.add_separator(parent=parent_tag)
        dpg.add_text(f"Proxy: vocab={ps.vocab_size}, d={ps.d_model}, ratio={ps.layer_ratio}", parent=parent_tag)

    sel_node = _find_selected_node(state)
    if sel_node is not None:
        dpg.add_separator(parent=parent_tag)
        dpg.add_text(f"选中节点参数: {sel_node.id}" if not is_en() else f"Selected node: {sel_node.id}", parent=parent_tag, color=(255, 215, 130))

        # Parameter widgets currently rendered, keyed by parameter name.  Used to
        # refresh dependent editors (mask_type / attn_mode / attn_softcap) when a
        # mechanism switch rewrites them to a valid linear-attention combination.
        param_widgets: dict[str, object] = {}

        def _sync_widget_value(key: str, value: object) -> None:
            widget = param_widgets.get(key)
            if widget is None or not dpg.does_item_exist(widget):
                return
            try:
                if dpg.get_item_type(widget) == "mvAppItemType::mvCombo":
                    _labels, mapping = _combo_options(sel_node.type, key)
                    label = next(
                        (lbl for lbl, bare in mapping.items() if bare == value),
                        str(value),
                    )
                    dpg.set_value(widget, label)
                else:
                    dpg.set_value(widget, value)
            except Exception:  # noqa: BLE001 - a half-rebuilt panel must not abort the edit
                pass

        def _linear_note(fixes: list[tuple[str, object, object]]) -> str:
            changes = ", ".join(
                f"{parameter}: {previous!r} -> {required!r}"
                for parameter, previous, required in fixes
            )
            return (
                "mechanism='linear' 只实现因果前缀扫描；已自动调整 "
                f"{changes}（依赖参数已改为受支持值）。 / mechanism='linear' "
                f"implements the causal prefix scan only; adjusted {changes} to "
                "the supported value(s)."
            )

        def _set_node_param(key: str, val) -> None:
            if sel_node.params.get(key) == val:
                needs_linear_fix = (
                    key == "mechanism"
                    and str(val) == "linear"
                    and bool(
                        linear_mechanism_incompatibilities(sel_node.type, sel_node.params)
                    )
                )
                if not needs_linear_fix:
                    # A live InputText callback already committed this exact value;
                    # pressing Enter must commit (stay) without adding a duplicate undo
                    # snapshot or re-running a normalisation that changes nothing.
                    return
            state.history.push(state.blueprint)
            sel_node.params[key] = val
            if key == "mechanism" and str(val) == "linear":
                fixes = apply_linear_mechanism_constraints(sel_node.type, sel_node.params)
                if fixes:
                    for parameter, _previous, required in fixes:
                        _sync_widget_value(parameter, required)
                    note = _linear_note(fixes)
                    state.last_log = note
                    with contextlib.suppress(Exception):
                        dpg.add_text(
                            note,
                            parent=parent_tag,
                            wrap=340,
                            color=(255, 180, 120),
                        )
            state.recompute()
            on_change()

        def _head_count(key: str) -> int:
            """Effective integer for ``n_heads`` / ``n_kv_heads`` (``$var`` -> config)."""
            raw = sel_node.params.get(key, f"${key}")
            if isinstance(raw, bool):
                return max(1, int(getattr(gc, key)))
            if isinstance(raw, int):
                return max(1, raw)
            if isinstance(raw, str) and raw.startswith("$"):
                return max(1, int(getattr(gc, key)))
            try:
                return max(1, int(raw))
            except (TypeError, ValueError):
                return max(1, int(getattr(gc, key)))

        def _set_heads(key: str, val) -> None:
            """Write an int head count with GQA clamping (RC1 B6).

            These used to be free-text ``mvInputText`` widgets, so ``"8"`` became a
            string.  The int widget keeps them numeric and keeps ``n_kv_heads <=
            n_heads`` (the linter requires ``n_heads % n_kv_heads == 0``).
            """
            value = max(1, int(val))
            state.history.push(state.blueprint)
            if key == "n_heads":
                value = min(value, max(1, int(gc.d_model)))
                sel_node.params["n_heads"] = value
                if _head_count("n_kv_heads") > value:
                    sel_node.params["n_kv_heads"] = value
            else:
                sel_node.params["n_kv_heads"] = max(1, min(value, _head_count("n_heads")))
            state.recompute()
            on_change()

        # The inspector must offer every parameter the node's registry spec defines,
        # even when an older preset/project never materialised that key in its params
        # dict (e.g. the bundled llama preset's Attention has no ``mechanism`` key, so
        # the picker used to be missing entirely and linear attention was unreachable).
        spec = NODE_REGISTRY.get(sel_node.type)
        default_params = dict(spec.default_params) if spec is not None else {}
        editor_params = list(sel_node.params.items())
        for _default_key, _default_value in default_params.items():
            if _default_key not in sel_node.params:
                editor_params.append((_default_key, _default_value))

        for k, v in editor_params:
            if isinstance(v, (list, dict)) or k in ("init_code", "forward_code", "label"):
                continue
            # Display-only label: the stored key stays ``k`` (``times`` etc.) and every
            # callback writes that same key.  Handles the `$n_layers` string form too.
            display_label = param_display_label(sel_node.type, k)
            if is_ineffective_parameter(sel_node.type, k):
                # Read-only on purpose: accepted silently for older projects but never
                # read by codegen.  Keep the value visible without an explanatory note
                # (the note was pure warning noise for every legacy field).
                param_widgets[k] = dpg.add_input_text(
                    label=display_label,
                    default_value=str(v),
                    readonly=True,
                    user_data=k,
                    parent=parent_tag,
                )
                continue
            if k in ("n_heads", "n_kv_heads") and not isinstance(v, bool):
                # B6: proper int widget (with clamping) instead of free text.
                max_heads = _head_count("n_heads") if k == "n_kv_heads" else max(1, int(gc.d_model))
                param_widgets[k] = dpg.add_input_int(
                    label=display_label,
                    default_value=_head_count(k),
                    step=1,
                    min_value=1,
                    max_value=max_heads,
                    min_clamped=True,
                    max_clamped=True,
                    user_data=k,
                    parent=parent_tag,
                    callback=lambda s, a, key: _set_heads(key, a),
                )
                continue
            if k == "subgraph" and sel_node.type == "Repeat":
                # B2: the Repeat target is chosen from the registered subgraphs (the
                # "New Block Subgraph" action therefore shows up here immediately).
                options = sorted(state.blueprint.subgraphs)
                current = str(v)
                if current and current not in options:
                    options = [current, *options]
                param_widgets[k] = dpg.add_combo(
                    label=display_label,
                    items=options or [""],
                    default_value=current or (options[0] if options else ""),
                    user_data=k,
                    parent=parent_tag,
                    callback=lambda s, a, key: _set_node_param(key, str(a)),
                )
                continue
            if isinstance(v, bool):
                param_widgets[k] = dpg.add_checkbox(label=display_label, default_value=v, user_data=k, parent=parent_tag, callback=lambda s, a, key: _set_node_param(key, bool(a)))
            elif isinstance(v, int):
                param_widgets[k] = dpg.add_input_int(label=display_label, default_value=v, user_data=k, parent=parent_tag, callback=lambda s, a, key: _set_node_param(key, int(a)))
            elif isinstance(v, float):
                param_widgets[k] = dpg.add_input_float(label=display_label, default_value=v, step=0.1, user_data=k, parent=parent_tag, callback=lambda s, a, key: _set_node_param(key, round(float(a), 4)))
            elif isinstance(v, str) and has_gui_enum(sel_node.type, k):
                # Enum-like argument: the capability registry decides the options, so an
                # unimplemented value can no longer be selected and silently degraded.
                labels, mapping = _combo_options(sel_node.type, k)
                # ``_combo_options`` is registry-derived and always returns a dict, but a
                # stale/renamed parameter must never be able to hand this block a ``None``
                # table: both the default-selection scan and the callback would raise
                # ``AttributeError: 'NoneType' object has no attribute 'get'``.
                labels = list(labels or [])
                mapping = dict(mapping or {})
                # A legacy project may still carry a decorated display label; display it
                # under the picker's current label while the callback writes the bare value.
                current = _combo_value(
                    mapping, v, node_type=sel_node.type, parameter=k
                )
                default_label = next(
                    (label for label, value in mapping.items() if value == current), current
                )

                def _make_combo_callback(_mapping, _key):
                    # DearPyGui fills every parameter beyond the third with ``None``
                    # (it passes sender/app_data/user_data, then None for arity > 3).
                    # Capturing the label table as a 4th default parameter therefore
                    # handed the callback ``None`` on a real click and crashed the edit.
                    # Capture through a closure and keep the DPG signature exactly 3.
                    def _on_combo(_sender, _app_data, _user_data):
                        _set_node_param(
                            _key,
                            _combo_value(
                                _mapping,
                                _app_data,
                                node_type=sel_node.type,
                                parameter=_key,
                            ),
                        )

                    return _on_combo

                combo = dpg.add_combo(
                    label=display_label,
                    items=labels,
                    default_value=default_label,
                    user_data=k,
                    parent=parent_tag,
                    callback=_make_combo_callback(mapping, k),
                )
                param_widgets[k] = combo
                tooltip_lines, summary = _option_notes(sel_node.type, k)
                if tooltip_lines:
                    with dpg.tooltip(combo):
                        dpg.add_text("\n".join(tooltip_lines), wrap=460)
                if summary:
                    dpg.add_text(
                        summary,
                        parent=parent_tag,
                        wrap=340,
                        color=(210, 150, 120),
                    )
            elif isinstance(v, str) and _is_legacy_parameter(sel_node.type, k):
                # A field the current node spec and the capability registry no longer
                # know: removed or renamed by a newer release.  Read-only, because an
                # editor would store a value codegen never reads.
                param_widgets[k] = dpg.add_input_text(
                    label=display_label,
                    default_value=str(v),
                    readonly=True,
                    user_data=k,
                    parent=parent_tag,
                )
                dpg.add_text(
                    _LEGACY_PARAMETER_NOTE.format(parameter=k),
                    parent=parent_tag,
                    wrap=340,
                    color=(210, 150, 120),
                )
            elif isinstance(v, str):
                param_widgets[k] = dpg.add_input_text(label=display_label, default_value=v, user_data=k, parent=parent_tag, callback=lambda s, a, key: _set_node_param(key, str(a)))

            # Loop-related parameters get a visible bilingual explanation (and the same
            # text as a tooltip).  Display-only: the stored key is still ``k``.
            hint = param_display_hint(sel_node.type, k)
            if hint:
                widget = param_widgets.get(k)
                if widget is not None:
                    with contextlib.suppress(Exception):
                        with dpg.tooltip(widget):
                            dpg.add_text(hint, wrap=460)
                dpg.add_text(
                    hint,
                    parent=parent_tag,
                    wrap=340,
                    color=(150, 190, 230),
                )

        if (
            sel_node.type in ("Attention", "SDPA_Core")
            and str(sel_node.params.get("mechanism", "sdpa")) == "linear"
        ):
            _extra = "、attn_mode='self'" if sel_node.type == "Attention" else ""
            dpg.add_text(
                "mechanism='linear' 只实现因果前缀扫描："
                f"mask_type='causal'{_extra}、attn_softcap=0。切换为线性机制时，"
                "不兼容的依赖参数会自动改为受支持值并在下方显示更改内容。 / "
                "linear attention implements the causal prefix scan only; incompatible "
                "dependent parameters are switched to supported values with a visible note.",
                parent=parent_tag,
                wrap=340,
                color=(210, 150, 120),
            )

        # Loop controller: per-component weight sharing across passes.  The Loop node is
        # a pure controller, so the controls target the components of the body region
        # (a Repeat's subgraph components or direct body modules) and write their
        # node-level weight_binding (explicit + serializable).
        if sel_node.type == "Loop":
            dpg.add_separator(parent=parent_tag)
            dpg.add_text(t("loop.sharing.title"), parent=parent_tag, color=(130, 200, 255))
            analysis = analyze_loops(state.blueprint)
            region = analysis.regions.get(sel_node.id)
            if region is None:
                dpg.add_text(
                    t("loop.sharing.no_region"),
                    parent=parent_tag,
                    wrap=340,
                    color=(230, 150, 140),
                )
            else:
                groups = {
                    "attention": ("Attention", "MLA", "SDPA_Core"),
                    "ffn": ("SwiGLU", "MoE"),
                    "norm": ("RMSNorm", "Norm"),
                }
                node_map = {n.id: n for n in state.blueprint.graph.nodes}
                members_by_group: dict[str, list] = {key: [] for key in groups}
                blocks = 0
                for bid in region.body_order:
                    bn = node_map.get(bid)
                    if bn is None:
                        continue
                    if bn.type == "Repeat":
                        spec_b = repeat_spec(bn.params, state.blueprint)
                        blocks += max(1, spec_b.physical_count)
                        sg = state.blueprint.subgraphs.get(
                            str(bn.params.get("subgraph", ""))
                        )
                        comps = sg.nodes if sg is not None else []
                    elif bn.type in ("Add", "Chunk", "Unchunk", "Split", "Concat", "Reshape", "Permute", "MathOp", "Activation", "RoPE"):
                        comps = []
                    else:
                        blocks += 1
                        comps = [bn]
                    for sn in comps:
                        for gkey, types in groups.items():
                            if sn.type in types:
                                members_by_group[gkey].append(sn)
                blocks = max(1, blocks)
                passes = loop_controller_times(sel_node.params, state.blueprint)
                shared_labels: list[str] = []
                for group_key, members in members_by_group.items():
                    if not members:
                        continue
                    label = t(f"loop.sharing.{group_key}")

                    def _is_shared(sn) -> bool:
                        wb = sn.params.get("weight_binding")
                        return (
                            isinstance(wb, dict)
                            and str(wb.get("mode", "unique"))
                            in ("repeat_shared", "group_shared", "explicit")
                        )

                    all_shared = all(_is_shared(sn) for sn in members)

                    def _make_group_callback(_members):
                        # Keep the DPG callback signature at exactly 3 parameters: capture
                        # the member list by closure, never as a 4th default parameter.
                        def _on_group(_sender, _app_data, _user_data):
                            shared = bool(_app_data)
                            state.history.push(state.blueprint)
                            for sn in _members:
                                sn.params["weight_binding"] = {
                                    "mode": "repeat_shared" if shared else "unique"
                                }
                            state.recompute()
                            on_change()

                        return _on_group

                    widget = dpg.add_checkbox(
                        label=label,
                        default_value=all_shared,
                        user_data=f"loop_share_{group_key}",
                        parent=parent_tag,
                        callback=_make_group_callback(members),
                    )
                    param_widgets[f"loop_share_{group_key}"] = widget
                    if all_shared:
                        shared_labels.append(label)
                dpg.add_text(
                    t(
                        "loop.sharing.summary",
                        blocks=blocks,
                        passes=passes,
                        execution=blocks * passes,
                        shared=", ".join(shared_labels) if shared_labels else "—",
                    ),
                    parent=parent_tag,
                    wrap=340,
                    color=(180, 235, 180),
                )
                dpg.add_text(
                    t("loop.sharing.region_note"),
                    parent=parent_tag,
                    wrap=340,
                    color=(150, 190, 230),
                )
                dpg.add_text(
                    t("loop.sharing.hint"),
                    parent=parent_tag,
                    wrap=340,
                    color=(150, 190, 230),
                )
        elif sel_node.type == "Repeat":
            spec = node_loop_spec(sel_node.type, sel_node.params, state.blueprint)
            dpg.add_separator(parent=parent_tag)
            dpg.add_text(t("loop.sharing.title"), parent=parent_tag, color=(130, 200, 255))
            if spec.is_loop:
                sg_name = str(sel_node.params.get("subgraph", ""))
                sg = state.blueprint.subgraphs.get(sg_name)
                groups = {
                    "attention": ("Attention", "MLA", "SDPA_Core"),
                    "ffn": ("SwiGLU", "MoE"),
                    "norm": ("RMSNorm", "Norm"),
                }
                shared_labels: list[str] = []
                for group_key, node_types in groups.items():
                    members = [sn for sn in (sg.nodes if sg else []) if sn.type in node_types]
                    if not members:
                        continue

                    def _is_shared(sn) -> bool:
                        wb = sn.params.get("weight_binding")
                        return (
                            isinstance(wb, dict)
                            and str(wb.get("mode", "unique"))
                            in ("repeat_shared", "group_shared", "explicit")
                        )

                    all_shared = bool(members) and all(_is_shared(sn) for sn in members)

                    label = t(f"loop.sharing.{group_key}")

                    def _make_group_callback(_members):
                        # Same DPG arity rule as the combo above: never use a 4th
                        # default parameter to capture the member list -- DearPyGui
                        # would pass None for it and the checkbox would raise
                        # ``TypeError: 'NoneType' object is not callable``.
                        def _on_group(_sender, _app_data, _user_data):
                            shared = bool(_app_data)
                            state.history.push(state.blueprint)
                            for sn in _members:
                                sn.params["weight_binding"] = {
                                    "mode": "repeat_shared" if shared else "unique"
                                }
                            state.recompute()
                            on_change()

                        return _on_group

                    widget = dpg.add_checkbox(
                        label=label,
                        default_value=all_shared,
                        user_data=f"loop_share_{group_key}",
                        parent=parent_tag,
                        callback=_make_group_callback(members),
                    )
                    param_widgets[f"loop_share_{group_key}"] = widget
                    if all_shared:
                        shared_labels.append(label)
                dpg.add_text(
                    t(
                        "loop.sharing.summary",
                        blocks=spec.body_layers,
                        passes=spec.times,
                        execution=spec.execution_count,
                        shared=", ".join(shared_labels) if shared_labels else "—",
                    ),
                    parent=parent_tag,
                    wrap=340,
                    color=(180, 235, 180),
                )
                dpg.add_text(
                    t("loop.sharing.hint"),
                    parent=parent_tag,
                    wrap=340,
                    color=(150, 190, 230),
                )
            else:
                dpg.add_text(
                    t("loop.sharing.stack_note"),
                    parent=parent_tag,
                    wrap=340,
                    color=(150, 190, 230),
                )

        # Visible warning, not just a combo tooltip: a leaky MoD router on an
        # autoregressive path is a training defect, and export/Wind Tunnel will refuse it.
        try:
            mod_active = float(sel_node.params.get("mod_capacity", 1.0)) < 1.0
        except (TypeError, ValueError):
            mod_active = False
        if mod_active:
            mod_mode = str(sel_node.params.get("routing_mode", DEFAULT_MOD_ROUTING_MODE))
            if mod_mode != DEFAULT_MOD_ROUTING_MODE:
                dpg.add_text(
                    f"⚠ routing_mode={mod_mode!r} leaks future tokens during training "
                    "(full-sequence top-k). Export and the Wind Tunnel refuse it; "
                    f"use routing_mode={DEFAULT_MOD_ROUTING_MODE!r} to train.",
                    parent=parent_tag,
                    wrap=340,
                    color=(255, 120, 120),
                )

        if sel_node.type in ("Linear", "RMSNorm", "SwiGLU", "Attention"):
            dpg.add_separator(parent=parent_tag)
            dpg.add_text("Weight Binding", parent=parent_tag, color=(180, 225, 255))
            wb = sel_node.params.get("weight_binding")
            if not isinstance(wb, dict):
                wb = {}
            wb_mode = str(wb.get("mode", "unique"))
            wb_modes = ["unique", "repeat_shared", "group_shared", "explicit"]

            def _set_wb(field: str, val: str) -> None:
                state.history.push(state.blueprint)
                cur_wb = sel_node.params.get("weight_binding")
                new_wb = dict(cur_wb) if isinstance(cur_wb, dict) else {}
                new_wb[field] = val
                sel_node.params["weight_binding"] = new_wb
                state.recompute()
                on_change()

            dpg.add_combo(
                label="mode",
                items=wb_modes,
                default_value=wb_mode if wb_mode in wb_modes else "unique",
                parent=parent_tag,
                callback=lambda s, a: _set_wb("mode", str(a)),
            )
            if wb_mode == "group_shared":
                dpg.add_input_text(
                    label="group_id",
                    default_value=str(wb.get("group_id", "")),
                    parent=parent_tag,
                    callback=lambda s, a: _set_wb("group_id", str(a)),
                )
            elif wb_mode == "explicit":
                dpg.add_input_text(
                    label="bind_to",
                    default_value=str(wb.get("bind_to", "")),
                    parent=parent_tag,
                    callback=lambda s, a: _set_wb("bind_to", str(a)),
                )
            status_txt = f"Status: {wb_mode}" if wb_mode == "unique" else f"Status: shared ({wb_mode})"
            dpg.add_text(status_txt, parent=parent_tag, color=(160, 230, 170) if wb_mode != "unique" else (180, 180, 180))
