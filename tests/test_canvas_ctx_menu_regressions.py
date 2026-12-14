"""Regressions for the canvas right-click menu (Crash A).

The popup is rebuilt on every canvas render.  ``dpg.window`` is a context manager, so
the container is created inside ``__enter__`` and its ``finally`` pops the container
stack.  When the tag was still taken, ``add_window`` raised "Alias already exists" and
that ``finally`` popped a container that had never been pushed, surfacing as
``[1009] No container to pop`` *outside* the ``try`` that was meant to catch it, after
which every later ``add_*`` call lost its parent and the UI died.

These tests drive the real ``build_ui`` wiring (and, for the failure paths, the real
``render_node_canvas``) and cover the four scenarios from the crash report:

1. a normal render still builds a menu that opens on a real right-click and adds a node;
2. a stale ``canvas_context_menu`` tag injected before the render;
3. a level switch while the menu is open;
4. a preset switch while the menu is open.

Plus the failure modes that used to be fatal: a tag that cannot be deleted (the log's
"Alias already exists") and any exception raised while the menu items are built.
"""

from __future__ import annotations

import dearpygui.dearpygui as dpg
import pytest

from weasellm.ui import canvas as canvas_module
from weasellm.ui.app import build_ui
from weasellm.ui.state import AppState

from _legacy_loom import write_legacy_loom

CTX_TAG = "canvas_context_menu"
WINDOW = "mvAppItemType::mvWindowAppItem"
MENU_ITEM = "mvAppItemType::mvMenuItem"
TEXT = "mvAppItemType::mvText"


@pytest.fixture()
def ui():
    """A real (headless) studio UI plus its state, on the L0 graph-editor surface."""
    dpg.create_context()
    try:
        state = AppState()
        state.l0_edit_mode = True
        state.recompute()
        tags = build_ui(state)
        yield state, tags
    finally:
        dpg.destroy_context()


@pytest.fixture()
def legacy_ui(tmp_path):
    """The studio with an RC1-era project loaded (old L3 keys, legacy parameters)."""
    dpg.create_context()
    try:
        state = AppState()
        state.load_loom(write_legacy_loom(tmp_path / "old_project.loom"))
        state.l0_edit_mode = True
        tags = build_ui(state)
        yield state, tags
    finally:
        dpg.destroy_context()


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _render(tags) -> None:
    tags["refresh_all"]()
    assert dpg.does_item_exist("canvas_container")


def _walk(root):
    yield root
    for children in (dpg.get_item_children(root) or {}).values():
        for child in children or []:
            yield from _walk(child)


def _menu_item(user_data):
    for item in _walk(CTX_TAG):
        if dpg.get_item_type(item) == MENU_ITEM:
            if dpg.get_item_configuration(item).get("user_data") == user_data:
                return item
    return None


def _right_click(monkeypatch) -> bool:
    """Run the real right-click handler (with a deterministic cursor position)."""
    monkeypatch.setattr(dpg, "get_mouse_pos", lambda local=False: (220.0, 180.0))
    handlers = dpg.get_item_children("canvas_ctx_handler_reg", 1) or []
    assert handlers, "the canvas never registered its right-click handler"
    callback = dpg.get_item_configuration(handlers[0]).get("callback")
    assert callback is not None
    callback()
    return bool(dpg.get_item_configuration(CTX_TAG).get("show"))


def _refuse_to_delete_ctx_tag(monkeypatch):
    """Make only the menu tag undeletable, the way the log's native refusal behaved."""
    real_delete = dpg.delete_item

    def refusing_delete(tag, *args, **kwargs):
        if tag == CTX_TAG:
            raise RuntimeError("simulated native refusal to drop the popup alias")
        return real_delete(tag, *args, **kwargs)

    monkeypatch.setattr(dpg, "delete_item", refusing_delete)


def _render_canvas_into(host: str, state: AppState, **kwargs) -> None:
    canvas_module.render_node_canvas(
        host,
        state.blueprint,
        graph_key="root",
        state=state,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# 1. normal render: menu exists, right-click opens it, its items still work
# ---------------------------------------------------------------------------
def test_normal_render_builds_a_menu_that_opens_and_adds_a_node(ui, monkeypatch) -> None:
    state, tags = ui
    _render(tags)

    assert dpg.does_item_exist(CTX_TAG)
    assert dpg.get_item_type(CTX_TAG) == WINDOW
    config = dpg.get_item_configuration(CTX_TAG)
    assert config["popup"] is True and config["show"] is False

    assert _right_click(monkeypatch) is True
    assert dpg.get_item_configuration(CTX_TAG)["show"] is True

    item = _menu_item("Linear")
    assert item is not None, "the rebuilt menu lost its Add Node entries"
    before = [node.id for node in state.blueprint.graph.nodes]
    # DearPyGui calls item callbacks with (sender, app_data, user_data).
    dpg.get_item_configuration(item)["callback"](item, None, "Linear")
    after = [node.id for node in state.blueprint.graph.nodes]
    assert len(after) == len(before) + 1
    assert any(node.type == "Linear" for node in state.blueprint.graph.nodes)
    assert dpg.get_item_configuration(CTX_TAG)["show"] is False


# ---------------------------------------------------------------------------
# 2. stale tag injected before the render
# ---------------------------------------------------------------------------
def test_stale_tag_injected_before_render_is_replaced(ui, monkeypatch) -> None:
    state, tags = ui
    _render(tags)

    dpg.delete_item(CTX_TAG)
    stale = dpg.add_window(tag=CTX_TAG, popup=True, show=False)
    dpg.add_text("stale menu content", parent=stale)
    assert dpg.does_item_exist(CTX_TAG)

    _render(tags)  # the old code's `with ctx_menu:` path is what crashed here

    assert dpg.does_item_exist(CTX_TAG)
    children = dpg.get_item_children(CTX_TAG, 1) or []
    assert all(dpg.get_item_type(child) != TEXT for child in children), "stale content survived"
    assert _menu_item("Linear") is not None
    assert _right_click(monkeypatch) is True


# ---------------------------------------------------------------------------
# 3. level switch while the menu is open
# ---------------------------------------------------------------------------
def test_level_switch_with_menu_open_rebuilds_the_menu(ui, monkeypatch) -> None:
    state, tags = ui
    _render(tags)
    assert _right_click(monkeypatch) is True
    assert dpg.get_item_configuration(CTX_TAG)["show"] is True

    state.dive_into("L1", "llama_block")
    _render(tags)  # must rebuild, not raise

    assert state.nav_stack[-1] == ("L1", "llama_block")
    assert dpg.does_item_exist(CTX_TAG)
    assert dpg.get_item_configuration(CTX_TAG)["show"] is False
    assert _right_click(monkeypatch) is True
    attention = _menu_item("Attention")
    assert attention is not None  # L1 allow-list, menu rebuilt


# ---------------------------------------------------------------------------
# 4. preset switch while the menu is open
# ---------------------------------------------------------------------------
def test_preset_switch_with_menu_open_rebuilds_the_menu(ui, monkeypatch) -> None:
    state, tags = ui
    _render(tags)
    assert _right_click(monkeypatch) is True

    state.load_preset("moe")
    _render(tags)

    assert state.blueprint.meta.name.startswith("MoE")
    assert dpg.does_item_exist(CTX_TAG)
    assert _right_click(monkeypatch) is True
    assert _menu_item("Linear") is not None


# ---------------------------------------------------------------------------
# Failure paths that used to be fatal
# ---------------------------------------------------------------------------
def test_undeletable_stale_tag_is_not_fatal(ui, monkeypatch) -> None:
    """The log's "Alias already exists -> [1009]" path: the tag cannot be freed.

    Old code wrapped only ``dpg.window(...)`` (which creates nothing), so the
    ``[1009] No container to pop`` raised by ``with ctx_menu:`` escaped and took the
    canvas down.  The rebuild must instead be skipped, leaving the canvas usable.
    """
    state, tags = ui
    _render(tags)

    dpg.delete_item(CTX_TAG)
    dpg.add_window(tag=CTX_TAG, popup=True, show=False)
    _refuse_to_delete_ctx_tag(monkeypatch)

    _render(tags)  # Crash A used to surface right here

    # The canvas itself was still rendered (the node editor and its nodes exist).
    assert canvas_module._LIVE_EDITOR_ID is not None
    assert dpg.does_item_exist(canvas_module._LIVE_EDITOR_ID)

    monkeypatch.undo()
    _render(tags)
    assert dpg.does_item_exist(CTX_TAG)
    assert _menu_item("Linear") is not None
    assert _right_click(monkeypatch) is True


def test_level_switch_with_menu_open_and_an_undeletable_tag_is_survived(ui, monkeypatch) -> None:
    """Scenarios (3) + the log's alias collision together."""
    state, tags = ui
    _render(tags)
    assert _right_click(monkeypatch) is True

    _refuse_to_delete_ctx_tag(monkeypatch)
    state.dive_into("L1", "llama_block")
    _render(tags)  # old code: [1009] No container to pop

    assert state.nav_stack[-1] == ("L1", "llama_block")
    monkeypatch.undo()
    _render(tags)
    assert _menu_item("Attention") is not None


def test_menu_build_failure_never_aborts_the_canvas(monkeypatch) -> None:
    """An exception while the menu items are built must be contained.

    This calls the real ``render_node_canvas`` because the regression is that the
    failure used to escape it; ``dpg.add_menu_item`` is poisoned only for that call.
    """
    dpg.create_context()
    try:
        state = AppState()
        state.l0_edit_mode = True
        state.recompute()
        dpg.add_window(tag="ctx_host")
        real_add_menu_item = dpg.add_menu_item

        def exploding_add_menu_item(*args, **kwargs):
            raise RuntimeError("simulated menu-build failure")

        monkeypatch.setattr(dpg, "add_menu_item", exploding_add_menu_item)
        _render_canvas_into(
            "ctx_host",
            state,
            on_add_node=lambda node_type, anchor: None,
            allowed_node_types=["Linear"],
        )

        monkeypatch.setattr(dpg, "add_menu_item", real_add_menu_item)
        _render_canvas_into(
            "ctx_host",
            state,
            on_add_node=lambda node_type, anchor: None,
            allowed_node_types=["Linear"],
        )
        assert dpg.does_item_exist(CTX_TAG), "the menu must rebuild after a failed attempt"
        assert _menu_item("Linear") is not None
    finally:
        dpg.destroy_context()


# ---------------------------------------------------------------------------
# The user's suspicion: an OLD .loom project
# ---------------------------------------------------------------------------
def test_old_loom_renders_and_switches_levels_without_1009(legacy_ui, monkeypatch) -> None:
    """Old project (bare L3 key, legacy params): render, open menu, switch levels."""
    state, tags = legacy_ui
    assert "attn" in state.blueprint.l3_graphs  # legacy bare key, restored verbatim

    for _ in range(3):
        _render(tags)
        assert dpg.does_item_exist(CTX_TAG)

    assert _right_click(monkeypatch) is True
    assert dpg.get_item_configuration(CTX_TAG)["show"] is True

    state.dive_into("L1", "llama_block")
    _render(tags)
    assert state.nav_stack[-1] == ("L1", "llama_block")
    assert _menu_item("Attention") is not None  # L1 allow-list, menu rebuilt
    assert _right_click(monkeypatch) is True

    state.dive_into("L3", "attn")
    _render(tags)
    assert state.nav_stack[-1][0] == "L3"
    assert dpg.does_item_exist(CTX_TAG)

    state.load_preset("photon_mod_loop")
    _render(tags)
    assert _menu_item("Linear") is not None
    assert _right_click(monkeypatch) is True
