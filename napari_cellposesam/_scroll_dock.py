"""The cellpose dock widget, in a scroll area, with the Cell groups section below it.

napari docks a plugin widget without a scroll bar, so a widget taller than the window
gets squashed and its text cut off. This wraps the cellpose widget (widget_wrapper) in a
scroll area and adds the collapsible Cell groups section underneath. Attribute access
and calls are forwarded to the cellpose magicgui widget, so code that used the widget
directly (widget.model_type, widget(), widget.reset_choices, ...) keeps working; only
`widget.native` is the scroll area itself, because that is what napari docks.
"""
from qtpy.QtWidgets import QFrame, QScrollArea

from ._dock_widget import widget_wrapper


class CellposeDock(QScrollArea):
    def __init__(self, mgui, viewer=None):
        super().__init__()
        self._mgui = mgui
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setWidget(mgui.native)
        from ._cell_groups import add_cell_groups_section

        add_cell_groups_section(mgui, viewer)
        self._heights_locked = False

    @property
    def native(self):
        # napari docks `widget.native` when a widget has one (napari._qt.utils.combine_widgets);
        # return the scroll area itself so napari docks it, not the bare cellpose widget inside it
        return self

    def __getattr__(self, name):
        # only called for names QScrollArea doesn't have: forward them to the magicgui widget
        mgui = self.__dict__.get("_mgui")
        if mgui is None or name.startswith("__"):
            raise AttributeError(name)
        return getattr(mgui, name)

    def __call__(self, *args, **kwargs):
        return self._mgui(*args, **kwargs)

    def showEvent(self, event):
        super().showEvent(event)
        if not self._heights_locked:  # after napari's theme is applied, so the heights are right
            from ._cell_groups import lock_row_heights

            lock_row_heights(self._mgui.native)
            self._heights_locked = True


def cellpose_dock(napari_viewer=None):
    """napari widget contribution: the cellpose widget, scrollable, with Cell groups below."""
    return CellposeDock(widget_wrapper(), napari_viewer)
