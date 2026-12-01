from pathlib import Path

from PySide6.QtCore import QSize, QTimer, Qt, Signal
from PySide6.QtGui import QAction, QIcon
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
import numpy as np

from tractome.mem import input_manager, state_manager, visualization_manager
from tractome.ui._paths import ICONS_PATH
from tractome.ui.utils import open_file_dialog


def _make_popup_menu_button(parent, actions, *, object_name="popupMenuButton"):
    """Build a 3-dot ``QToolButton`` with an ``InstantPopup`` ``QMenu``.

    Parameters
    ----------
    parent : QWidget
        Owner widget.
    actions : list of tuple
        Each element is ``(label, icon_path_or_None, callback)``.
    object_name : str, optional
        Qt object name applied to the button for QSS targeting.

    Returns
    -------
    tuple[QToolButton, dict[str, QAction]]
        The configured button (with its menu attached) and a mapping of
        action label to the created ``QAction``, so callers can toggle
        per-action visibility (e.g. enabling mesh colour actions).
    """
    button = QToolButton(parent)
    button.setObjectName(object_name)
    button.setFixedSize(28, 28)
    button.setIcon(QIcon(str(ICONS_PATH / "more.svg")))
    button.setIconSize(QSize(3, 13))
    button.setToolButtonStyle(Qt.ToolButtonIconOnly)
    button.setPopupMode(QToolButton.InstantPopup)
    button.setCursor(Qt.PointingHandCursor)
    button.setAutoRaise(True)

    menu = QMenu(button)
    menu.setObjectName("itemPopupMenu")

    action_map = {}
    for label, icon_path, callback in actions:
        action = QAction(label, button)
        if icon_path is not None:
            action.setIcon(QIcon(str(ICONS_PATH / icon_path)))
            # Override platform policy that otherwise hides menu icons.
            action.setIconVisibleInMenu(True)
        action.triggered.connect(lambda _checked=False, cb=callback: cb())
        menu.addAction(action)
        action_map[label] = action

    button.setMenu(menu)
    return button, action_map


class _ClickableRow(QWidget):
    """Row container that emits ``clicked`` on a left-click release inside it.

    Attributes
    ----------
    clicked : Signal
        Emitted when the left mouse button is released inside the row.
    """

    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        # Plain QWidget subclasses ignore QSS backgrounds/borders without this.
        self.setAttribute(Qt.WA_StyledBackground, True)

    def mousePressEvent(self, event):
        """Accept left presses so the matching release is delivered here.

        Parameters
        ----------
        event : QMouseEvent
            The mouse press event.
        """
        if event.button() == Qt.LeftButton:
            # QWidget's default ignores the press, so release would never arrive.
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        """Emit ``clicked`` for a left-button release inside the row.

        Parameters
        ----------
        event : QMouseEvent
            The mouse release event.
        """
        if event.button() == Qt.LeftButton and self.rect().contains(
            event.position().toPoint()
        ):
            self.clicked.emit()
            return
        super().mouseReleaseEvent(event)


class ImageInputWidget(QFrame):
    """Widget for displaying an image input."""

    t1_changed = Signal()
    t1_visibility_changed = Signal()
    t1_slices_changed = Signal(int, int, int)

    def __init__(self, *, parent=None):
        super().__init__(parent)
        self.setObjectName("imageInputWidget")

        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(8, 8, 8, 8)
        self.main_layout.setSpacing(8)

        self.title = QLabel("IMAGE")
        self.title.setObjectName("imageTitle")
        self.main_layout.addWidget(self.title)

        self.file_input_layout = QHBoxLayout()
        self.file_input_layout.setSpacing(8)
        self.file_input_layout.setContentsMargins(8, 8, 8, 8)

        std_h = 38

        self.upload_button = QPushButton("")
        self.upload_button.setIcon(QIcon(str(ICONS_PATH / "upload.svg")))
        self.upload_button.setIconSize(QSize(16, 16))
        self.upload_button.setObjectName("uploadButton")
        self.upload_button.setFixedSize(std_h, std_h)
        self.file_input_layout.addWidget(self.upload_button)

        self.image_dropdown = QComboBox()
        self.image_dropdown.setObjectName("imageInputDropdown")
        self.image_dropdown.setFixedHeight(std_h)
        self.image_dropdown.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.file_input_layout.addWidget(self.image_dropdown)

        self.image_menu_button, self._image_menu_actions = _make_popup_menu_button(
            self,
            [
                ("Hide/Show", "eye.svg", self._on_t1_visibility_clicked),
                ("Delete", "close.svg", self._on_remove_image_clicked),
            ],
        )
        self.file_input_layout.addWidget(self.image_menu_button)

        self.main_layout.addLayout(self.file_input_layout)

        self.slice_controls_widget = QFrame(self)
        self.slice_controls_layout = QVBoxLayout(self.slice_controls_widget)
        self.slice_controls_layout.setContentsMargins(0, 0, 0, 0)
        self.slice_controls_layout.setSpacing(0)

        self._slice_sliders = {}
        self._slice_labels = {}
        self._slice_checkboxes = {}
        self._slice_radios = {}
        self._slice_rows = {}
        self._slice_control_mode = "checkbox"
        self._slice_radio_group = QButtonGroup(self)
        self._slice_radio_group.setExclusive(True)
        for axis in ("x", "y", "z"):
            axis_layout = QVBoxLayout()
            axis_layout.setSpacing(4)
            axis_layout.setContentsMargins(8, 0, 8, 0)

            slice_label = QLabel("")
            slice_label.setObjectName("imageSliceLabel")
            axis_layout.addWidget(slice_label)

            row_layout = QHBoxLayout()
            row_layout.setSpacing(8)
            row_layout.setContentsMargins(0, 0, 0, 0)

            slice_slider = QSlider(Qt.Horizontal)
            slice_slider.setObjectName("imageSliceSlider")
            slice_slider.setRange(0, 0)
            slice_slider.setValue(0)
            row_layout.addWidget(slice_slider)

            slice_checkbox = QCheckBox()
            slice_checkbox.setObjectName("imageSliceCheckbox")
            slice_checkbox.setChecked(True)
            row_layout.addWidget(slice_checkbox)

            slice_radio = QRadioButton()
            slice_radio.setObjectName("imageSliceRadio")
            slice_radio.setVisible(False)
            self._slice_radio_group.addButton(slice_radio)
            row_layout.addWidget(slice_radio)

            axis_layout.addLayout(row_layout)
            self.slice_controls_layout.addLayout(axis_layout)
            self._slice_labels[axis] = slice_label
            self._slice_sliders[axis] = slice_slider
            self._slice_checkboxes[axis] = slice_checkbox
            self._slice_radios[axis] = slice_radio
            self._slice_rows[axis] = row_layout
        self.main_layout.addWidget(self.slice_controls_widget)

        self.upload_button.setCursor(Qt.PointingHandCursor)
        self.upload_button.clicked.connect(self._on_upload_clicked)
        self.image_dropdown.currentIndexChanged.connect(self._on_selection_changed)
        for axis in ("x", "y", "z"):
            self._slice_sliders[axis].valueChanged.connect(
                lambda _value, a=axis: self._on_slice_changed(a)
            )
            self._slice_checkboxes[axis].toggled.connect(
                lambda checked, a=axis: self._on_slice_toggled(a, checked)
            )
            self._slice_radios[axis].toggled.connect(
                lambda checked, a=axis: self._on_slice_radio_toggled(a, checked)
            )

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(500)
        self._poll_timer.timeout.connect(self.refresh_images)
        self._poll_timer.start()

        self.refresh_images()
        self._sync_t1_visibility_appearance()
        self.sync_t1_slice_controls()

    def _scroll_dropdown_text_to_start(self):
        """Long filenames scroll horizontally; keep the start (basename) visible."""
        le = self.image_dropdown.lineEdit()
        if le is None:
            self._sync_image_dropdown_tooltip()
            return
        le.setCursorPosition(0)
        le.deselect()
        self._sync_image_dropdown_tooltip()

    def _sync_image_dropdown_tooltip(self):
        """Show the current image's full path on hover, since the basename elides."""
        path = self.image_dropdown.currentData(Qt.UserRole)
        tooltip = str(path) if path else ""
        self.image_dropdown.setToolTip(tooltip)
        le = self.image_dropdown.lineEdit()
        if le is not None:
            le.setToolTip(tooltip)

    def _schedule_dropdown_text_to_start(self):
        """After layout/index updates, scroll so the start of the name is visible."""
        QTimer.singleShot(0, self._scroll_dropdown_text_to_start)

    def _on_t1_visibility_clicked(self):
        """Toggle T1 scene visibility."""
        visualization_manager.toggle_t1_visibility()
        self._sync_t1_visibility_appearance()
        self.t1_visibility_changed.emit()

    def _on_remove_image_clicked(self):
        """Remove the currently selected T1 image."""
        if not input_manager.has_t1:
            return
        idx = input_manager.current_t1_index
        if idx < 0:
            return
        input_manager.remove_t1(idx)
        self.refresh_images()
        self.t1_changed.emit()

    def sync_t1_visibility_button(self):
        """Kept for callers that refresh visibility state after a rebuild."""
        self._sync_t1_visibility_appearance()

    def _sync_t1_visibility_appearance(self):
        """Show/hide the image menu and slice controls for the current T1.

        The menu button is also hidden when slice controls are in radio
        mode (2D view), where the active slice is always shown.
        """
        has_t1 = input_manager.has_t1
        is_radio = self._slice_control_mode == "radio"
        self.image_menu_button.setVisible(has_t1 and not is_radio)
        self.slice_controls_widget.setVisible(has_t1)

    def _on_upload_clicked(self):
        """Upload a T1 image and set it as current."""
        file_path = open_file_dialog(
            parent=self,
            title="Select a T1 image",
            file_filter=(
                "NIfTI Files (*.nii *.nii.gz);; NII Files (*.nii);; "
                "NII.GZ Files (*.nii.gz);; All Files (*.*)"
            ),
        )
        if not file_path:
            return

        input_manager.add_t1(file_path)
        self.refresh_images()
        self.t1_changed.emit()

    def _on_selection_changed(self, index):
        """Switch current image to the selected dropdown entry.

        Parameters
        ----------
        index : int
            Selected dropdown index.
        """
        if index < 0:
            return

        path = self.image_dropdown.itemData(index, Qt.UserRole)
        if not path:
            return

        input_manager.add_t1(path)
        self.refresh_images()
        self.t1_changed.emit()

    def refresh_images(self):
        """Synchronize the dropdown with available and current images."""
        options = list(input_manager.provided_images)

        try:
            _, _, current_path, _ = input_manager.get_current_t1()
        except ValueError:
            current_path = None

        current_items = [
            self.image_dropdown.itemData(i, Qt.UserRole)
            for i in range(self.image_dropdown.count())
        ]
        if current_items == options:
            self._set_current_path(current_path)
        else:
            self.image_dropdown.blockSignals(True)
            self.image_dropdown.clear()
            for path in options:
                self.image_dropdown.addItem(Path(path).name, path)
                self.image_dropdown.setItemData(
                    self.image_dropdown.count() - 1, str(path), Qt.ToolTipRole
                )
            self._set_current_path(current_path)
            self.image_dropdown.blockSignals(False)
        self._sync_t1_visibility_appearance()

    def configure_t1_slice_controls(self):
        """Update slice slider ranges from T1 bounding box and center state."""
        if not input_manager.has_t1:
            return

        t1_visualization = visualization_manager.t1_visualizations
        if not t1_visualization:
            return

        min_vals, max_vals = t1_visualization[0].get_bounding_box()
        axis_bounds = [
            (int(min_vals[0]), int(max_vals[0])),
            (int(min_vals[1]), int(max_vals[1])),
            (int(min_vals[2]), int(max_vals[2])),
        ]
        midpoint_state = []
        for axis, (min_value, max_value) in zip(("x", "y", "z"), axis_bounds):
            slider = self._slice_sliders[axis]
            slider.blockSignals(True)
            slider.setRange(min_value, max_value)
            midpoint = int((min_value + max_value) / 2)
            slider.setValue(midpoint)
            slider.blockSignals(False)
            midpoint_state.append(midpoint)

        state_manager.t1_state = midpoint_state
        self.sync_t1_slice_controls()

    def sync_t1_slice_controls(self):
        """Sync labels and values from state_manager.t1_state."""
        is_radio = self._slice_control_mode == "radio"
        if is_radio:
            visibility = state_manager.t1_slice_visibility_2d
        else:
            visibility = state_manager.t1_slice_visibility
        for index, axis in enumerate(("x", "y", "z")):
            slider = self._slice_sliders[axis]
            checkbox = self._slice_checkboxes[axis]
            radio = self._slice_radios[axis]
            slider.blockSignals(True)
            value = min(
                max(int(state_manager.t1_state[index]), slider.minimum()),
                slider.maximum(),
            )
            slider.setValue(value)
            slider.blockSignals(False)
            checkbox.blockSignals(True)
            checkbox.setChecked(bool(state_manager.t1_slice_visibility[index]))
            checkbox.blockSignals(False)
            radio.blockSignals(True)
            radio.setChecked(bool(visibility[index]) if is_radio else False)
            radio.blockSignals(False)
            self._slice_labels[axis].setText(f"{axis.upper()} slice: {value}")
            slider.setEnabled(bool(visibility[index]))

    def emit_current_slices(self):
        """Emit the current XYZ slice tuple."""
        self.t1_slices_changed.emit(
            self._slice_sliders["x"].value(),
            self._slice_sliders["y"].value(),
            self._slice_sliders["z"].value(),
        )

    def _on_slice_changed(self, axis):
        """Update axis label/state and propagate current slice tuple.

        Parameters
        ----------
        axis : {'x', 'y', 'z'}
            Axis whose slider changed.
        """
        axis_index = {"x": 0, "y": 1, "z": 2}[axis]
        value = self._slice_sliders[axis].value()
        self._slice_labels[axis].setText(f"{axis.upper()} slice: {value}")
        state_manager.t1_state[axis_index] = value
        self.emit_current_slices()

    def _on_slice_toggled(self, axis, checked):
        """Enable axis slider and update per-slice visibility in 3D mode.

        Parameters
        ----------
        axis : {'x', 'y', 'z'}
            Axis whose checkbox changed.
        checked : bool
            Whether the slice should be visible.
        """
        if self._slice_control_mode != "checkbox":
            return
        self._slice_sliders[axis].setEnabled(checked)
        state_manager.t1_slice_visibility = [
            self._slice_checkboxes[current_axis].isChecked()
            for current_axis in ("x", "y", "z")
        ]
        visualization_manager.toggle_t1_slice_visibility(
            *state_manager.t1_slice_visibility
        )
        self.t1_visibility_changed.emit()

    def _on_slice_radio_toggled(self, axis, checked):
        """Show only the selected axis on the 2D scene.

        Parameters
        ----------
        axis : {'x', 'y', 'z'}
            Axis whose radio button changed.
        checked : bool
            Whether the axis was selected.
        """
        if self._slice_control_mode != "radio" or not checked:
            return
        for current_axis in ("x", "y", "z"):
            self._slice_sliders[current_axis].setEnabled(current_axis == axis)
        state_manager.t1_slice_visibility_2d = [
            self._slice_radios[current_axis].isChecked()
            for current_axis in ("x", "y", "z")
        ]
        visualization_manager.toggle_t1_slice_visibility_2d(
            *state_manager.t1_slice_visibility_2d
        )
        self.t1_visibility_changed.emit()

    def set_slice_control_mode(self, mode):
        """Swap the per-axis selector between checkbox and radio variants.

        In radio mode the global T1 visibility eye is hidden as well: 2D
        mode always renders the selected slice, so the toggle is moot.

        Parameters
        ----------
        mode : str
            ``"checkbox"`` for 3D mode (independent toggles) or ``"radio"``
            for 2D mode (single visible axis).
        """
        if mode not in ("checkbox", "radio"):
            raise ValueError(f"Unknown slice control mode: {mode}")
        self._slice_control_mode = mode
        is_radio = mode == "radio"
        for axis in ("x", "y", "z"):
            self._slice_checkboxes[axis].setVisible(not is_radio)
            self._slice_radios[axis].setVisible(is_radio)
        self._sync_t1_visibility_appearance()
        self.sync_t1_slice_controls()

    def _set_current_path(self, current_path):
        """Apply current T1 path in the combo selection.

        Parameters
        ----------
        current_path : str or None
            T1 path to select, or None to clear the selection.
        """
        self.image_dropdown.blockSignals(True)
        try:
            if not current_path:
                self.image_dropdown.setCurrentIndex(-1)
            else:
                idx = self.image_dropdown.findData(current_path, Qt.UserRole)
                self.image_dropdown.setCurrentIndex(idx)
        finally:
            self.image_dropdown.blockSignals(False)
        self._schedule_dropdown_text_to_start()


class MeshInputWidget(QFrame):
    """Widget for mesh (.obj) and texture (.jpg / .png) inputs."""

    mesh_changed = Signal()
    mesh_visibility_changed = Signal()
    mesh_material_changed = Signal()
    mesh_projection_changed = Signal(bool)
    mesh_projection_threshold_changed = Signal(float)
    mesh_opacity_changed = Signal(int)

    def __init__(self, *, parent=None):
        super().__init__(parent)
        self.setObjectName("meshInputWidget")

        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(8, 8, 8, 8)
        self.main_layout.setSpacing(8)

        self.title = QLabel("MESH")
        self.title.setObjectName("meshTitle")
        self.main_layout.addWidget(self.title)

        std_h = 38

        self.mesh_row = QHBoxLayout()
        self.mesh_row.setSpacing(8)
        self.mesh_row.setContentsMargins(8, 0, 8, 0)

        self.mesh_upload_button = QPushButton("")
        self.mesh_upload_button.setIcon(QIcon(str(ICONS_PATH / "upload.svg")))
        self.mesh_upload_button.setIconSize(QSize(16, 16))
        self.mesh_upload_button.setObjectName("uploadButton")
        self.mesh_upload_button.setFixedSize(std_h, std_h)
        self.mesh_upload_button.setToolTip(
            "Select mesh (.obj), then an optional texture image (.jpg / .png)"
        )
        self.mesh_row.addWidget(self.mesh_upload_button)

        self.mesh_dropdown = QComboBox()
        self.mesh_dropdown.setObjectName("meshInputDropdown")
        self.mesh_dropdown.setFixedHeight(std_h)
        self.mesh_dropdown.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.mesh_row.addWidget(self.mesh_dropdown)

        self.mesh_menu_button, self._mesh_menu_actions = _make_popup_menu_button(
            self,
            [
                ("Hide/Show", "eye.svg", self._on_mesh_visibility_clicked),
                ("Colour", "color.svg", self._on_mesh_color_clicked),
                ("Reset colour", None, self._on_reset_mesh_color_clicked),
                ("Delete", "close.svg", self._on_remove_mesh_clicked),
            ],
        )
        self.mesh_menu_button.menu().aboutToShow.connect(self._sync_mesh_color_actions)
        self.mesh_row.addWidget(self.mesh_menu_button)

        self.main_layout.addLayout(self.mesh_row)

        self._mesh_controls = QWidget()
        self._mesh_controls.setObjectName("meshExtraControls")
        mesh_controls_layout = QVBoxLayout(self._mesh_controls)
        mesh_controls_layout.setContentsMargins(0, 0, 0, 0)
        mesh_controls_layout.setSpacing(8)

        opacity_header = QHBoxLayout()
        self.opacity_label = QLabel("Opacity")
        self.opacity_label.setObjectName("meshOpacityLabel")
        opacity_header.addWidget(self.opacity_label)
        opacity_header.addStretch()
        mesh_controls_layout.addLayout(opacity_header)

        opacity_slider_row = QHBoxLayout()
        self.opacity_min_label = QLabel("0")
        self.opacity_min_label.setObjectName("meshOpacityTickLabel")
        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setObjectName("meshOpacitySlider")
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(100)
        self.opacity_max_label = QLabel("100")
        self.opacity_max_label.setObjectName("meshOpacityTickLabel")
        opacity_slider_row.addWidget(self.opacity_min_label)
        opacity_slider_row.addWidget(self.opacity_slider)
        opacity_slider_row.addWidget(self.opacity_max_label)
        mesh_controls_layout.addLayout(opacity_slider_row)

        self.material_row = QHBoxLayout()
        self.material_row.setSpacing(16)
        self.material_row.setContentsMargins(8, 0, 8, 0)
        self.photographic_checkbox = QCheckBox("Photographic")
        self.photographic_checkbox.setObjectName("meshMaterialCheckbox")
        self.project_checkbox = QCheckBox("Project")
        self.project_checkbox.setObjectName("meshMaterialCheckbox")
        self.material_row.addWidget(self.photographic_checkbox)
        self.material_row.addWidget(self.project_checkbox)
        self.material_row.addStretch()
        mesh_controls_layout.addLayout(self.material_row)

        self._projection_controls = QWidget()
        projection_layout = QVBoxLayout(self._projection_controls)
        projection_layout.setContentsMargins(0, 0, 0, 0)
        projection_layout.setSpacing(4)

        projection_header = QHBoxLayout()
        self.projection_label = QLabel("Projection threshold")
        self.projection_label.setObjectName("meshOpacityLabel")
        projection_header.addWidget(self.projection_label)
        projection_header.addStretch()
        self.projection_value_label = QLabel("2.5")
        self.projection_value_label.setObjectName("meshOpacityTickLabel")
        projection_header.addWidget(self.projection_value_label)
        projection_layout.addLayout(projection_header)

        projection_slider_row = QHBoxLayout()
        self.projection_min_label = QLabel("1")
        self.projection_min_label.setObjectName("meshOpacityTickLabel")
        # Slider stores tenths of a mm (0.1 mm steps over 1.0..5.0).
        self.projection_threshold_slider = QSlider(Qt.Horizontal)
        self.projection_threshold_slider.setObjectName("meshProjectionSlider")
        self.projection_threshold_slider.setRange(10, 50)
        self.projection_threshold_slider.setValue(25)
        self.projection_max_label = QLabel("5")
        self.projection_max_label.setObjectName("meshOpacityTickLabel")
        projection_slider_row.addWidget(self.projection_min_label)
        projection_slider_row.addWidget(self.projection_threshold_slider)
        projection_slider_row.addWidget(self.projection_max_label)
        projection_layout.addLayout(projection_slider_row)

        mesh_controls_layout.addWidget(self._projection_controls)
        self._projection_controls.setVisible(False)

        self.main_layout.addWidget(self._mesh_controls)

        self.mesh_upload_button.setCursor(Qt.PointingHandCursor)

        self.mesh_upload_button.clicked.connect(self._on_mesh_upload_clicked)
        self.mesh_dropdown.currentIndexChanged.connect(self._on_mesh_dropdown_changed)
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)
        self.photographic_checkbox.toggled.connect(self._on_photographic_toggled)
        self.project_checkbox.toggled.connect(self._on_project_toggled)
        self.projection_threshold_slider.valueChanged.connect(
            self._on_projection_threshold_changed
        )

        # Debounce GPU dispatch so dragging the slider doesn't fire one compute
        # pass per pixel. The label and state update immediately; the signal
        # that triggers PointProjection.dispatch only fires once the user pauses.
        self._projection_threshold_debounce = QTimer(self)
        self._projection_threshold_debounce.setSingleShot(True)
        self._projection_threshold_debounce.setInterval(150)
        self._projection_threshold_debounce.timeout.connect(
            self._emit_projection_threshold
        )

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(500)
        self._poll_timer.timeout.connect(self.refresh_mesh_lists)
        self._poll_timer.start()

        self.refresh_mesh_lists()
        self._sync_mesh_visibility_appearance()
        self._sync_material_checkboxes_from_state()

    def _sync_mesh_dropdown_tooltip(self):
        """Show the current mesh's full path on hover, since the basename elides."""
        path = self.mesh_dropdown.currentData(Qt.UserRole)
        self.mesh_dropdown.setToolTip(str(path) if path else "")

    def _on_mesh_visibility_clicked(self):
        """Toggle mesh scene visibility and emit the visibility signal."""
        visualization_manager.toggle_mesh_visibility()
        self._sync_mesh_visibility_appearance()
        self.mesh_visibility_changed.emit()

    def _sync_mesh_visibility_appearance(self):
        """Synchronize mesh controls with the current mesh visibility state."""
        has_mesh = input_manager.has_mesh
        self.mesh_menu_button.setVisible(has_mesh)
        self._update_mesh_controls_visibility()
        self._sync_mesh_color_actions()

    def _sync_mesh_color_actions(self):
        """Allow colour overrides unless a texture was explicitly selected."""
        try:
            mesh_path, texture_path = input_manager.get_current_mesh_pair_paths()
        except ValueError:
            mesh_path, texture_path = None, None
        eligible = mesh_path is not None and not texture_path
        color_action = self._mesh_menu_actions["Colour"]
        color_action.setEnabled(eligible)
        color_action.setToolTip(
            "Colour overrides automatic materials; unavailable while a texture "
            "is explicitly selected."
        )
        reset_action = self._mesh_menu_actions["Reset colour"]
        reset_action.setEnabled(
            eligible and visualization_manager.get_mesh_color(mesh_path) is not None
        )
        reset_action.setToolTip(
            "Restore automatic file appearance, or the generated colour if none "
            "is available."
        )

    def _on_mesh_color_clicked(self):
        """Choose a uniform colour without changing geometry or projection."""
        try:
            mesh_path, texture_path = input_manager.get_current_mesh_pair_paths()
        except ValueError:
            return
        if texture_path:
            return
        color = QColorDialog.getColor(parent=self)
        if not color.isValid():
            return
        try:
            current_path, texture_path = input_manager.get_current_mesh_pair_paths()
        except ValueError:
            return
        if current_path != mesh_path or texture_path:
            return
        rgb = (color.redF(), color.greenF(), color.blueF())
        visualization_manager.set_mesh_color(mesh_path, rgb)
        self._sync_mesh_color_actions()
        self.mesh_material_changed.emit()

    def _on_reset_mesh_color_clicked(self):
        """Restore file colours, or the cached fallback for an uncoloured file."""
        try:
            mesh_path, texture_path = input_manager.get_current_mesh_pair_paths()
        except ValueError:
            return
        if texture_path or visualization_manager.get_mesh_color(mesh_path) is None:
            return
        visualization_manager.set_mesh_color(mesh_path, None)
        self._sync_mesh_color_actions()
        self.mesh_material_changed.emit()

    def _update_mesh_controls_visibility(self):
        """Show mesh controls only when at least one mesh is loaded."""
        self._mesh_controls.setVisible(input_manager.has_mesh)

    def _sync_material_checkboxes_from_state(self):
        """Synchronize mesh material and projection controls from state."""
        self.photographic_checkbox.blockSignals(True)
        self.project_checkbox.blockSignals(True)
        self.projection_threshold_slider.blockSignals(True)
        self.photographic_checkbox.setChecked(bool(state_manager.mesh_photographic))
        self.project_checkbox.setChecked(bool(state_manager.mesh_project))
        threshold = float(state_manager.mesh_projection_threshold)
        self.projection_threshold_slider.setValue(int(round(threshold * 10)))
        self.projection_value_label.setText(f"{threshold:.1f}")
        self._projection_controls.setVisible(bool(state_manager.mesh_project))
        self.photographic_checkbox.blockSignals(False)
        self.project_checkbox.blockSignals(False)
        self.projection_threshold_slider.blockSignals(False)

    def _on_photographic_toggled(self, checked):
        """Update the mesh material mode.

        Parameters
        ----------
        checked : bool
            Whether photographic mesh rendering is enabled.
        """
        state_manager.mesh_photographic = bool(checked)
        self.mesh_material_changed.emit()

    def _on_project_toggled(self, checked):
        """Update mesh projection mode.

        Parameters
        ----------
        checked : bool
            Whether mesh projection is enabled.
        """
        state_manager.mesh_project = bool(checked)
        self._projection_controls.setVisible(bool(checked))
        self.mesh_projection_changed.emit(bool(checked))

    def _on_projection_threshold_changed(self, slider_value):
        """Update the mesh projection threshold from the slider.

        Parameters
        ----------
        slider_value : int
            Threshold slider value in tenths of a millimeter.
        """
        threshold = float(slider_value) / 10.0
        state_manager.mesh_projection_threshold = threshold
        self.projection_value_label.setText(f"{threshold:.1f}")
        self._projection_threshold_debounce.start()

    def _emit_projection_threshold(self):
        """Emit the debounced projection threshold signal."""
        self.mesh_projection_threshold_changed.emit(
            float(state_manager.mesh_projection_threshold)
        )

    def _on_opacity_changed(self, value):
        """Update mesh opacity from the slider.

        Parameters
        ----------
        value : int
            Slider value in the range 0-100.
        """
        state_manager.mesh_opacity = value
        self.mesh_opacity_changed.emit(value)

    def _on_mesh_upload_clicked(self):
        """Prompt for a mesh and an optional texture, then add the pair.

        The texture is optional: cancelling the texture dialog adds the mesh
        with its file colors, or a generated color when the file is uncolored.
        """
        mesh_path = open_file_dialog(
            parent=self,
            title="Select a mesh file",
            file_filter=(
                "Mesh Files (*.obj *.ply *.stl *.off *.vtk *.vtp);;"
                " Wavefront OBJ (*.obj);;"
                " PLY (*.ply);;"
                " STL (*.stl);;"
                " OFF (*.off);;"
                " VTK (*.vtk *.vtp);;"
                " All Files (*.*)"
            ),
        )
        if not mesh_path:
            return
        texture_path = open_file_dialog(
            parent=self,
            title="Select a texture image (optional)",
            file_filter=(
                "Images (*.jpg *.jpeg *.png);; JPEG (*.jpg *.jpeg);; "
                "PNG (*.png);; All Files (*.*)"
            ),
        )
        input_manager.add_mesh(mesh_path, texture_path or None)
        self.refresh_mesh_lists()
        self.mesh_changed.emit()

    def _on_mesh_dropdown_changed(self, index):
        """Switch the active mesh pair from the dropdown selection.

        Parameters
        ----------
        index : int
            Selected dropdown index.
        """
        if index < 0 or not input_manager.has_mesh:
            return
        input_manager.set_current_mesh_pair(index)
        self._sync_mesh_color_actions()
        self.mesh_changed.emit()
        self._sync_mesh_dropdown_tooltip()

    def _on_remove_mesh_clicked(self):
        """Remove the currently selected mesh pair."""
        if not input_manager.has_mesh:
            return
        idx = input_manager.current_mesh_index
        if idx < 0:
            return
        mesh_path, _ = input_manager.get_current_mesh_pair_paths()
        input_manager.remove_mesh_pair(idx)
        if mesh_path not in input_manager.provided_mesh_paths:
            visualization_manager.set_mesh_color(mesh_path, None)
        self.refresh_mesh_lists()
        self.mesh_changed.emit()

    def refresh_mesh_lists(self):
        """Synchronize mesh dropdown contents with the input manager."""
        mesh_paths = input_manager.provided_mesh_paths
        tex_paths = input_manager.provided_mesh_texture_paths

        try:
            cur_mesh, _cur_tex = input_manager.get_current_mesh_pair_paths()
        except ValueError:
            cur_mesh = None

        mesh_items = [
            self.mesh_dropdown.itemData(i, Qt.UserRole)
            for i in range(self.mesh_dropdown.count())
        ]
        if mesh_items == mesh_paths:
            self._set_mesh_current_path(cur_mesh)
        else:
            self.mesh_dropdown.blockSignals(True)
            self.mesh_dropdown.clear()
            for mp, _tp in zip(mesh_paths, tex_paths):
                self.mesh_dropdown.addItem(Path(mp).name, mp)
                self.mesh_dropdown.setItemData(
                    self.mesh_dropdown.count() - 1, str(mp), Qt.ToolTipRole
                )
            self.mesh_dropdown.blockSignals(False)
            self._set_mesh_current_path(cur_mesh)
        self._sync_mesh_visibility_appearance()
        self.opacity_slider.blockSignals(True)
        self.opacity_slider.setValue(state_manager.mesh_opacity)
        self.opacity_slider.blockSignals(False)

    def _set_mesh_current_path(self, current_mesh_path):
        """Synchronize the selected pair, retaining duplicate-path entry indices.

        Parameters
        ----------
        current_mesh_path : str or None
            Mesh path to select, or None to clear the selection.
        """
        self.mesh_dropdown.blockSignals(True)
        try:
            if not current_mesh_path:
                self.mesh_dropdown.setCurrentIndex(-1)
            else:
                idx = input_manager.current_mesh_index
                self.mesh_dropdown.setCurrentIndex(idx)
        finally:
            self.mesh_dropdown.blockSignals(False)
        self._sync_mesh_dropdown_tooltip()

    def sync_mesh_visibility_button(self):
        """Update eye icon from the current mesh visibility in the scene."""
        self._sync_mesh_visibility_appearance()


class ParcelInputWidget(QFrame):
    """Widget for parcel CSV/PLY vertex inputs and probability filtering."""

    parcel_changed = Signal()
    parcel_visibility_changed = Signal()
    parcel_size_changed = Signal(int)
    parcel_color_changed = Signal(tuple)
    parcel_probability_threshold_changed = Signal(float)

    def __init__(self, *, parent=None):
        super().__init__(parent)
        self.setObjectName("parcelInputWidget")

        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(8, 8, 8, 8)
        self.main_layout.setSpacing(8)

        self.title = QLabel("PARCELS")
        self.title.setObjectName("parcelTitle")
        self.main_layout.addWidget(self.title)

        std_h = 38

        self.parcel_row = QHBoxLayout()
        self.parcel_row.setSpacing(8)
        self.parcel_row.setContentsMargins(8, 0, 8, 0)

        self.parcel_upload_button = QPushButton("")
        self.parcel_upload_button.setIcon(QIcon(str(ICONS_PATH / "upload.svg")))
        self.parcel_upload_button.setIconSize(QSize(16, 16))
        self.parcel_upload_button.setObjectName("uploadButton")
        self.parcel_upload_button.setFixedSize(std_h, std_h)
        self.parcel_upload_button.setToolTip("Load parcel CSV or PLY file")
        self.parcel_row.addWidget(self.parcel_upload_button)

        self.parcel_dropdown = QComboBox()
        self.parcel_dropdown.setObjectName("parcelInputDropdown")
        self.parcel_dropdown.setFixedHeight(std_h)
        self.parcel_dropdown.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.parcel_row.addWidget(self.parcel_dropdown)

        self.parcel_menu_button, self._parcel_menu_actions = _make_popup_menu_button(
            self,
            [
                ("Hide/Show", "eye.svg", self._on_parcel_visibility_clicked),
                ("Colour", "color.svg", self._on_parcel_color_clicked),
                ("Delete", "close.svg", self._on_remove_parcel_clicked),
            ],
        )
        self.parcel_row.addWidget(self.parcel_menu_button)

        self.main_layout.addLayout(self.parcel_row)

        self._parcel_controls = QWidget()
        self._parcel_controls.setObjectName("parcelExtraControls")
        parcel_controls_layout = QVBoxLayout(self._parcel_controls)
        parcel_controls_layout.setContentsMargins(0, 0, 0, 0)
        parcel_controls_layout.setSpacing(8)

        opacity_header = QHBoxLayout()
        self.opacity_label = QLabel("Opacity")
        self.opacity_label.setObjectName("parcelOpacityLabel")
        self.opacity_label.setToolTip("Controls parcel point size (0–100).")
        opacity_header.addWidget(self.opacity_label)
        opacity_header.addStretch()
        parcel_controls_layout.addLayout(opacity_header)

        opacity_slider_row = QHBoxLayout()
        self.opacity_min_label = QLabel("0")
        self.opacity_min_label.setObjectName("parcelOpacityTickLabel")
        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setObjectName("parcelOpacitySlider")
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(100)
        self.opacity_slider.setToolTip("Controls parcel point size (0–100).")
        self.opacity_max_label = QLabel("100")
        self.opacity_max_label.setObjectName("parcelOpacityTickLabel")
        opacity_slider_row.addWidget(self.opacity_min_label)
        opacity_slider_row.addWidget(self.opacity_slider)
        opacity_slider_row.addWidget(self.opacity_max_label)
        parcel_controls_layout.addLayout(opacity_slider_row)

        self._probability_controls = QWidget(self._parcel_controls)
        probability_layout = QVBoxLayout(self._probability_controls)
        probability_layout.setContentsMargins(0, 0, 0, 0)
        probability_layout.setSpacing(8)
        probability_header = QHBoxLayout()
        self.probability_label = QLabel("Minimum probability")
        self.probability_label.setObjectName("parcelOpacityLabel")
        self.probability_value_label = QLabel("0.00")
        self.probability_value_label.setObjectName("parcelOpacityLabel")
        probability_header.addWidget(self.probability_label)
        probability_header.addStretch()
        probability_header.addWidget(self.probability_value_label)
        probability_layout.addLayout(probability_header)
        probability_slider_row = QHBoxLayout()
        self.probability_min_label = QLabel("0.00")
        self.probability_min_label.setObjectName("parcelOpacityTickLabel")
        self.probability_slider = QSlider(Qt.Horizontal)
        self.probability_slider.setObjectName("parcelOpacitySlider")
        self.probability_slider.setRange(0, 100)
        self.probability_slider.setSingleStep(1)
        self.probability_slider.setPageStep(10)
        self.probability_slider.setToolTip(
            "Show parcel points with probability at least the selected value."
        )
        self.probability_max_label = QLabel("1.00")
        self.probability_max_label.setObjectName("parcelOpacityTickLabel")
        probability_slider_row.addWidget(self.probability_min_label)
        probability_slider_row.addWidget(self.probability_slider)
        probability_slider_row.addWidget(self.probability_max_label)
        probability_layout.addLayout(probability_slider_row)
        parcel_controls_layout.addWidget(self._probability_controls)

        self.main_layout.addWidget(self._parcel_controls)

        self.parcel_upload_button.setCursor(Qt.PointingHandCursor)

        self.parcel_upload_button.clicked.connect(self._on_parcel_upload_clicked)
        self.parcel_dropdown.currentIndexChanged.connect(
            self._on_parcel_dropdown_changed
        )
        self.opacity_slider.valueChanged.connect(self._on_size_changed)
        self._probability_threshold_debounce = QTimer(self)
        self._probability_threshold_debounce.setSingleShot(True)
        self._probability_threshold_debounce.setInterval(150)
        self._probability_threshold_debounce.timeout.connect(
            self._emit_probability_threshold
        )
        self.probability_slider.valueChanged.connect(
            self._on_probability_threshold_changed
        )

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(500)
        self._poll_timer.timeout.connect(self.refresh_parcel_lists)
        self._poll_timer.start()

        self.refresh_parcel_lists()
        self._sync_parcel_visibility_appearance()

    def _sync_parcel_dropdown_tooltip(self):
        """Show the current parcel's full path on hover, since the basename elides."""
        path = self.parcel_dropdown.currentData(Qt.UserRole)
        self.parcel_dropdown.setToolTip(str(path) if path else "")

    def _on_parcel_visibility_clicked(self):
        """Toggle parcel scene visibility and emit the visibility signal."""
        visualization_manager.toggle_parcel_visibility()
        self._sync_parcel_visibility_appearance()
        self.parcel_visibility_changed.emit()

    def _on_parcel_color_clicked(self):
        """Open a color picker and apply the choice to every parcel point."""
        if not input_manager.has_parcel:
            return
        color = QColorDialog.getColor(parent=self)
        if not color.isValid():
            return
        rgb = (color.redF(), color.greenF(), color.blueF())
        self.parcel_color_changed.emit(rgb)

    def _sync_parcel_visibility_appearance(self):
        """Synchronize parcel controls with the current visibility state."""
        has_parcel = input_manager.has_parcel
        self.parcel_menu_button.setVisible(has_parcel)
        self._update_parcel_controls_visibility()

    def _update_parcel_controls_visibility(self):
        """Show parcel controls only when at least one parcel is loaded."""
        self._parcel_controls.setVisible(input_manager.has_parcel)

    def _on_size_changed(self, value):
        """Update parcel point size from the slider.

        Parameters
        ----------
        value : int
            Slider value in the range 0-100.
        """
        state_manager.parcel_size = value
        self.parcel_size_changed.emit(value)

    def _on_probability_threshold_changed(self, slider_value):
        """Store the fraction immediately; defer geometry updates until a pause."""
        threshold = float(slider_value) / 100.0
        state_manager.parcel_probability_threshold = threshold
        self.probability_value_label.setText(f"{threshold:.2f}")
        self._probability_threshold_debounce.start()

    def _emit_probability_threshold(self):
        """Emit the current shared threshold after the debounce interval."""
        self.parcel_probability_threshold_changed.emit(
            float(state_manager.parcel_probability_threshold)
        )

    def _on_parcel_upload_clicked(self):
        """Prompt for a parcel file and add it to the input manager."""
        self._probability_threshold_debounce.stop()
        file_path = open_file_dialog(
            parent=self,
            title="Select a parcel file",
            file_filter=(
                "Parcel Files (*.csv *.ply);;CSV Files (*.csv);;"
                "PLY Files (*.ply);;All Files (*.*)"
            ),
        )
        if not file_path:
            return
        input_manager.add_parcel(file_path)
        self.refresh_parcel_lists()
        self.parcel_changed.emit()

    def _on_parcel_dropdown_changed(self, index):
        """Switch the active parcel from the dropdown selection.

        Parameters
        ----------
        index : int
            Selected dropdown index.
        """
        self._probability_threshold_debounce.stop()
        if index < 0 or not input_manager.has_parcel:
            return
        input_manager.set_current_parcel(index)
        self.refresh_parcel_lists()
        self.parcel_changed.emit()
        self._sync_parcel_dropdown_tooltip()

    def _on_remove_parcel_clicked(self):
        """Remove the currently selected parcel file."""
        self._probability_threshold_debounce.stop()
        if not input_manager.has_parcel:
            return
        idx = input_manager.current_parcel_index
        if idx < 0:
            return
        input_manager.remove_parcel(idx)
        self.refresh_parcel_lists()
        self.parcel_changed.emit()

    def refresh_parcel_lists(self):
        """Synchronize parcel dropdown contents with the input manager."""
        parcel_paths = input_manager.provided_parcel_paths

        try:
            (_pts, _colors, _probabilities, cur_path, _idx) = (
                input_manager.get_current_parcel()
            )
        except ValueError:
            cur_path = None
            _probabilities = None

        current_items = [
            self.parcel_dropdown.itemData(i, Qt.UserRole)
            for i in range(self.parcel_dropdown.count())
        ]
        if current_items == parcel_paths:
            self._set_parcel_current_path(cur_path)
        else:
            self.parcel_dropdown.blockSignals(True)
            self.parcel_dropdown.clear()
            for path in parcel_paths:
                self.parcel_dropdown.addItem(Path(path).name, path)
                self.parcel_dropdown.setItemData(
                    self.parcel_dropdown.count() - 1, str(path), Qt.ToolTipRole
                )
            self.parcel_dropdown.blockSignals(False)
            self._set_parcel_current_path(cur_path)
        self._sync_parcel_visibility_appearance()
        self.opacity_slider.blockSignals(True)
        self.opacity_slider.setValue(state_manager.parcel_size)
        self.opacity_slider.blockSignals(False)
        self._probability_controls.setVisible(_probabilities is not None)
        threshold = state_manager.parcel_probability_threshold
        self.probability_slider.blockSignals(True)
        self.probability_slider.setValue(round(threshold * 100))
        self.probability_slider.blockSignals(False)
        self.probability_value_label.setText(f"{threshold:.2f}")

    def _set_parcel_current_path(self, current_path):
        """Select the dropdown item matching the current parcel path.

        Parameters
        ----------
        current_path : str or None
            Parcel path to select, or None to clear the selection.
        """
        self.parcel_dropdown.blockSignals(True)
        try:
            if not current_path:
                self.parcel_dropdown.setCurrentIndex(-1)
            else:
                idx = self.parcel_dropdown.findData(current_path, Qt.UserRole)
                self.parcel_dropdown.setCurrentIndex(idx)
        finally:
            self.parcel_dropdown.blockSignals(False)
        self._sync_parcel_dropdown_tooltip()

    def sync_parcel_visibility_button(self):
        """Update eye icon from the current parcel visibility in the scene."""
        self._sync_parcel_visibility_appearance()


class RoiInputWidget(QFrame):
    """Widget for ROI inputs (NIfTI), supporting multiple ROIs.

    The header exposes an upload button and an add (+) placeholder button.
    A global opacity slider is shown only when at least one ROI is loaded,
    and each ROI is represented by a row with a color swatch, the file
    name, a visibility toggle, and a remove button.
    """

    rois_changed = Signal()
    roi_visibility_changed = Signal()
    roi_opacity_changed = Signal(int)
    roi_create_requested = Signal()
    roi_save_requested = Signal(int)

    def __init__(self, *, parent=None):
        super().__init__(parent)
        self.setObjectName("roiInputWidget")

        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(8, 8, 8, 8)
        self.main_layout.setSpacing(8)

        self.title = QLabel("ROI")
        self.title.setObjectName("roiTitle")
        self.main_layout.addWidget(self.title)

        std_h = 38

        self.header_row = QHBoxLayout()
        self.header_row.setSpacing(8)
        self.header_row.setContentsMargins(8, 0, 8, 0)

        self.upload_button = QPushButton("")
        self.upload_button.setIcon(QIcon(str(ICONS_PATH / "upload.svg")))
        self.upload_button.setIconSize(QSize(16, 16))
        self.upload_button.setObjectName("uploadButton")
        self.upload_button.setFixedSize(std_h, std_h)
        self.upload_button.setToolTip("Upload ROI from file")
        self.header_row.addWidget(self.upload_button)

        self.add_button = QPushButton("+")
        self.add_button.setObjectName("roiAddButton")
        self.add_button.setFixedSize(std_h, std_h)
        self.add_button.setToolTip("Add a new ROI")
        self.header_row.addWidget(self.add_button)

        self.header_row.addStretch()
        self.main_layout.addLayout(self.header_row)

        self._roi_controls = QWidget()
        self._roi_controls.setObjectName("roiExtraControls")
        roi_controls_layout = QVBoxLayout(self._roi_controls)
        roi_controls_layout.setContentsMargins(0, 0, 0, 0)
        roi_controls_layout.setSpacing(8)

        opacity_header = QHBoxLayout()
        self.opacity_label = QLabel("Opacity")
        self.opacity_label.setObjectName("roiOpacityLabel")
        opacity_header.addWidget(self.opacity_label)
        opacity_header.addStretch()
        self._opacity_controls = QWidget()
        opacity_controls_layout = QVBoxLayout(self._opacity_controls)
        opacity_controls_layout.setContentsMargins(0, 0, 0, 0)
        opacity_controls_layout.setSpacing(8)
        opacity_controls_layout.addLayout(opacity_header)

        opacity_slider_row = QHBoxLayout()
        self.opacity_min_label = QLabel("0")
        self.opacity_min_label.setObjectName("roiOpacityTickLabel")
        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setObjectName("roiOpacitySlider")
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(state_manager.roi_opacity)
        self.opacity_max_label = QLabel("100")
        self.opacity_max_label.setObjectName("roiOpacityTickLabel")
        opacity_slider_row.addWidget(self.opacity_min_label)
        opacity_slider_row.addWidget(self.opacity_slider)
        opacity_slider_row.addWidget(self.opacity_max_label)
        opacity_controls_layout.addLayout(opacity_slider_row)
        roi_controls_layout.addWidget(self._opacity_controls)

        self._rows_container = QWidget()
        self._rows_container.setObjectName("roiRowsContainer")
        self._rows_layout = QVBoxLayout(self._rows_container)
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(4)
        roi_controls_layout.addWidget(self._rows_container)

        self.main_layout.addWidget(self._roi_controls)

        self._row_widgets = []
        self._show_filter_controls = True
        self._include_icon = QIcon(str(ICONS_PATH / "include.svg"))
        self._exclude_icon = QIcon(str(ICONS_PATH / "exclude.svg"))

        self.upload_button.setCursor(Qt.PointingHandCursor)
        self.add_button.setCursor(Qt.PointingHandCursor)
        self.upload_button.clicked.connect(self._on_upload_clicked)
        self.add_button.clicked.connect(self._on_add_clicked)
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(500)
        self._poll_timer.timeout.connect(self.refresh_rois)
        self._poll_timer.start()

        self.refresh_rois()

    def resizeEvent(self, event):
        """Re-elide ROI row labels when the widget width changes.

        Parameters
        ----------
        event : QResizeEvent
            The resize event delivered by Qt.
        """
        super().resizeEvent(event)
        for index in range(len(self._row_widgets)):
            self._sync_row_appearance(index)

    def _on_upload_clicked(self):
        """Upload an ROI NIfTI file and add it to the input manager."""
        file_path = open_file_dialog(
            parent=self,
            title="Select an ROI file",
            file_filter=(
                "NIfTI Files (*.nii *.nii.gz);; NII Files (*.nii);; "
                "NII.GZ Files (*.nii.gz);; All Files (*.*)"
            ),
        )
        if not file_path:
            return
        input_manager.add_roi(file_path)
        self.rois_changed.emit()
        self.refresh_rois()

    def _on_add_clicked(self):
        """Request ROI create mode; the parent view validates T1 presence."""
        self.roi_create_requested.emit()

    def _on_opacity_changed(self, value):
        """Update opacity for every ROI actor.

        Parameters
        ----------
        value : int
            The slider value (0-100).
        """
        visualization_manager.set_roi_opacity(value)
        self.roi_opacity_changed.emit(value)

    def _on_visibility_clicked(self, index):
        """Toggle scene visibility of the ROI at ``index``.

        Parameters
        ----------
        index : int
            Index of the ROI row whose visibility should flip.
        """
        visualization_manager.toggle_roi_visibility_at(index)
        self._sync_row_appearance(index)
        self.roi_visibility_changed.emit()

    def _on_apply_clicked(self, index):
        """Toggle whether the ROI at ``index`` contributes to the filter.

        Parameters
        ----------
        index : int
            Index of the ROI row whose applied flag should flip.
        """
        if state_manager.view_mode == "2D":
            return
        if index < 0:
            return
        visualization_manager.toggle_roi_applied_at(index)
        self._sync_row_appearance(index)
        self.rois_changed.emit()

    def _on_negate_clicked(self, index):
        """Toggle filter negation for the ROI at ``index``.

        Parameters
        ----------
        index : int
            Index of the ROI row whose negation flag should flip.
        """
        if state_manager.view_mode == "2D":
            return
        if index < 0:
            return
        visualization_manager.toggle_roi_negated_at(index)
        self._sync_row_appearance(index)
        self.rois_changed.emit()

    def _on_save_clicked(self, index):
        """Request saving the ROI at ``index`` as a NIfTI file.

        Parameters
        ----------
        index : int
            Index of the ROI row to save.
        """
        if index < 0:
            return
        self.roi_save_requested.emit(index)

    def _on_remove_clicked(self, index):
        """Remove the ROI at ``index`` from the input manager.

        Parameters
        ----------
        index : int
            Index of the ROI row to remove.
        """
        if index < 0:
            return
        input_manager.remove_roi(index)
        self.rois_changed.emit()
        self.refresh_rois()

    def _sync_row_appearance(self, index):
        """Update the ROI row's button, highlight and label to match its state.

        Parameters
        ----------
        index : int
            Index of the ROI row to refresh.
        """
        if index < 0 or index >= len(self._row_widgets):
            return
        applied = visualization_manager.is_roi_applied_at(index)
        negated = visualization_manager.is_roi_negated_at(index)
        row = self._row_widgets[index]
        filters_on = self._show_filter_controls
        button = row["constraint_button"]
        button.setVisible(filters_on)
        button.setIcon(self._exclude_icon if negated else self._include_icon)
        button.setToolTip(
            "Exclude: remove streamlines passing through this ROI. Click to include."
            if negated
            else (
                "Include: keep only streamlines passing through this ROI. "
                "Click to exclude."
            )
        )
        state = ("active" if applied else "inactive") if filters_on else "none"
        widget, label = row["widget"], row["label"]
        if widget.property("roiState") != state:
            for target in (widget, label):
                target.setProperty("roiState", state)
                target.style().unpolish(target)
                target.style().polish(target)
        widget.setCursor(Qt.PointingHandCursor if filters_on else Qt.ArrowCursor)
        verb = "deactivate" if applied else "activate"
        label.setToolTip(
            f"{row['full_name']}\nClick to {verb} this ROI filter"
            if filters_on
            else row["full_name"]
        )
        width = row["label"].width()
        if width > 0:
            row["label"].setText(
                row["label"]
                .fontMetrics()
                .elidedText(row["full_name"], Qt.ElideRight, width)
            )
        else:
            row["label"].setText(row["full_name"])

    def _on_pick_color(self, index):
        """Open a color picker and apply the choice to the ROI at ``index``.

        Parameters
        ----------
        index : int
            ROI row index.
        """
        if index < 0:
            return
        color = QColorDialog.getColor(parent=self)
        if not color.isValid():
            return
        self._on_color_change(index, color)

    def _on_color_change(self, index, color):
        """Apply a user-chosen color to the ROI at ``index``.

        Parameters
        ----------
        index : int
            ROI row index.
        color : QColor
            The chosen color.
        """
        if index < 0:
            return
        rgb = (color.redF(), color.greenF(), color.blueF())
        visualization_manager.set_roi_color(index, rgb)
        row = self._row_widgets[index]
        r, g, b = (int(round(c * 255)) for c in rgb)
        row["swatch"].setStyleSheet(
            f"background-color: rgb({r}, {g}, {b}); border-radius: 2px;"
        )
        self.rois_changed.emit()

    def _build_row(self, index, name, color):
        """Build a single ROI row.

        Parameters
        ----------
        index : int
            Initial position of the row in the widget list.
        name : str
            ROI display name (typically the file basename).
        color : tuple of float or None
            RGB color (each in [0, 1]) used for the swatch.

        Returns
        -------
        dict
            Row metadata used by ``refresh_rois`` and the sync helpers.
        """
        row_widget = _ClickableRow()
        row_widget.setObjectName("roiRow")
        row_widget.clicked.connect(
            lambda w=row_widget: self._on_apply_clicked(self._row_index(w))
        )
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(4, 2, 4, 2)
        row_layout.setSpacing(8)

        swatch = QLabel()
        swatch.setObjectName("roiSwatch")
        swatch.setFixedSize(6, 28)
        if color is not None:
            r, g, b = (int(round(c * 255)) for c in color)
            swatch.setStyleSheet(
                f"background-color: rgb({r}, {g}, {b}); border-radius: 2px;"
            )
        row_layout.addWidget(swatch)

        label = QLabel(name)
        label.setObjectName("roiRowLabel")
        label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        label.setMinimumWidth(40)
        label.setToolTip(name)
        row_layout.addWidget(label, 1)

        constraint_button = QToolButton(row_widget)
        constraint_button.setObjectName("roiConstraintButton")
        constraint_button.setFixedSize(28, 28)
        constraint_button.setIconSize(QSize(18, 17))  # 90x85 source aspect
        constraint_button.setToolButtonStyle(Qt.ToolButtonIconOnly)
        constraint_button.setAutoRaise(True)
        constraint_button.setCursor(Qt.PointingHandCursor)
        constraint_button.clicked.connect(
            lambda _checked=False, w=row_widget: self._on_negate_clicked(
                self._row_index(w)
            )
        )
        row_layout.addWidget(constraint_button)

        menu_button, _ = _make_popup_menu_button(
            self,
            [
                (
                    "Hide/Show",
                    "eye.svg",
                    lambda w=row_widget: self._on_visibility_clicked(
                        self._row_index(w)
                    ),
                ),
                (
                    "Colour",
                    "color.svg",
                    lambda w=row_widget: self._on_pick_color(self._row_index(w)),
                ),
                (
                    "Save",
                    "save.svg",
                    lambda w=row_widget: self._on_save_clicked(self._row_index(w)),
                ),
                (
                    "Delete",
                    "close.svg",
                    lambda w=row_widget: self._on_remove_clicked(self._row_index(w)),
                ),
            ],
        )
        row_layout.addWidget(menu_button)

        return {
            "widget": row_widget,
            "label": label,
            "full_name": name,
            "swatch": swatch,
            "menu_button": menu_button,
            "constraint_button": constraint_button,
        }

    def _row_index(self, row_widget):
        """Return the current index of a row widget, or -1 if absent."""
        for idx, row in enumerate(self._row_widgets):
            if row["widget"] is row_widget:
                return idx
        return -1

    def set_filter_controls_visible(self, visible):
        """Show apply/negate ROI filter controls in 3D, hide them in 2D."""
        self._show_filter_controls = bool(visible)
        self._opacity_controls.setVisible(bool(visible))
        for index in range(len(self._row_widgets)):
            self._sync_row_appearance(index)

    def refresh_rois(self):
        """Synchronize the row list with input/visualization managers.

        Rows are rebuilt only when the underlying ROI path list changes;
        otherwise just the visibility indicators are updated to keep the
        polling timer cheap.
        """
        roi_paths = input_manager.provided_roi_paths
        cached_paths = [row.get("path") for row in self._row_widgets]
        if cached_paths != roi_paths:
            for row in self._row_widgets:
                self._rows_layout.removeWidget(row["widget"])
                row["widget"].deleteLater()
            self._row_widgets = []

            for index, path in enumerate(roi_paths):
                color = visualization_manager.get_roi_color(index)
                row = self._build_row(index, Path(path).name, color)
                row["path"] = path
                self._rows_layout.addWidget(row["widget"])
                self._row_widgets.append(row)

        for index in range(len(self._row_widgets)):
            self._sync_row_appearance(index)

        has_roi = bool(roi_paths)
        self._roi_controls.setVisible(has_roi)

        self.opacity_slider.blockSignals(True)
        self.opacity_slider.setValue(state_manager.roi_opacity)
        self.opacity_slider.blockSignals(False)


class TracksWidget(QFrame):
    """Right-side panel listing captured tracks.

    The widget shows a single ``Track Default`` header at all times.
    Each capture appends a row with a color bar (gray while the track uses
    direction colors, otherwise the override color picked from the menu), a
    checkbox (used to isolate that track in the scene), and a 3-dot menu
    (Save / Colour / Reset colour / Delete). Reset colour drops the override
    and returns the track to direction colors.
    """

    track_visibility_changed = Signal()
    track_save_requested = Signal(int)
    track_remove_requested = Signal(int)
    track_color_changed = Signal(int)

    def __init__(self, *, parent=None):
        super().__init__(parent)
        self.setObjectName("tracksWidget")

        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(12, 12, 12, 12)
        self.main_layout.setSpacing(8)

        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(8)

        self._header_bar = QFrame()
        self._header_bar.setObjectName("tracksHeaderBar")
        self._header_bar.setFixedSize(4, 18)
        header_row.addWidget(self._header_bar)

        self.title = QLabel("Track Default")
        self.title.setObjectName("tracksTitle")
        header_row.addWidget(self.title)
        header_row.addStretch()
        self.main_layout.addLayout(header_row)

        self._rows_container = QWidget()
        self._rows_layout = QVBoxLayout(self._rows_container)
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(4)
        self.main_layout.addWidget(self._rows_container)

        self._tracks = []
        self._row_widgets = []

    def add_track(self, *, streamline_ids, direction_colors, name=None):
        """Append a captured track and build its row.

        Parameters
        ----------
        streamline_ids : list[int]
            Indices into the current SFT streamlines to associate with
            this track.
        direction_colors : ndarray, shape (len(streamline_ids), 3)
            Per-streamline RGB (0-1) end-to-end direction colors; row ``i``
            belongs to ``streamline_ids[i]``. The track starts out colored
            by these until the user picks an override color.
        name : str, optional
            Display name. Auto-numbered when omitted.
        """
        index = len(self._tracks)
        if name is None:
            name = f"Track {index + 1}"
        self._tracks.append(
            {
                "name": name,
                "streamline_ids": [int(i) for i in streamline_ids],
                "direction_colors": np.asarray(direction_colors, dtype=np.float32),
                "color": None,
                "visible": False,
                "actor": None,
            }
        )
        self._build_row(index)

    def _build_row(self, index):
        """Build and append a row for a captured track.

        Parameters
        ----------
        index : int
            Index of the track metadata to render.
        """
        track = self._tracks[index]
        row_widget = QWidget()
        row_widget.setObjectName("trackRow")
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(8, 0, 0, 0)
        row_layout.setSpacing(8)

        elbow = QLabel("└")
        elbow.setObjectName("trackElbow")
        row_layout.addWidget(elbow)

        checkbox = QCheckBox(track["name"])
        checkbox.setObjectName("trackCheckbox")
        checkbox.setChecked(False)
        checkbox.toggled.connect(
            lambda checked, w=row_widget: self._on_visibility_toggled(w, checked)
        )
        row_layout.addWidget(checkbox)
        row_layout.addStretch()

        color_bar = QFrame()
        color_bar.setObjectName("trackRowBar")
        color_bar.setFixedSize(4, 18)
        if track["color"] is None:
            color_bar.setStyleSheet("background-color: rgb(128, 128, 128);")
        else:
            r, g, b = (int(round(c * 255)) for c in track["color"])
            color_bar.setStyleSheet(f"background-color: rgb({r}, {g}, {b});")
        row_layout.insertWidget(1, color_bar)

        menu_button, _menu_actions = _make_popup_menu_button(
            self,
            [
                ("Save", "save.svg", lambda w=row_widget: self._emit_save(w)),
                (
                    "Colour",
                    "color.svg",
                    lambda w=row_widget: self._on_pick_track_color(w),
                ),
                (
                    "Reset colour",
                    "color.svg",
                    lambda w=row_widget: self._on_reset_track_color(w),
                ),
                ("Delete", "close.svg", lambda w=row_widget: self._emit_remove(w)),
            ],
        )
        row_layout.addWidget(menu_button)

        self._rows_layout.addWidget(row_widget)
        self._row_widgets.append(
            {
                "widget": row_widget,
                "checkbox": checkbox,
                "color_bar": color_bar,
            }
        )

    def _row_index(self, row_widget):
        """Return the current index of a track row widget.

        Parameters
        ----------
        row_widget : QWidget
            Row widget to look up.

        Returns
        -------
        int
            Row index, or -1 if the row is absent.
        """
        for idx, row in enumerate(self._row_widgets):
            if row["widget"] is row_widget:
                return idx
        return -1

    def _on_visibility_toggled(self, row_widget, checked):
        """Update a track row's visibility state.

        Parameters
        ----------
        row_widget : QWidget
            Row widget whose checkbox changed.
        checked : bool
            New checkbox state.
        """
        index = self._row_index(row_widget)
        if index < 0:
            return
        self._tracks[index]["visible"] = bool(checked)
        self.track_visibility_changed.emit()

    def _emit_save(self, row_widget):
        """Emit a save request for a track row.

        Parameters
        ----------
        row_widget : QWidget
            Row widget whose save button was clicked.
        """
        index = self._row_index(row_widget)
        if index >= 0:
            self.track_save_requested.emit(index)

    def _emit_remove(self, row_widget):
        """Emit a remove request for a track row.

        Parameters
        ----------
        row_widget : QWidget
            Row widget whose remove button was clicked.
        """
        index = self._row_index(row_widget)
        if index >= 0:
            self.track_remove_requested.emit(index)

    def _on_pick_track_color(self, row_widget):
        """Open a color picker and apply the choice to a track row.

        Parameters
        ----------
        row_widget : QWidget
            Row widget whose Colour action was triggered.
        """
        index = self._row_index(row_widget)
        if index < 0:
            return
        color = QColorDialog.getColor(parent=self)
        if not color.isValid():
            return
        self._on_track_color_change(row_widget, color)

    def _on_track_color_change(self, row_widget, qcolor):
        """Update color for a captured track.

        Parameters
        ----------
        row_widget : QWidget
            The track row widget.
        qcolor : QColor
            Selected color.
        """
        index = self._row_index(row_widget)
        if index < 0:
            return
        rgb = (qcolor.redF(), qcolor.greenF(), qcolor.blueF())
        self._tracks[index]["color"] = rgb
        r, g, b = (int(round(c * 255)) for c in rgb)
        self._row_widgets[index]["color_bar"].setStyleSheet(
            f"background-color: rgb({r}, {g}, {b});"
        )
        self.track_color_changed.emit(index)

    def _on_reset_track_color(self, row_widget):
        """Drop a track's override color and return to direction colors.

        Parameters
        ----------
        row_widget : QWidget
            Row widget whose Reset colour action was triggered.
        """
        index = self._row_index(row_widget)
        if index < 0 or self._tracks[index]["color"] is None:
            return
        self._tracks[index]["color"] = None
        self._row_widgets[index]["color_bar"].setStyleSheet(
            "background-color: rgb(128, 128, 128);"
        )
        self.track_color_changed.emit(index)

    def remove_track(self, index):
        """Remove a track and its row widget.

        Parameters
        ----------
        index : int
            Track index to remove.
        """
        if index < 0 or index >= len(self._tracks):
            return
        was_visible = self._tracks[index]["visible"]
        row = self._row_widgets.pop(index)
        self._rows_layout.removeWidget(row["widget"])
        row["widget"].deleteLater()
        del self._tracks[index]
        if was_visible:
            self.track_visibility_changed.emit()

    def get_track(self, index):
        """Return a captured track by index.

        Parameters
        ----------
        index : int
            Track index to retrieve.

        Returns
        -------
        dict or None
            Track metadata, or None when ``index`` is out of range.
        """
        if 0 <= index < len(self._tracks):
            return self._tracks[index]
        return None

    def iter_tracks(self):
        """Iterate captured-track dictionaries in display order.

        Returns
        -------
        iterator
            Iterator over track metadata dictionaries.
        """
        return iter(self._tracks)

    def active_streamline_ids(self):
        """Return the union of streamline ids across all checked tracks.

        Returns
        -------
        set[int]
            Streamline ids from visible tracks.
        """
        ids = set()
        for track in self._tracks:
            if track["visible"]:
                ids.update(track["streamline_ids"])
        return ids

    def has_active_track(self):
        """Return whether at least one track checkbox is enabled.

        Returns
        -------
        bool
            True if any track is visible, False otherwise.
        """
        return any(track["visible"] for track in self._tracks)


class RightSectionWidget(QFrame):
    """Right section container for add-ons and track views."""

    def __init__(self, *, parent=None):
        super().__init__(parent)
        self.setObjectName("interactionRightSection")
        self.setFrameShape(QFrame.StyledPanel)

        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(8, 8, 8, 8)
        self.main_layout.setSpacing(10)

        self.track_views_title = QLabel("Track Views")
        self.track_views_title.setObjectName("rightSectionTitle")
        self.main_layout.addWidget(self.track_views_title)

        self.tracks_widget = TracksWidget(parent=self)
        self.main_layout.addWidget(self.tracks_widget)

        self.add_ons_title = QLabel("Add ons")  # codespell:ignore 'ons'
        self.add_ons_title.setObjectName("rightSectionTitle")
        self.main_layout.addWidget(self.add_ons_title)

        self.image_input_widget = ImageInputWidget(parent=self)
        self.main_layout.addWidget(self.image_input_widget)

        self.mesh_input_widget = MeshInputWidget(parent=self)
        self.main_layout.addWidget(self.mesh_input_widget)

        self.parcel_input_widget = ParcelInputWidget(parent=self)
        self.main_layout.addWidget(self.parcel_input_widget)

        self.main_layout.addStretch()

        toggle_row = QHBoxLayout()
        toggle_row.setContentsMargins(0, 0, 0, 0)
        toggle_row.setSpacing(8)
        self.btn_toggle_info = QPushButton("Toggle info")
        self.btn_toggle_info.setObjectName("trackToggleButton")
        self.btn_toggle_info.setCursor(Qt.PointingHandCursor)
        toggle_row.addWidget(self.btn_toggle_info)

        self.btn_toggle_shortcuts = QPushButton("Toggle shortcuts")
        self.btn_toggle_shortcuts.setObjectName("trackToggleButton")
        self.btn_toggle_shortcuts.setCursor(Qt.PointingHandCursor)
        toggle_row.addWidget(self.btn_toggle_shortcuts)
        self.main_layout.addLayout(toggle_row)
