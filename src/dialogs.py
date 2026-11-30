"""
Defines subordinate dialog windows within the graphical user interface.

Created on Tue May  14 15:03:45 2024
@author: albdag
"""

import os
from collections.abc import Callable
from typing import ClassVar, Literal

import numpy as np
import numpy.typing as npt
import PyQt5.QtWidgets as QW
from PyQt5.QtCore import QLocale, QPoint, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QIcon, QPixmap

import convenient_functions as cf
import crashlog
import custom_widgets as CW
import dataset_tools as dtools
import image_analysis_tools as iatools
import plots
import settings
import style
from base import *
from threads import NpvThread, RoiDetectionThread


class FileFilter:
    type _FileType = Literal[
        "Project",
        "InputMap",
        "MineralMap",
        "RoiMap",
        "Mask",
        "Image",
        "Dataset",
        "Model",
    ]
    _INPUT_FILTERS: ClassVar[dict[str, tuple[str, ...]]] = {
        "Project": ("X-Min Learn Project (*.xmj)",),
        "InputMap": (
            "All supported (*.txt *.gz)",
            # in future add proper extension here
            "ASCII Map (*.txt *.gz)",
        ),
        "MineralMap": (
            "All supported (*.mmp *.txt *.gz)",
            "Mineral Map (*.mmp)",
            "ASCII Map (*.txt *.gz)",
        ),
        "RoiMap": ("Roi Map (*.rmp)",),
        "Mask": (
            "All supported (*.msk *.txt)",
            "Mask (*.msk)",
            "Text File (*.txt)",
        ),
        "Image": (
            "All supported (*.bmp *.jpg *.jpeg *.png *.tiff *.tif)",
            "Windows Bitmap (*.bmp)",
            "JPEG Image (*.jpg *.jpeg)",
            "Portable Network Graphics (*.png)",
            "Tagged Image File Format (*.tiff *.tif)",
        ),
        "Dataset": ("Comma-Separated Values (*.csv)",),
        "Model": ("PyTorch Model (*.pth)",),
    }
    _OUTPUT_FILTERS: ClassVar[dict[str, tuple[str, ...]]] = {
        "Project": ("X-Min Learn Project (*.xmj)",),
        "InputMap": (
            # in future use proper extension
            "GNU Zipped ASCII Map (*.gz)",
            "ASCII Map (*.txt)",
        ),
        "MineralMap": ("Mineral Map (*.mmp)",),
        "RoiMap": ("Roi Map (*.rmp)",),
        "Mask": ("Mask (*.msk)",),
        "Dataset": ("Comma-Separated Values (*.csv)",),
        "Model": ("PyTorch Model (*.pth)",),
    }
    _FALLBACK = ("All files (*.*)",)

    def __init__(self, ftype: _FileType):
        """
        Helper class to generate standard input and output file filters
        for open and save file dialogs. The filters can be returned as
        ready-to-use file filter strings or as a tuple of all supported
        filters.

        Parameters
        ----------
        ftype : _FileType
            Type of file for which to get input and/or output filters.
            See type annotation for allowed values.
        """
        self._ftype = ftype

    @property
    def input(self) -> str:
        """
        Input file filters as a string.

        Returns
        -------
        str
            Input filter string.
        """
        return ";;".join(self.get_input_filters())

    @property
    def output(self) -> str:
        """
        Output file filters as a string.

        Returns
        -------
        str
            Output filter string.
        """
        return ";;".join(self.get_output_filters())

    def get_input_filters(self) -> tuple[str, ...]:
        """
        Get the supported input filters for this filetype. If no filter
        is available, a generic "All files" fallback filter is returned.

        Returns
        -------
        tuple[str, ...]
            Input filters.
        """
        return self._INPUT_FILTERS.get(self._ftype, self._FALLBACK)

    def get_output_filters(self) -> tuple[str, ...]:
        """
        Get the supported output filters for this filetype. If no filter
        is available, a generic "All files" fallback filter is returned.

        Returns
        -------
        tuple[str, ...]
            Output filters.
        """
        return self._OUTPUT_FILTERS.get(self._ftype, self._FALLBACK)


class AutoRoiDetector(QW.QDialog):
    roiDrawingRequested = pyqtSignal(RoiMap)
    roimapUpdateRequested = pyqtSignal()
    sampleUpdateRequested = pyqtSignal()

    _NPV_ENCODER: ClassVar[dict[str, Callable[[npt.NDArray[Any]], Any]]] = {
        "Pure": np.max,
        "Simple": np.median,
        "Smooth": np.mean,
    }
    _ROI_COLOR: ClassVar[dict[str, tuple[int, int, int]]] = {
        "new": (255, 0, 0),
        "old": (0, 0, 0),
    }

    def __init__(self, parent: QW.QWidget | None = None) -> None:
        """
        A dialog designed for the ROI Editor pane, for automatic ROI
        identification from input maps of a given sample, based on the
        analysis of a calculated cumulative Neighborhood Pixel Variance
        (NPV) map.

        Parameters
        ----------
        parent : QWidget | None, optional
            The GUI parent of this dialog. The default is None.
        """
        super().__init__(parent)

        # Set dialog widget attributes
        self.resize(1280, 720)
        self.setWindowTitle("ROI detector")
        self.setWindowIcon(style.getIcon("ROI_SEARCH"))
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)

        # Set main attributes
        self._current_roimap: RoiMap | None = None
        self._auto_roimap: RoiMap | None = None
        self._patches: list[plots.RoiPatch] = []
        self._active_thread: NpvThread | RoiDetectionThread | None = None
        self.npv_thread = NpvThread()
        self.roi_detect_thread = RoiDetectionThread()

        # Initialize GUI and connect its signals with slots
        self._init_ui()
        self._connect_slots()

    def _init_ui(self) -> None:
        """
        GUI constructor.

        """
        # Input maps selector
        self.maps_selector = CW.SampleMapsSelector("inmaps")

        # Number of ROIs selector (SpinBox)
        self.nroi_spbox = CW.StyledSpinBox(min_value=1, max_value=100)
        self.nroi_spbox.setValue(15)

        # ROI size selector (SpinBox)
        self.size_spbox = CW.StyledSpinBox(min_value=3, max_value=99, step=2)
        self.size_spbox.setValue(9)
        self.size_spbox.setToolTip("Define a NxN ROI. N must be an odd number")

        # ROI distance selector
        self.distance_spbox = CW.StyledSpinBox()
        self.distance_spbox.setValue(10)
        self.distance_spbox.setToolTip("Minimum distance between ROI")

        # NPV function types (QButtonLayout)
        self.npv_btns = CW.RadioBtnLayout(["Pure", "Simple", "Smooth"])
        tooltips = (
            "Use max function to penalize noisy pixels",
            "Use median function to ignore outliers",
            "Use mean function to smoothen noise",
        )
        for btn, tip in zip(self.npv_btns.buttons(), tooltips):
            btn.setToolTip(tip)

        # NPV canvas (ImageCanvas)
        self.canvas = plots.ImageCanvas()

        # NPV canvas Navigation Toolbar
        self.navtbar = plots.NavTbar.imageCanvasDefault(self.canvas, self)

        # Search ROIs button
        self.search_btn = CW.StyledButton(
            style.getIcon("ROI_SEARCH"), "Search ROI"
        )
        self.search_btn.setEnabled(False)

        # Descriptive Progress bar
        self.progbar = CW.DescriptiveProgressBar()

        # OK button
        self.ok_btn = CW.StyledButton(text="Ok")

        # Cancel button
        self.cancel_btn = CW.StyledButton(text="Cancel")

        # Set layout
        roi_form = QW.QFormLayout()
        roi_form.addRow("Number", self.nroi_spbox)
        roi_form.addRow("Size", self.size_spbox)
        roi_form.addRow("Distance", self.distance_spbox)

        left_vbox = QW.QVBoxLayout()
        left_vbox.setSpacing(15)
        left_vbox.addWidget(self.maps_selector)
        left_vbox.addWidget(CW.GroupArea(roi_form, "ROI settings"))
        left_vbox.addWidget(CW.GroupArea(self.npv_btns, "NPV type"))
        left_vbox.addWidget(self.search_btn)
        left_scroll = CW.GroupScrollArea(left_vbox, frame=True)

        right_grid = QW.QGridLayout()
        right_grid.addWidget(self.navtbar, 0, 0, 1, -1)
        right_grid.addWidget(self.canvas, 1, 0, 1, -1)
        right_grid.addWidget(self.progbar, 2, 0, 1, -1)
        right_grid.addWidget(self.ok_btn, 3, 0)
        right_grid.addWidget(self.cancel_btn, 3, 1)
        right_grid.setRowStretch(1, 1)

        main_layout = CW.SplitterLayout()
        main_layout.addWidget(left_scroll, 0)
        main_layout.addLayout(right_grid, 1)
        self.setLayout(main_layout)

    def _connect_slots(self) -> None:
        """
        Connect signals to slots.

        """
        # Connect the threads signals
        self.npv_thread.taskInitialized.connect(self.progbar.step)
        self.npv_thread.workFinished.connect(self._parse_npv)
        self.roi_detect_thread.taskInitialized.connect(self.progbar.step)
        self.roi_detect_thread.workFinished.connect(self._parse_roi_detection)

        # Canvas right-click context menu
        self.canvas.customContextMenuRequested.connect(self.showContextMenu)

        # Forward sample updates request signal from maps selector
        self.maps_selector.updateRequested.connect(self.sampleUpdateRequested)

        # Enable search btn and update params when maps list is updated
        self.maps_selector.mapsListUpdated.connect(self.onMapsListUpdated)

        # Fix even size values
        self.size_spbox.valueChanged.connect(self.fix_even_size)

        # Launch the NPV computation when search button is clicked
        self.search_btn.clicked.connect(self.launch_npv_computation)

        # Accept the result when OK button is clicked
        self.ok_btn.clicked.connect(self.accept)

        # Reject the result when Cancel button is clicked
        self.cancel_btn.clicked.connect(self.reject)

    def showContextMenu(self, point: QPoint) -> None:
        """
        Shows a context menu with custom actions.

        Parameters
        ----------
        point : QPoint
            The position of the context menu event.
        """
        # Get context menu from NavTbar actions
        menu = self.canvas.get_navigation_context_menu(self.navtbar)
        # Show the menu where the user triggered the event
        menu.exec(self.canvas.mapToGlobal(point))

    def fix_even_size(self, size: int) -> None:
        """
        Adjust kernel size so that it is always an odd number.

        Parameters
        ----------
        size : int
            Kernel size to check.
        """
        if not size % 2:
            self.size_spbox.setValue(size - 1)

    def set_current_roimap(self, roimap: RoiMap | None) -> None:
        """
        Set the current roimap. This method is especially useful when
        called by the parent widget (i.e., the ROI Editor pane).

        Parameters
        ----------
        roimap : RoiMap | None
            New current ROI map.
        """
        self._current_roimap = roimap

    def _clear_roi_patches(self) -> None:
        """
        Remove any previous ROI patch displayed in the canvas.

        """
        for idx in reversed(range(len(self._patches))):
            patch = self._patches.pop(idx)
            patch.remove()

    def onMapsListUpdated(self) -> None:
        """
        Actions to perform when input maps list is updated.

        """
        # If maps list is not populated, just disable search button
        is_populated = self.maps_selector.mapsCount() > 0
        self.search_btn.setEnabled(is_populated)
        if not is_populated:
            return

        # Ensure the data of the first map in the list is valid (safety)
        if (data_obj := self.maps_selector.getMap(0)) is None:
            return
        if (data := data_obj.getComponents()["data"]) is None:
            return

        # Use the shape of the first map to update the max values of
        # parameters. If maps have different shapes the computation will
        # be later aborted anyway.
        max_dist = min(data.shape) // 10
        max_size = max_dist if not max_dist % 2 else max_dist - 1  # be odd
        self.distance_spbox.setMaximum(max_dist)
        self.size_spbox.setMaximum(max_size)

    def launch_npv_computation(self) -> None:
        """
        Launch the thread that computes the cumulative NPV map.

        """
        # Exit function if a thread is currentlty active
        if self._active_thread is not None:
            CW.MsgBox(self, "Crit", "A detection process is active.")
            return

        # Exit function if no maps are selected
        checked_maps = self.maps_selector.getCheckedMaps()
        if not len(checked_maps):
            CW.MsgBox(self, "Crit", "Select at least one map.")
            return

        # Get selected maps data
        inmaps: list[InputMap] = []
        names: list[str] = []
        components = [i.getComponents() for i in checked_maps]
        for comp in components:
            if isinstance(data := comp["data"], InputMap):
                inmaps.append(data)
                names.append(comp["name"])
        input_stack = InputMapStack(inmaps)

        # Check that input maps have compatible shapes
        if (maps_shape := input_stack.maps_shape) is None:
            CW.MsgBox(self, "Crit", "Selected maps have different shapes.")
            return

        # Get current ROI map and check its shape
        self.roimapUpdateRequested.emit()

        if self._current_roimap is None:
            self._current_roimap = RoiMap.from_shape(maps_shape)
        elif self._current_roimap.shape != maps_shape:
            t = "Loaded ROI map and selected input maps have different shapes."
            CW.MsgBox(self, "Crit", t)
            return

        # Launch the NPV thread
        size = self.size_spbox.value()
        npv_func = self._NPV_ENCODER[self.npv_btns.get_checked().text()]
        self.ok_btn.setEnabled(False)
        self.progbar.setMaximum(len(inmaps))
        self._active_thread = self.npv_thread
        self.npv_thread.set_params(input_stack.arrays, names, size, npv_func)
        self.npv_thread.start()

    def _parse_npv(self, thread_result: tuple, success: bool) -> None:
        """
        Parse the result of the NPV computation thread. If the
        computation was successful, the ROI identification thread is
        automatically launched.

        Parameters
        ----------
        thread_result : tuple
            Result of the NPV thread.
        success : bool
            Whether the NPV thread succeeded or not.
        """
        if success:
            # Display the NPV map and clear old ROI patches and legend
            (npv_map,) = thread_result
            self._clear_roi_patches()
            self.canvas.figure.legends.clear()
            title = "Cumulative Neighborhood Pixel Variance (NPV) map"
            self.canvas.draw_heatmap(npv_map, title)

            # Execute ROI detection
            self.launch_roi_detection(npv_map)

        else:
            (e,) = thread_result
            crashlog.logger.handle_caught_exception(e, self)
            dtext = crashlog.logger.log_location_msg
            CW.MsgBox(self, "Crit", "NPV calculation failed.", dtext)
            self._end_threaded_session()

    def launch_roi_detection(self, npv_map: np.ndarray) -> None:
        """
        Launch the thread that automatically identifies the best ROIs.
        This method is meant to be called automatically if the NPV
        computation thread successfully returned a cumulative NPV map
        (see '_parse_npv' method for details).

        Parameters
        ----------
        npv_map : NumPy array
            The cumulative Neighborhood Pixel Variance map.
        """
        # Ensure the current ROI map is valid (safety)
        if (roimap := self._current_roimap) is None:
            return

        # Launch the ROI detection thread
        n_roi = self.nroi_spbox.value()
        size = self.size_spbox.value()
        dist = self.distance_spbox.value()
        self.progbar.reset()
        self.progbar.setMaximum(n_roi)
        self._active_thread = self.roi_detect_thread
        self.roi_detect_thread.set_params(n_roi, size, dist, npv_map, roimap)
        self.roi_detect_thread.start()

    def _parse_roi_detection(
        self, thread_result: tuple[RoiMap] | tuple[Exception], success: bool
    ) -> None:
        """
        Parse the result of the ROI detection thread. If the
        identification was successful, the identified ROIs are displayed
        in canvas and the new (automatic) ROI map is saved.

        Parameters
        ----------
        thread_result : tuple[RoiMap] | tuple[Exception]
            The ROI detection thread result.
        success : bool
            Whether the ROI detection thread succeeded or not.
        """
        result = thread_result[0]
        if success and isinstance(result, RoiMap):
            # Display existing ROIs in black
            if self._current_roimap is not None:
                for _, bbox in self._current_roimap.roilist:
                    patch = plots.RoiPatch(bbox, self._ROI_COLOR["old"], False)
                    patch.set_label("Existent ROI")
                    self.canvas.ax.add_patch(patch)
                    self._patches.append(patch)

            # Display new auto detected ROIs in red
            for _, bbox in result.roilist:
                patch = plots.RoiPatch(bbox, self._ROI_COLOR["new"], False)
                patch.set_label("Auto detected ROI")
                self.canvas.ax.add_patch(patch)
                self._patches.append(patch)

            # Show legend and render canvas
            hand, lbls = self.canvas.ax.get_legend_handles_labels()
            entries = dict(zip(lbls, hand))
            self.canvas.figure.legend(
                entries.values(), entries.keys(), loc="lower left"
            )
            self.canvas.draw()

            # Save the auto detected roimap
            self._auto_roimap = result

        elif not success and isinstance(result, Exception):
            crashlog.logger.handle_caught_exception(result, self)
            dtext = crashlog.logger.log_location_msg
            CW.MsgBox(self, "Crit", "ROI detection failed.", dtext)

        else:  # safety
            pass

        # End the threaded session anyway
        self._end_threaded_session()

    def _end_threaded_session(self) -> None:
        """
        Internally and visually exit from an external thread session.

        """
        self._active_thread = None
        self.progbar.reset()
        self.ok_btn.setEnabled(True)

    def accept(self) -> None:
        """
        Reimplementation of the parent method. Emits a custom signal to
        request drawing the newly identified ROIs on the input maps.

        """
        if self._auto_roimap is not None:
            self.roiDrawingRequested.emit(self._auto_roimap)
        super().accept()

    def reject(self) -> None:
        """
        Reimplementation of the parent method. If a thread is active, it
        requests user to confirm its interruption.

        """
        if self._active_thread is not None:
            msgbox = CW.MsgBox(self, "Quest", "Interrupt ROI detection?")
            if msgbox.is_choice("Yes"):
                self._active_thread.requestInterruption()
                self._end_threaded_session()
            else:
                return
        super().reject()

    def show(self) -> None:
        """
        Reimplementation of the parent method. It resets the dialog GUI
        if it was hidden (closed).

        """
        if self.isHidden():
            self._auto_roimap = None
            self.set_current_roimap(None)
            self.maps_selector.clear()
            self.search_btn.setEnabled(False)
            self.canvas.clear_canvas()
            self._clear_roi_patches()
            self.canvas.figure.legends.clear()
            super().show()
        else:
            self.activateWindow()


class MergeDatasets(QW.QDialog):
    def __init__(self, parent: QW.QWidget | None = None) -> None:
        """
        A dialog to create a merged copy of two or more existing ground
        truth datasets.

        Parameters
        ----------
        parent : QWidget | None, optional
            The GUI parent of this dialog. The default is None.
        """
        super().__init__(parent)

        # Set dialog widget attributes
        self.resize(600, 850)
        self.setWindowTitle("Merge Datasets")
        self.setWindowIcon(style.getIcon("GEAR"))
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

        # Set main attribute
        self.merged_dataset: dtools.GroundTruthDataset | None = None

        # Initialize GUI and connect its signals with slots
        self._init_ui()
        self._connect_slots()

    def _init_ui(self) -> None:
        """
        GUI constructor.

        """
        # Decimal character selector for imported datasets
        self.in_csv_decimal = CW.DecimalPointSelector()

        # Import datasets (Styled Button)
        self.import_btn = CW.StyledButton(style.getIcon("IMPORT"), "Import")

        # Remove datasets (Styled Button)
        self.remove_btn = CW.StyledButton(style.getIcon("REMOVE"), "Remove")

        # Input datasets paths list (Styled List Widget)
        self.in_path_list = CW.StyledListWidget()

        # Input datasets preview area (Document Browser)
        ph1 = "Click on any dataset filepath to show its preview here"
        self.input_info = CW.DocumentBrowser(tbar=False, placeholder=ph1)

        # Number of dataset preview rows (Styled Spinbox)
        self.nrows_spbox = CW.StyledSpinBox(10, 1000, 10)

        # Merge datasets (Styled Button)
        self.merge_btn = CW.StyledButton(text="Merge", bg=style.OK_GREEN)

        # Decimal point character selector for merged dataset
        self.out_csv_decimal = CW.DecimalPointSelector()

        # Separator character selector for merged dataset
        self.out_csv_separator = CW.SeparatorSymbolSelector()

        # Save merged dataset (Styled Button)
        self.save_btn = CW.StyledButton(style.getIcon("SAVE"), "Save")
        self.save_btn.setEnabled(False)

        # Merged dataset preview area (Document Browser)
        ph2 = "A preview of the merged dataset will be displayed here"
        self.merged_info = CW.DocumentBrowser(tbar=False, placeholder=ph2)

        # Progress bar (Progress Bar)
        self.progbar = QW.QProgressBar()

        # Import group (Group Area)
        input_form = QW.QFormLayout()
        input_form.setSpacing(15)
        input_form.addRow("CSV decimal point", self.in_csv_decimal)
        input_form.addRow(self.import_btn)
        input_form.addRow(self.remove_btn)

        import_split = CW.SplitterLayout()
        import_split.addLayout(input_form)
        import_split.addWidget(self.in_path_list)
        import_group = CW.GroupArea(import_split, "Import Datasets")

        # Input datasets preview (Form Layout)
        preview_form = QW.QFormLayout()
        preview_form.setSpacing(5)
        preview_form.addRow(self.input_info)
        preview_form.addRow("Previewed rows", self.nrows_spbox)

        # Export dataset group (Group Area)
        output_form = QW.QFormLayout()
        output_form.setSpacing(15)
        output_form.addRow("CSV decimal point", self.out_csv_decimal)
        output_form.addRow("CSV separator", self.out_csv_separator)
        output_form.addRow(self.save_btn)

        export_split = CW.SplitterLayout()
        export_split.addLayout(output_form)
        export_split.addWidget(self.merged_info)
        export_group = CW.GroupArea(export_split, "Export Dataset")

        # Adjust main layout
        main_vbox = QW.QVBoxLayout()
        main_vbox.setSpacing(25)
        main_vbox.addWidget(import_group)
        main_vbox.addLayout(preview_form)
        main_vbox.addWidget(self.merge_btn)
        main_vbox.addWidget(export_group)
        main_vbox.addWidget(self.progbar)
        main_layout = QW.QVBoxLayout()
        main_layout.addWidget(CW.GroupScrollArea(main_vbox))
        self.setLayout(main_layout)

    def _connect_slots(self) -> None:
        """
        Signals-slots connector.

        """
        self.import_btn.clicked.connect(self.importDatasets)
        self.in_path_list.itemClicked.connect(self.showInputDatasetPreview)
        self.remove_btn.clicked.connect(self.removeDatasets)
        self.merge_btn.clicked.connect(self.mergeDatasets)
        self.save_btn.clicked.connect(self.save)

    def importDatasets(self) -> None:
        """
        Import ground truth datasets from files. In order to be more
        memory friendly, the datasets paths are saved and displayed
        without actually loading the entire dataframe.

        """
        # Do nothing if paths are invalid or the file dialog is canceled
        ftype = "CSV (*.csv)"
        paths = CW.FileDialog(
            self, "open", "Load Datasets", ftype, multifile=True
        ).get_paths()
        if not paths:
            return

        # Add datasets paths to list, but skip those already added
        for p in paths:
            if len(self.in_path_list.findItems(p, Qt.MatchFlag.MatchExactly)):
                continue
            else:
                self.in_path_list.addItem(p)

    def removeDatasets(self) -> None:
        """
        Remove selected datasets.

        """
        if len(self.in_path_list.selectedItems()):
            self.in_path_list.removeSelected()
            self.input_info.clear()

    def showInputDatasetPreview(self, item: QW.QListWidgetItem | None) -> None:
        """
        Show a preview of the first rows of the input dataset held by
        'item'. This is useful to check all the dataset's columns names.

        Parameters
        ----------
        item : QListWidgetItem | None
            List item holding the dataset path.
        """
        if item is None:
            return

        # Get dataset preview
        try:
            dec = self.in_csv_decimal.currentText()
            nrows = self.nrows_spbox.value()
            preview = dtools.dataframe_preview(item.text(), dec, n_rows=nrows)
        except FileNotFoundError:
            CW.MsgBox(self, "Crit", "File was deleted, moved or renamed.")
            return
        except (OSError, ValueError, TypeError) as e:
            crashlog.logger.handle_caught_exception(e, self)
            dtext = crashlog.logger.log_location_msg
            CW.MsgBox(self, "Crit", "Failed to read dataset.", dtext)
            return

        # Show preview in the info area
        self.input_info.clear()
        text = f"DATAFRAME PREVIEW\n(First {nrows} rows)\n\n{preview!r}"
        self.input_info.setText(text)

    def showOutputDatasetPreview(self) -> None:
        """
        Show a preview of the output merged dataset.

        """
        if self.merged_dataset is None:
            return

        prev = repr(self.merged_dataset.dataframe)
        class_count = self.merged_dataset.column_count(-1)
        cnt = "\n".join(f"{k} = {v}" for k, v in class_count.items())
        header1, header2 = "MERGED DATAFRAME PREVIEW", "\nPER-CLASS DATA COUNT"
        text = f"{header1}\n\n{prev}\n\n{header2}\n\n{cnt}"
        self.merged_info.setText(text)

    def mergeDatasets(self) -> None:
        """
        Merge the loaded datasets.

        """
        # Check for at least two imported datasets
        if self.in_path_list.count() < 2:
            CW.MsgBox(self, "Crit", "Import at least two datasets.")
            return

        # Check that all paths do still exist
        paths = [item.text() for item in self.in_path_list.getItems()]
        if not all(os.path.exists(p) for p in paths):
            err_msg = "Some datasets have been deleted, moved or renamed."
            CW.MsgBox(self, "Crit", err_msg)
            return

        # Start from first path (pop(0)) and iteratively merge datasets
        self.progbar.setRange(0, len(paths))
        dec = self.in_csv_decimal.currentText()
        ds = dtools.GroundTruthDataset.load(paths.pop(0), dec, chunks=True)
        self.progbar.setValue(1)

        for n, p in enumerate(paths, start=2):
            try:
                self.progbar.setValue(n)
                ds.merge(dtools.GroundTruthDataset.load(p, dec, chunks=True))
            except (OSError, ValueError, TypeError) as e:
                crashlog.logger.handle_caught_exception(e, self)
                dtext = crashlog.logger.log_location_msg
                self.progbar.reset()
                CW.MsgBox(self, "Crit", "Failed to merge datasets.", dtext)

        self.progbar.reset()

        # Update attribute and save button state. Show dataset preview.
        self.merged_dataset = ds
        self.save_btn.setEnabled(True)
        self.showOutputDatasetPreview()

    def save(self) -> None:
        """
        Save merged datasets to file.

        """
        # Exit function if merged dataset is invalid (safety)
        if self.merged_dataset is None:
            return

        # Exit function if outpath is invalid or file dialog is canceled
        ftype = "CSV (*.csv)"
        outpath = CW.FileDialog(self, "save", "Save Dataset", ftype).get_path()
        if not outpath:
            return

        # Save dataset
        sep = self.out_csv_separator.currentText()
        dec = self.out_csv_decimal.currentText()
        try:
            self.merged_dataset.save(outpath, sep, dec)
            CW.MsgBox(self, "Info", "Succesfully saved merged dataset.")
        except (OSError, ValueError, TypeError) as e:
            crashlog.logger.handle_caught_exception(e, self)
            dtext = crashlog.logger.log_location_msg
            CW.MsgBox(self, "Crit", "Failed to save merged dataset.", dtext)


class SubSampleDataset(QW.QDialog):
    def __init__(self, parent: QW.QWidget | None = None) -> None:
        """
        A dialog to create a sub-sampled copy of an existing ground
        truth dataset, allowing the selection of the mineral classes to
        include.

        Parameters
        ----------
        parent : QWidget | None, optional
            The GUI parent of this dialog. The default is None.
        """
        super().__init__(parent)

        # Set dialog widget attributes
        self.resize(600, 850)
        self.setWindowTitle("Sub-sample Dataset")
        self.setWindowIcon(style.getIcon("GEAR"))
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

        # Define main attributes
        self.reader = dtools.CsvChunkReader(QLocale().decimalPoint())
        self.original_dataset: dtools.GroundTruthDataset | None = None
        self.subsampled_dataset: dtools.GroundTruthDataset | None = None

        # Initialize GUI and connect its signals with slots
        self._init_ui()
        self._connect_slots()

    def _init_ui(self) -> None:
        """
        GUI constructor.

        """
        # Import Dataset (Styled Button)
        self.import_btn = CW.StyledButton(style.getIcon("IMPORT"), "Import")

        # Imported dataset path (Path Label)
        self.in_dataset_path = CW.PathLabel(
            full_display=False, placeholder="No dataset loaded"
        )

        # Decimal point character selector for imported dataset
        self.in_csv_decimal = CW.DecimalPointSelector()

        # Imported dataset preview area (Document Browser)
        ph1 = "A preview of the original dataset will be displayed here"
        self.in_dataset_info = CW.DocumentBrowser(tbar=False, placeholder=ph1)

        # Class selector (Twin Styled List Widgets)
        self.original_classes = CW.StyledListWidget()
        self.subsampled_classes = CW.StyledListWidget()
        for wid in (self.original_classes, self.subsampled_classes):
            wid.setAcceptDrops(True)
            wid.setDragEnabled(True)
            wid.setDefaultDropAction(Qt.DropAction.MoveAction)
            wid.setSortingEnabled(True)

        # Hint icon (Label)
        hint_icon = QW.QLabel()
        hint_icon.setPixmap(QPixmap(str(style.ICONS.get("INVERT"))))
        hint_icon.setToolTip("Drag & drop to include/exclude classes")

        # Class counter (Label)
        self.counter_lbl = QW.QLabel()

        # Sub-sample dataset (Styled Button)
        self.subsample_btn = CW.StyledButton(
            text="Sub-sample", bg=style.OK_GREEN
        )

        # Decimal point character selector for sub-sampled dataset
        self.out_csv_decimal = CW.DecimalPointSelector()

        # Separator character selector for sub-sampled dataset
        self.out_csv_separator = CW.SeparatorSymbolSelector()

        # Save (Styled Button)
        self.save_btn = CW.StyledButton(style.getIcon("SAVE"), "Save")
        self.save_btn.setEnabled(False)

        # Sub-sampled dataset preview area (Document Browser)
        ph2 = "A preview of the sub-sampled dataset will be displayed here"
        self.out_dataset_info = CW.DocumentBrowser(tbar=False, placeholder=ph2)

        # Progress bar (ProgressBar)
        self.progbar = QW.QProgressBar()

        # Import group (Group Area)
        input_form = QW.QFormLayout()
        input_form.setSpacing(15)
        input_form.addRow("CSV decimal point", self.in_csv_decimal)
        input_form.addRow(self.import_btn)
        input_form.addRow(self.in_dataset_path)

        import_split = CW.SplitterLayout()
        import_split.addLayout(input_form)
        import_split.addWidget(self.in_dataset_info)
        import_group = CW.GroupArea(import_split, "Import Dataset")

        # Twin lists grid (Grid Layout)
        twin_grid = QW.QGridLayout()
        twin_grid.setSpacing(5)
        twin_grid.addWidget(QW.QLabel("EXCLUDED"), 0, 0, style.A_HCENTER)
        twin_grid.addWidget(QW.QLabel("INCLUDED"), 0, 2, style.A_HCENTER)
        twin_grid.addWidget(self.original_classes, 1, 0)
        twin_grid.addWidget(hint_icon, 1, 1)
        twin_grid.addWidget(self.subsampled_classes, 1, 2)
        twin_grid.addWidget(self.counter_lbl, 2, 0, 1, -1, style.A_HCENTER)

        # Export group (Group Area)
        output_form = QW.QFormLayout()
        output_form.setSpacing(15)
        output_form.addRow("CSV decimal point", self.out_csv_decimal)
        output_form.addRow("CSV separator", self.out_csv_separator)
        output_form.addRow(self.save_btn)

        export_split = CW.SplitterLayout()
        export_split.addLayout(output_form)
        export_split.addWidget(self.out_dataset_info)
        export_group = CW.GroupArea(export_split, "Export Dataset")

        # Adjust main layout
        main_vbox = QW.QVBoxLayout()
        main_vbox.setSpacing(25)
        main_vbox.addWidget(import_group)
        main_vbox.addLayout(twin_grid)
        main_vbox.addWidget(self.subsample_btn)
        main_vbox.addWidget(export_group)
        main_vbox.addWidget(self.progbar)
        main_layout = QW.QVBoxLayout()
        main_layout.addWidget(CW.GroupScrollArea(main_vbox))
        self.setLayout(main_layout)

    def _connect_slots(self) -> None:
        """
        Signals-slots connector.

        """
        # Chunk reader related signals
        self.in_csv_decimal.currentTextChanged.connect(self.reader.set_decimal)
        self.reader.thread.iterCompleted.connect(self.progbar.setValue)
        self.reader.thread.taskFinished.connect(self._parseReaderResult)

        # Count class amount when clicked
        self.original_classes.itemClicked.connect(self.countClass)
        self.subsampled_classes.itemClicked.connect(self.countClass)

        # Import, sub-sample and save buttons
        self.import_btn.clicked.connect(self.importDataset)
        self.subsample_btn.clicked.connect(self.subSampleDataset)
        self.save_btn.clicked.connect(self.save)

    def resetDialog(self) -> None:
        """
        Reset some GUI widgets to their initial state.

        """
        self.original_classes.clear()
        self.subsampled_classes.clear()
        self.counter_lbl.clear()
        self.in_dataset_info.clear()
        self.out_dataset_info.clear()
        self.save_btn.setEnabled(False)

    def importDataset(self) -> None:
        """
        Import an existing ground truth dataset. This method launches
        the CSV chunk reader thread.

        """
        # Do nothing if path is invalid or file dialog is canceled
        ftype = "CSV (*.csv)"
        path = CW.FileDialog(self, "open", "Load Dataset", ftype).get_path()
        if not path:
            return

        # Update GUI
        self.resetDialog()
        self.in_dataset_path.setPath(path)

        # Reset sub-sampled dataset
        self.subsampled_dataset = None

        # Load dataset chunks (threaded)
        self.progbar.setRange(0, self.reader.chunks_number(path))
        self.reader.read_threaded(path)

    def _parseReaderResult(self, result: tuple, success: bool) -> None:
        """
        Parse the result of the chunk reader thread.

        Parameters
        ----------
        result : tuple
            Result of chunk reader thread.
        success : bool
            Whether the chunk reader task finished succesfully or not.
        """
        # Reset progress bar
        self.progbar.reset()

        if success:
            self.progbar.setRange(0, 3)

            # Compile dataset
            self.progbar.setValue(1)
            dataframe = self.reader.combine_chunks(result)
            self.original_dataset = dtools.GroundTruthDataset(dataframe)

            # Update GUI
            self.progbar.setValue(2)
            self.showDatasetPreview("original")

            # Split dataset features from targets and update widgets
            try:
                self.original_dataset.split_features_targets(split_idx=-1)
                self.original_dataset.update_encoder()
                targets = self.original_dataset.encoder.keys()
                self.original_classes.addItems(targets)
                self.progbar.setValue(3)
            except (ValueError, TypeError, IndexError) as e:
                self.original_dataset = None
                self.in_dataset_path.clearPath()
                crashlog.logger.handle_caught_exception(e, self)
                text = "Dataset contains invalid data."
                dtext = crashlog.logger.log_location_msg
                CW.MsgBox(self, "Crit", text, dtext)

            finally:
                self.progbar.reset()

        else:
            self.original_dataset = None
            self.in_dataset_path.clearPath()
            crashlog.logger.handle_caught_exception(result[0], self)
            dtext = crashlog.logger.log_location_msg
            CW.MsgBox(self, "Crit", "Dataset loading failed.", dtext)

    def showDatasetPreview(
        self, dataset: Literal["original", "sub-sampled"]
    ) -> None:
        """
        Show a preview of the provided 'dataset'.

        Parameters
        ----------
        dataset : Literal["original", "sub-sampled"]
            Which dataset's preview should be displayed.

        Raises
        -------
        ValueError
            Raised if 'dataset' is not "original" or "sub-sampled".
        """
        # Determine dataset and info browser widget
        match dataset:
            case "original":
                ds = self.original_dataset
                wid = self.in_dataset_info
            case "sub-sampled":
                ds = self.subsampled_dataset
                wid = self.out_dataset_info
            case _:
                raise ValueError(f'Invalid dataset argument: "{dataset}".')

        # Make sure choosen dataset is valid (safety)
        if ds is None:
            return

        # Build and show the preview
        prev = repr(ds.dataframe)
        cnt = "\n".join(f"{k} = {v}" for k, v in ds.column_count(-1).items())
        header = f"{dataset.upper()} DATAFRAME PREVIEW"
        text = f"{header}\n\n{prev}\n\n\nPER-CLASS DATA COUNT\n\n{cnt}"
        wid.setText(text)

    def countClass(self, item: QW.QListWidgetItem) -> None:
        """
        Show the number of instances of the selected class in the
        dataset.

        Parameters
        ----------
        item : QListWidgetItem
            Selected class item.
        """
        if self.original_dataset is None:  # safety
            return
        class_name = item.text()
        count = np.count_nonzero(self.original_dataset.targets == class_name)
        self.counter_lbl.setText(f"{class_name} = {count}")

    def subSampleDataset(self) -> None:
        """
        Sub-sample the original dataset.

        """
        # Deny sub-sampling if no original dataset is imported
        if self.original_dataset is None:
            CW.MsgBox(self, "Crit", "Import a dataset first.")
            return

        # Deny sub-sampling if no classes are selected
        count = self.subsampled_classes.count()
        if count == 0:
            CW.MsgBox(self, "Crit", "Include at least one class.")
            return

        # Get selected class labels
        self.progbar.setRange(0, 3)
        self.progbar.setValue(1)
        items = [self.subsampled_classes.item(row) for row in range(count)]
        labels = [i.text() for i in items if i is not None]

        # Sub sample dataset
        self.progbar.setValue(2)
        self.subsampled_dataset = self.original_dataset.sub_sample(-1, labels)

        # Update GUI
        self.progbar.setValue(3)
        self.showDatasetPreview("sub-sampled")
        self.save_btn.setEnabled(True)
        self.progbar.reset()

    def save(self) -> None:
        """
        Save sub-sampled dataset to disk.

        """
        # Exit function if sub-sampled dataset is invalid (safety)
        if self.subsampled_dataset is None:
            self.save_btn.setEnabled(False)
            CW.MsgBox(self, "Crit", "Sub-sample the dataset first.")
            return

        # Exit function if outpath is invalid or file dialog is canceled
        ftype = "CSV (*.csv)"
        outpath = CW.FileDialog(self, "save", "Save Dataset", ftype).get_path()
        if not outpath:
            return

        # Save dataset
        separator_char = self.out_csv_separator.currentText()
        decimal_char = self.out_csv_decimal.currentText()
        try:
            self.subsampled_dataset.save(outpath, separator_char, decimal_char)
            CW.MsgBox(self, "Info", "Dataset successfully saved.")

        except (OSError, ValueError, TypeError) as e:
            crashlog.logger.handle_caught_exception(e, self)
            dtext = crashlog.logger.log_location_msg
            CW.MsgBox(self, "Crit", "Failed to save dataset.", dtext)


class ImageToInputMap(QW.QDialog):
    def __init__(self, parent: QW.QWidget | None = None) -> None:
        """
        A dialog to convert images to InputMaps. Multi-channel images
        can be optionally split into 1-channel images and converted as
        well.

        Parameters
        ----------
        parent : QWidget | None, optional
            The GUI parent of this dialog. The default is None.
        """
        super().__init__(parent)

        # Set dialog widget attributes
        self.resize(1280, 720)
        self.setWindowTitle("Image To Input Map")
        self.setWindowIcon(style.getIcon("GEAR"))
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

        # Set main attribute
        self.preview_size = QSize(128, 128)

        # Initialize GUI and connect its signals with slots
        self._init_ui()
        self._connect_slots()

    def _init_ui(self) -> None:
        """
        GUI constructor.

        """
        # Import images (Styled Button)
        self.import_btn = CW.StyledButton(style.getIcon("IMPORT"), "Import")

        # Remove images (Styled Button)
        self.remove_btn = CW.StyledButton(style.getIcon("REMOVE"), "Remove")

        # Images list (Styled List Widget)
        self.img_list = CW.StyledListWidget()
        self.img_list.setIconSize(self.preview_size)
        self.img_list.setSpacing(5)

        # Split multichannel images (Check Box)
        self.split_cbox = QW.QCheckBox("Split multi-channel images")
        self.split_cbox.setChecked(True)

        # Output map extension (Styled Combo Box)
        self.map_ext_combox = CW.StyledComboBox()
        self.map_ext_combox.addItems([".gz", ".txt"])

        # Convert (Styled Button)
        self.convert_btn = CW.StyledButton(text="Convert", bg=style.OK_GREEN)

        # Progress bar (Progress Bar)
        self.progbar = QW.QProgressBar()

        # Adjust layout
        left_form = QW.QFormLayout()
        left_form.setVerticalSpacing(15)
        left_form.addRow(self.split_cbox)
        left_form.addRow("Output map format", self.map_ext_combox)
        left_form.addRow(self.convert_btn)
        left_scroll = CW.GroupScrollArea(left_form, "Options")

        right_grid = QW.QGridLayout()
        right_grid.addWidget(self.import_btn, 0, 0)
        right_grid.addWidget(self.remove_btn, 0, 1)
        right_grid.addWidget(self.img_list, 1, 0, 1, -1)
        right_scroll = CW.GroupScrollArea(right_grid, frame=True)

        splitter = CW.SplitterGroup([left_scroll, right_scroll], (0, 1))
        main_layout = QW.QVBoxLayout()
        main_layout.addWidget(splitter)
        main_layout.addWidget(self.progbar)
        self.setLayout(main_layout)

    def _connect_slots(self) -> None:
        """
        Signals-slots connector.

        """
        self.import_btn.clicked.connect(self.importImages)
        self.remove_btn.clicked.connect(self.img_list.removeSelected)
        self.convert_btn.clicked.connect(self.convertImages)

    def importImages(self) -> None:
        """
        Import image paths and show small image previews.

        """
        # Do nothing if paths are invalid or the file dialog is canceled
        f = "TIF (*.tif *.tiff);;BMP (*.bmp);;PNG (*.png);;JPEG (*.jpg *.jpeg)"
        paths = CW.FileDialog(
            self, "open", "Load Images", f, multifile=True
        ).get_paths()
        if not paths:
            return

        # Add images paths and icon previews to list
        self.progbar.setRange(0, len(paths))
        for n, p in enumerate(paths, start=1):
            self.progbar.setValue(n)
            # Skip paths that were already added
            if len(self.img_list.findItems(p, Qt.MatchFlag.MatchExactly)):
                continue
            # BUG TIFF file previews spam warnings on the console
            pixmap = QPixmap(p).scaled(self.preview_size, style.ARM_KEEP)
            self.img_list.addItem(QW.QListWidgetItem(QIcon(pixmap), p))
        self.progbar.reset()

    def convertImages(self) -> None:
        """
        Convert images to InputMaps and save them.

        """
        # Deny conversion if no image is loaded
        img_count = self.img_list.count()
        if not img_count:
            CW.MsgBox(self, "Crit", "No image loaded.")
            return

        # Do nothing if directory is invalid or the dialog is canceled
        outdir = CW.FileDialog(
            self, "save", "Output Folder", multifile=True
        ).get_path()
        if not outdir:
            return

        # Try converting images to Input Maps and saving them
        failed: list[str] = []
        ext = str(self.map_ext_combox.currentText())
        self.progbar.setRange(0, img_count)

        for n, i in enumerate(self.img_list.getItems(), start=1):
            path = i.text()
            fname = cf.path2filename(path) + ext
            self.progbar.setValue(n)

            try:
                # Convert image to array
                array = iatools.image2array(path, InputMap._DTYPE)

                # Save map; split multi-channel arrays, if requested
                if array.ndim == 3 and self.split_cbox.isChecked():
                    channels = np.split(array, array.shape[-1], axis=2)
                    for idx, c in enumerate(channels, start=1):
                        fname_channel = cf.extend_filename(fname, f"_ch{idx}")
                        out = os.path.join(outdir, fname_channel)
                        InputMap(np.squeeze(c)).save(out)
                else:
                    out = os.path.join(outdir, fname)
                    InputMap(array).save(out)

            except (OSError, ValueError, TypeError, MemoryError) as e:
                failed.append(path)
                crashlog.logger.handle_caught_exception(e, self)

        self.progbar.reset()

        # Send message box with success confirm or error warnings
        if len(failed):
            dtext = (
                f"Affected files:\n{'\n'.join(failed)}"
                f"\n\n{crashlog.logger.log_location_msg}"
            )
            CW.MsgBox(self, "Warn", "Failed to convert some images.", dtext)
            return

        else:
            CW.MsgBox(self, "Info", "Images successfully converted.")
            return


class ImageToMineralMap(QW.QDialog):
    _MAX_CLASSES = 32768  # (2 ** 16) / 2 (can be more)

    def __init__(self, parent: QW.QWidget | None = None):
        """
        A dialog to convert images to Mineral Maps.

        Parameters
        ----------
        parent : QWidget | None, optional
            The GUI parent of this dialog. The default is None.
        """
        super().__init__(parent)

        # Set dialog widget attributes
        self.resize(1280, 720)
        self.setWindowTitle("Image To Mineral Map")
        self.setWindowIcon(style.getIcon("GEAR"))
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

        # Set main attribute
        self.image_array: np.ndarray | None = None
        self.minmap: MineralMap | None = None

        # Initialize GUI and connect its signals with slots
        self._init_ui()
        self._connect_slots()

    def _init_ui(self) -> None:
        """
        GUI constructor.

        """
        # Import image (Styled Button)
        self.import_btn = CW.StyledButton(style.getIcon("IMPORT"), "Import")

        # Image path (Path Label)
        self.path_lbl = CW.PathLabel(full_display=False)

        # Pixel color delta (Styled Spin Box)
        self.delta_spbox = CW.StyledSpinBox(1, 255)
        self.delta_spbox.setValue(128)
        self.delta_spbox.setToolTip("Minimum color variance to split classes")

        # Convert (Styled Button)
        self.convert_btn = CW.StyledButton(text="Convert", bg=style.OK_GREEN)

        # Legend (Legend)
        self.legend = CW.Legend()

        # Save (Styled Button)
        self.save_btn = CW.StyledButton(style.getIcon("SAVE"), "Save")
        self.save_btn.setEnabled(False)

        # Canvas (Image Canvas)
        self.canvas = plots.ImageCanvas(size=(5, 3.75))

        # Navigation Toolbar (Navigation Toolbar)
        self.navtbar = plots.NavTbar.imageCanvasDefault(self.canvas, self)

        # Progress bar (Progress Bar)
        self.progbar = QW.QProgressBar()

        # Adjust layout
        options_vbox = QW.QFormLayout()
        options_vbox.setVerticalSpacing(15)
        options_vbox.addRow("Color delta", self.delta_spbox)
        options_vbox.addRow(self.convert_btn)
        options_vbox.addRow(self.legend)
        options_vbox.addRow(self.save_btn)
        options_group = CW.GroupArea(options_vbox, "Options")

        left_vbox = QW.QVBoxLayout()
        left_vbox.addWidget(self.import_btn)
        left_vbox.addWidget(self.path_lbl)
        left_vbox.addWidget(options_group)
        left_scoll = CW.GroupScrollArea(left_vbox)

        right_vbox = QW.QVBoxLayout()
        right_vbox.addWidget(self.navtbar)
        right_vbox.addWidget(self.canvas)
        right_scroll = CW.GroupScrollArea(right_vbox)

        splitter = CW.SplitterGroup((left_scoll, right_scroll), (0, 1))
        main_layout = QW.QVBoxLayout()
        main_layout.addWidget(splitter)
        main_layout.addWidget(self.progbar)
        self.setLayout(main_layout)

    def _connect_slots(self) -> None:
        """
        Signals-slots connector.

        """
        # Canvas right-click context menu
        self.canvas.customContextMenuRequested.connect(self.showContextMenu)

        # Buttons signals
        self.import_btn.clicked.connect(self.importImage)
        self.convert_btn.clicked.connect(self.convertImage)
        self.save_btn.clicked.connect(self.saveMineralMap)

        # Legend signals
        self.legend.colorChangeRequested.connect(self.changeColor)
        self.legend.itemRenameRequested.connect(self.renameClass)
        self.legend.itemHighlightRequested.connect(self.highlightClass)

    def showContextMenu(self, point: QPoint) -> None:
        """
        Shows a context menu with custom actions.

        Parameters
        ----------
        point : QPoint
            The position of the context menu event.
        """
        # Get context menu from NavTbar actions
        menu = self.canvas.get_navigation_context_menu(self.navtbar)
        # Show the menu where the user triggered the event
        menu.exec(self.canvas.mapToGlobal(point))

    def importImage(self) -> None:
        """
        Import image from file and store it as a NumPy array.

        """
        # Do nothing if image path is invalid or file dialog is canceled
        f = "TIF (*.tif *.tiff);;BMP (*.bmp);;PNG (*.png);;JPEG (*.jpg *.jpeg)"
        path = CW.FileDialog(self, "open", "Load Image", f).get_path()
        if not path:
            return

        # Store the image array
        try:
            self.image_array = iatools.image2array(path, dtype="int32")
            self.path_lbl.setPath(path)
        except (OSError, ValueError, MemoryError) as e:
            crashlog.logger.handle_caught_exception(e, self)
            dtext = crashlog.logger.log_location_msg
            CW.MsgBox(self, "Crit", "Failed to import image.", dtext)

    def convertImage(self) -> None:
        """
        Convert imported image into a mineral map.

        """
        # Deny conversion if no image is loaded
        if self.image_array is None:
            CW.MsgBox(self, "Crit", "No image loaaded.")
            return

        # Get image array shape
        array = self.image_array.copy()
        if array.ndim == 3:
            row, col, chan = array.shape
        else:
            row, col = array.shape
            chan = 1

        # Convert greyscale (and binary) arrays to RGB
        if chan == 1:
            if ((array == 0) | (array == 1)).all():
                array = iatools.binary2greyscale(array)
            array = iatools.greyscale2rgb(array)

        # Convert RGBA array to RGB
        elif chan == 4:
            array = iatools.rgba2rgb(array)

        # Deny conversion if image has 2 or > 4 channels (possible?)
        elif chan == 2 or chan > 4:
            CW.MsgBox(self, "Crit", "This image cannot be converted.")
            return

        # Get unique RGB values, using color delta to reduce variance
        delta = self.delta_spbox.value()
        array = (array // delta) * delta
        array = array.reshape(-1, 3)
        unique = np.unique(array, axis=0)

        # Deny conversion if classes exceed maximum amount
        if (n_classes := len(unique)) > self._MAX_CLASSES:
            CW.MsgBox(self, "Crit", "Too many classes found.")
            return

        # Build a flattened minmap
        self.progbar.setRange(0, n_classes)
        minmap = np.empty((row * col), dtype=MineralMap._DTYPE_STR)
        palette: dict[int, tuple[int, int, int]] = {}
        for n, rgb in enumerate(unique):
            self.progbar.setValue(n + 1)
            mask = (array == rgb).all(axis=1)
            minmap[mask] = f"{n:05d}"  # Ensure correct classes order in legend
            palette[n] = tuple(rgb)

        # Construct mineral map object
        self.minmap = MineralMap(minmap.reshape(row, col), palette=palette)

        # Plot the map and update legend
        title = self.path_lbl.text()
        mmap_enc, encoder, colors = self.minmap.get_plot_data()
        self.canvas.draw_discretemap(mmap_enc, encoder, colors, title)
        self.legend.refresh(self.minmap)

        # Enable the save button
        self.save_btn.setEnabled(True)

        # Reset progress bar
        self.progbar.reset()

    def saveMineralMap(self) -> None:
        """
        Save mineral map to file.

        """
        # Do nothing if the mineral map is invalid (safety)
        if self.minmap is None:
            return

        # Do nothing if output path is invalid or file dialog is canceled
        ftype = "Mineral map (*.mmp)"
        outpath = CW.FileDialog(self, "save", "Save Map", ftype).get_path()
        if not outpath:
            return

        # Save mineral map
        try:
            self.minmap.save(outpath)
            CW.MsgBox(self, "Info", "Map successfully saved.")
        except (OSError, ValueError, TypeError) as e:
            crashlog.logger.handle_caught_exception(e, self)
            dtext = crashlog.logger.log_location_msg
            CW.MsgBox(self, "Crit", "Failed to save map.", dtext)

    def changeColor(
        self, legend_item: QW.QTreeWidgetItem, color: tuple[int, int, int]
    ) -> None:
        """
        Alter the displayed color of a mineral class. The changes are
        propagated to mineral map, canvas and legend. The arguments are
        specifically compatible with the 'colorChangeRequested' signal
        emitted by the legend (see 'Legend' class for more details).

        Parameters
        ----------
        legend_item : QTreeWidgetItem
            The legend item that requested the color change.
        color : tuple[int, int, int]
            RGB triplet.
        """
        if self.minmap is None:  # safety
            return

        # Change color in the mineral map
        class_name = legend_item.text(1)
        self.minmap.set_phase_color(class_name, color)

        # Update canvas and legend
        self.canvas.alter_colormap(self.minmap.palette.values())
        self.legend.changeItemColor(legend_item, color)

    def renameClass(
        self, legend_item: QW.QTreeWidgetItem, new_name: str
    ) -> None:
        """
        Rename a mineral class. The changes are propagated to mineral
        map, canvas and legend. The arguments are specifically
        compatible with the 'itemRenameRequested' signal emitted by the
        legend (see 'Legend' class for more details).

        Parameters
        ----------
        legend_item : QTreeWidgetItem
            The legend item that requested to be renamed
        new_name : str
            New class name.
        """
        if self.minmap is None:  # safety
            return

        # Rename class in the mineral map
        old_name = legend_item.text(1)
        self.minmap.rename_phase(old_name, new_name)

        # Update canvas and legend
        mmap_enc, encoder, colors = self.minmap.get_plot_data()
        self.canvas.draw_discretemap(mmap_enc, encoder, colors)
        self.legend.renameClass(legend_item, new_name)

    def highlightClass(
        self, toggled: bool, legend_item: QW.QTreeWidgetItem
    ) -> None:
        """
        Highlight on/off the selected mineral class in the map canvas.
        The arguments are specifically compatible with the
        'itemHighlightRequested' signal emitted by the legend (see
        'Legend' class for more details).

        Parameters
        ----------
        toggled : bool
            Highlight toggle state.
        legend_item : QTreeWidgetItem
            The legend item that requested to be highlighted.
        """
        if self.minmap is None:  # safety
            return

        if toggled:
            vmin = vmax = self.minmap.as_id(legend_item.text(1))
        else:
            vmin = vmax = None

        self.canvas.update_clim(vmin, vmax)


class DummyMapsBuilder(QW.QDialog):
    def __init__(self, parent: QW.QWidget | None = None) -> None:
        """
        A dialog to generate dummy maps, useful as a placeholder for
        missing input maps when using model-based classifiers.

        Parameters
        ----------
        parent : QWidget | None, optional
            The GUI parent of this dialog. The default is None.
        """
        super().__init__(parent)

        # Set dialog widget attributes
        self.resize(1280, 720)
        self.setWindowTitle("Dummy Maps Builder")
        self.setWindowIcon(style.getIcon("GEAR"))
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

        # Set main attribute
        self.dummy_map: np.ndarray | None = None

        # Initialize GUI and connect its signals with slots
        self._init_ui()
        self._connect_slots()

    def _init_ui(self) -> None:
        """
        GUI constructor.

        """
        # Tool info (Styled Button)
        self.info_btn = CW.StyledButton(style.getIcon("INFO"))
        self.info_btn.setFlat(True)
        self.info_btn.setToolTip("Click for more info")

        # Map width (Styled Spin Box)
        self.width_spbox = CW.StyledSpinBox(1, 10**5)
        self.width_spbox.setValue(100)

        # Map height (Styled Spin Box)
        self.height_spbox = CW.StyledSpinBox(1, 10**5)
        self.height_spbox.setValue(100)

        # Shape of gamma distribution function (Styled Double Spin Box)
        self.shape_spbox = CW.StyledDoubleSpinBox(0.1, 100.0, 0.1)
        self.shape_spbox.setValue(1.5)
        self.shape_spbox.setToolTip("Shape of Gamma distribution function")

        # Scale of gamma distribution function (Styled Double Spin Box)
        self.scale_spbox = CW.StyledDoubleSpinBox(0.1, 100.0, 0.1)
        self.scale_spbox.setValue(1.0)
        self.scale_spbox.setToolTip("Scale of Gamma distribution function")

        # Generate random map (Styled Button)
        self.rand_btn = CW.StyledButton(text="Randomize", bg=style.OK_GREEN)

        # Save map (Styled Button)
        self.save_btn = CW.StyledButton(style.getIcon("SAVE"), "Save")

        # Preview histogram (Histogram Canvas)
        self.canvas = plots.HistogramCanvas(wheel_pan=False, wheel_zoom=False)

        # Navigation Toolbar for preview histogram (Navigation Toolbar)
        self.navtbar = plots.NavTbar.histCanvasDefault(self.canvas, self)

        # Adjust layout
        options_form = QW.QFormLayout()
        options_form.setVerticalSpacing(15)
        options_form.addRow(self.info_btn)
        options_form.addRow("Map width", self.width_spbox)
        options_form.addRow("Map height", self.height_spbox)
        options_form.addRow("Function shape", self.shape_spbox)
        options_form.addRow("Function scale", self.scale_spbox)
        options_group = CW.GroupArea(options_form, "Options")

        left_vbox = QW.QVBoxLayout()
        left_vbox.setSpacing(15)
        left_vbox.addWidget(options_group)
        left_vbox.addWidget(self.rand_btn)
        left_vbox.addWidget(self.save_btn)
        left_scroll = CW.GroupScrollArea(left_vbox)

        right_vbox = QW.QVBoxLayout()
        right_vbox.addWidget(self.navtbar)
        right_vbox.addWidget(self.canvas)
        right_scroll = CW.GroupScrollArea(right_vbox)

        main_layout = CW.SplitterLayout()
        main_layout.addWidget(left_scroll, 0)
        main_layout.addWidget(right_scroll, 1)
        self.setLayout(main_layout)

    def _connect_slots(self) -> None:
        """
        Signals-slots connector.

        """
        # Canvas right-click context menu
        self.canvas.customContextMenuRequested.connect(self.showContextMenu)

        # Buttons signals
        self.info_btn.clicked.connect(self.showToolInfo)
        self.rand_btn.clicked.connect(self.generateMap)
        self.save_btn.clicked.connect(self.saveMap)

    def showToolInfo(self) -> None:
        """
        Show a message box with information about the tool.

        """
        info = (
            "Build artificial noisy maps with near-zero values, randomized "
            "through a Gamma distribution function. These maps can be used "
            "as a placeholder for missing maps in a pre-trained model."
        )
        CW.MsgBox(self, "Info", info)

    def showContextMenu(self, point: QPoint) -> None:
        """
        Shows a context menu with custom actions.

        Parameters
        ----------
        point : QPoint
            The position of the context menu event.
        """
        # Get context menu from NavTbar actions
        menu = self.canvas.get_navigation_context_menu(self.navtbar)
        # Show the menu where the user triggered the event
        menu.exec(self.canvas.mapToGlobal(point))

    def generateMap(self) -> None:
        """
        Generate and render dummy map.

        """
        # Gather the parameters
        w = self.width_spbox.value()
        h = self.height_spbox.value()
        shp = self.shape_spbox.value()
        scl = self.scale_spbox.value()

        # Generate dummy map
        self.dummy_map = iatools.noisy_array(shp, scl, (h, w), InputMap._DTYPE)

        # Refresh the histogram
        self.canvas.update_canvas(self.dummy_map, title="Dummy map histogram")

    def saveMap(self) -> None:
        """
        Save dummy map to file.

        """
        # Deny saving if no map is generated
        if self.dummy_map is None:
            CW.MsgBox(self, "Crit", "No map generated.")
            return

        # Do nothing if output path is invalid or the dialog is canceled
        ftypes = "Compressed ASCII file (*.gz);;ASCII file (*.txt)"
        path = CW.FileDialog(self, "save", "Save Map", ftypes).get_path()
        if not path:
            return

        # Save map
        try:
            InputMap(self.dummy_map).save(path)
            CW.MsgBox(self, "Info", "Map saved succesfully.")
        except (OSError, ValueError, TypeError) as e:
            crashlog.logger.handle_caught_exception(e, self)
            dtext = crashlog.logger.log_location_msg
            CW.MsgBox(self, "Crit", "Failed to save map.", dtext)


class Preferences(QW.QDialog):
    def __init__(self, parent: QW.QWidget | None = None) -> None:
        """
        A dialog to access application preferences.

        Parameters
        ----------
        parent : QWidget | None, optional
            The GUI parent of this dialog. The default is None.
        """
        super().__init__(parent)

        # Set dialog widget attributes
        self.resize(420, 580)
        self.setWindowTitle("Preferences")
        self.setWindowIcon(style.getIcon("WRENCH"))
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

        self.readSettings()

        # Initialize GUI and connect its signals with slots
        self._init_ui()
        self._connect_slots()

    def _init_ui(self) -> None:
        """
        GUI constructor.

        """
        #  ----------------------------------------------------------  #
        #                      INTERFACE SETTINGS
        #  ----------------------------------------------------------  #
        # Application font-size (Styled Spin Box)
        self.fontsize_spbox = CW.StyledSpinBox(8, 16)
        self.fontsize_spbox.setValue(self._fontsize)

        # High DPI scaling (Check Box)
        self.dpi_cbox = QW.QCheckBox("High DPI scaling")
        self.dpi_cbox.setToolTip("Scale GUI with high resolution screens")
        self.dpi_cbox.setChecked(self._high_dpi_scaling)

        # Tools tabbed on opening (Check Box)
        self.tooltab_cbox = QW.QCheckBox("Tabbed tools")
        self.tooltab_cbox.setToolTip("Dock opened tools in the main window")
        self.tooltab_cbox.setChecked(self._tools_tabbed)

        # Smooth GUI (Check Box)
        self.smooth_cbox = QW.QCheckBox("Smooth resize")
        self.smooth_cbox.setToolTip("Smooth feedback when resizing widgets")
        self.smooth_cbox.setChecked(self._smooth_gui)

        # Interface tab (Group Scroll Area)
        gui_form = QW.QFormLayout()
        gui_form.setSpacing(15)
        gui_form.addRow("Font size", self.fontsize_spbox)
        gui_form.addRow(self.dpi_cbox)
        gui_form.addRow(self.tooltab_cbox)
        gui_form.addRow(self.smooth_cbox)
        gui_scroll = CW.GroupScrollArea(gui_form)

        #  ----------------------------------------------------------  #
        #                      PLOT STYLE SETTINGS
        #  ----------------------------------------------------------  #
        # ROI color (Styled Button)
        self.roi_col_btn = CW.StyledButton(
            CW.ColorIcon(self._roi_col), self._roi_col
        )

        # ROI selection color (Styled Button)
        self.roi_selcol_btn = CW.StyledButton(
            CW.ColorIcon(self._roi_selcol), self._roi_selcol
        )

        # ROI filled (Check Box)
        self.roi_filled_cbox = QW.QCheckBox("Filled")
        self.roi_filled_cbox.setChecked(self._roi_filled)

        # ROI group (Collapsible Area)
        roi_form = QW.QFormLayout()
        roi_form.setSpacing(15)
        roi_form.addRow("Color", self.roi_col_btn)
        roi_form.addRow("Selection color", self.roi_selcol_btn)
        roi_form.addRow(self.roi_filled_cbox)
        roi_group = CW.CollapsibleArea(roi_form, "ROI")

        # Plots tab (Group Scroll Area)
        plots_form = QW.QFormLayout()
        plots_form.setSpacing(15)
        plots_form.addRow(roi_group)
        plots_scroll = CW.GroupScrollArea(plots_form)

        #  ----------------------------------------------------------  #
        #                        DATA SETTINGS
        #  ----------------------------------------------------------  #
        # Decimal precision (Styled Spin Box)
        self.decimal_spbox = CW.StyledSpinBox(0, 6)
        self.decimal_spbox.setToolTip("Number of displayed decimal places")
        self.decimal_spbox.setValue(self._decimal_prec)

        # Mask merging rule (Radio Buttons Layout)
        btns = ("Intersection", "Union")
        idx = btns.index(self._mask_merge_type.capitalize())
        tip1 = "Show pixels if visible through at least one mask"
        tip2 = "Show pixels only if visible through all masks"
        self.mask_merge_btns = CW.RadioBtnLayout(btns, default=idx, orient="h")
        self.mask_merge_btns.setSpacing(5)
        for btn, tip in zip(self.mask_merge_btns.buttons(), (tip1, tip2)):
            btn.setToolTip(tip)

        # Phase count warning (Styled Spin Box)
        self.phase_count_spbox = CW.StyledSpinBox(15, 100)
        tip = "On mineral map loading, warn user if phases exceed this amount"
        self.phase_count_spbox.setToolTip(tip)
        self.phase_count_spbox.setValue(self._warn_phase_count)

        # Extended log (Check Box)
        self.extlog_cbox = QW.QCheckBox("Extended log")
        self.extlog_cbox.setToolTip("Save advanced info in custom model logs")
        self.extlog_cbox.setChecked(self._extended_log)

        # Mineral map group (Collapsible Area)
        mmap_form = QW.QFormLayout()
        mmap_form.setSpacing(15)
        mmap_form.addRow("Phase count warning", self.phase_count_spbox)
        mmap_group = CW.CollapsibleArea(mmap_form, "Mineral Map")

        # Mask group (Collapsible Area)
        mask_form = QW.QFormLayout()
        mask_form.setSpacing(15)
        mask_form.addRow("Default merge", self.mask_merge_btns)
        mask_group = CW.CollapsibleArea(mask_form, "Mask")

        # Model group (Collapsible Area)
        model_form = QW.QFormLayout()
        model_form.setSpacing(15)
        model_form.addRow(self.extlog_cbox)
        model_group = CW.CollapsibleArea(model_form, "Model")

        # Data tab (Group Scroll Area)
        data_form = QW.QFormLayout()
        data_form.setSpacing(15)
        data_form.addRow("Decimals", self.decimal_spbox)
        data_form.addRow(mmap_group)
        data_form.addRow(mask_group)
        data_form.addRow(model_group)
        data_scroll = CW.GroupScrollArea(data_form)

        #  ----------------------------------------------------------  #
        #                        DIALOG BUTTONS
        #  ----------------------------------------------------------  #
        # Ok (Styled Button)
        self.ok_btn = CW.StyledButton(text="Ok")

        # Cancel (Styled Button)
        self.cancel_btn = CW.StyledButton(text="Cancel")

        # Apply (Styled Button)
        self.apply_btn = CW.StyledButton(text="Apply")

        # Default (Styled Button)
        self.default_btn = CW.StyledButton(text="Default")

        #  ----------------------------------------------------------  #
        #                         MAIN LAYOUT
        #  ----------------------------------------------------------  #
        # Main widget (Styled Tab Widget)
        tabwid = CW.StyledTabWidget()
        tabwid.setTabBarExpanding()
        tabwid.wrap_tab(gui_scroll, title="Interface")
        tabwid.wrap_tab(plots_scroll, title="Plot Style")
        tabwid.wrap_tab(data_scroll, title="Data")

        # Dialog buttons layout
        btns_hbox = QW.QHBoxLayout()
        btns_hbox.addWidget(self.ok_btn)
        btns_hbox.addWidget(self.cancel_btn)
        btns_hbox.addWidget(self.apply_btn)
        btns_hbox.addWidget(self.default_btn)

        # Adjust main layout
        main_layout = QW.QVBoxLayout()
        main_layout.addWidget(tabwid)
        main_layout.addLayout(btns_hbox)
        self.setLayout(main_layout)

    def _connect_slots(self) -> None:
        """
        Signals-slots connector.

        """
        # High DPI scaling
        self.dpi_cbox.stateChanged.connect(
            lambda chk: setattr(self, "_high_dpi_scaling", bool(chk))
        )

        # Tabbed tools
        self.tooltab_cbox.stateChanged.connect(
            lambda chk: setattr(self, "_tools_tabbed", bool(chk))
        )

        # Smooth GUI
        self.smooth_cbox.stateChanged.connect(
            lambda chk: setattr(self, "_smooth_gui", bool(chk))
        )

        # ROI-related signals
        self.roi_col_btn.clicked.connect(self.changeRoiIconColor)
        self.roi_selcol_btn.clicked.connect(self.changeRoiIconColor)
        self.roi_filled_cbox.stateChanged.connect(
            lambda chk: setattr(self, "_roi_filled", bool(chk))
        )

        # Decimal precision
        self.decimal_spbox.valueChanged.connect(
            lambda v: setattr(self, "_decimal_prec", v)
        )

        # Phase count warning
        self.phase_count_spbox.valueChanged.connect(
            lambda v: setattr(self, "_warn_phase_count", v)
        )

        # Mask merging rule
        self.mask_merge_btns.selectionChanged.connect(self.changeMaskMergeRule)

        # Extended model logs
        self.extlog_cbox.stateChanged.connect(
            lambda chk: setattr(self, "_extended_log", bool(chk))
        )

        # Dialog buttons signals
        self.ok_btn.clicked.connect(lambda: self.saveEdits(exit=True))
        self.cancel_btn.clicked.connect(self.on_cancel)
        self.apply_btn.clicked.connect(self.saveEdits)
        self.default_btn.clicked.connect(self.resetToDefault)

    def on_cancel(self) -> None:
        """
        Actions to perform when the Cancel button is pressed.

        """
        self.close()

    def readSettings(self) -> None:
        """
        Read settings from settings.ini file.

        """
        self._fontsize = settings.manager.get("GUI/fontsize")
        self._high_dpi_scaling = settings.manager.get("GUI/high_dpi_scaling")
        self._smooth_gui = settings.manager.get("GUI/smooth_animation")
        self._tools_tabbed = settings.manager.get("GUI/tools_tabbed")
        self._roi_col = settings.manager.get("plots/roi_color")
        self._roi_selcol = settings.manager.get("plots/roi_selcolor")
        self._roi_filled = settings.manager.get("plots/roi_filled")
        self._decimal_prec = settings.manager.get("data/decimal_precision")
        self._extended_log = settings.manager.get("data/extended_model_log")
        self._mask_merge_type = settings.manager.get("data/mask_merging_rule")
        self._warn_phase_count = settings.manager.get("data/warn_phase_count")

    def writeSettings(self) -> None:
        """
        Write settings to settings.ini file.

        """
        settings.manager.set("GUI/fontsize", self._fontsize)
        settings.manager.set("GUI/high_dpi_scaling", self._high_dpi_scaling)
        settings.manager.set("GUI/smooth_animation", self._smooth_gui)
        settings.manager.set("GUI/tools_tabbed", self._tools_tabbed)
        settings.manager.set("plots/roi_color", self._roi_col)
        settings.manager.set("plots/roi_selcolor", self._roi_selcol)
        settings.manager.set("plots/roi_filled", self._roi_filled)
        settings.manager.set("data/decimal_precision", self._decimal_prec)
        settings.manager.set("data/extended_model_log", self._extended_log)
        settings.manager.set("data/mask_merging_rule", self._mask_merge_type)
        settings.manager.set("data/warn_phase_count", self._warn_phase_count)

    def changeRoiIconColor(self) -> None:
        """
        Set a new ROI (selection) color.

        """
        # Get the current color (HEX string)
        match btn := self.sender():
            case self.roi_col_btn:
                attr_name = "_roi_col"
            case self.roi_selcol_btn:
                attr_name = "_roi_selcol"
            case _:  # safety
                return

        # Set new current color if new color is valid
        current: str = getattr(self, attr_name)
        new = QW.QColorDialog.getColor(QColor(current), self)
        if new.isValid():
            new_hex = new.name(QColor.NameFormat.HexRgb)
            btn.setIcon(CW.ColorIcon(new_hex))
            btn.setText(new_hex)
            setattr(self, attr_name, new_hex)

    def changeMaskMergeRule(self, selected_id: int) -> None:
        """
        Change default mask merging mode based on the selected radio
        button.

        Parameters
        ----------
        selected_id : int
            Id of the selected radio button.
        """
        if (btn := self.mask_merge_btns.button(selected_id)) is not None:
            rule = btn.text().lower()
            self._mask_merge_type = rule

    def setAppFontSize(self) -> None:
        """
        Change app font size. Warning: some widgets needs to be
        repainted to apply the new fontsize.

        """
        self._fontsize = self.fontsize_spbox.value()
        app = QW.qApp
        font = app.font()
        font.setPointSize(self._fontsize)
        app.setFont(font)

    def resetToDefault(self) -> None:
        """
        Reset all settings to default values.

        """
        text = (
            "Reset preferences to default? Some changes may take effect after "
            "restarting the app."
        )
        msgbox = CW.MsgBox(self, "Quest", text)
        if msgbox.is_choice("Yes"):
            settings.manager.default()
            self.close()

    def saveEdits(self, exit: bool = False) -> None:
        """
        Save applied changes to settings and exit the dialog, if
        required.

        Parameters
        ----------
        exit : bool, optional
            Whether to close the dialog after saving. The default is
            False.
        """
        # Perform changes that can be applied on the fly
        self.setAppFontSize()

        # Save edits in settings.ini file
        self.writeSettings()

        # Close dialog if requested
        if exit:
            text = "Some changes may take effect after restarting the app."
            CW.MsgBox(self, "Info", text)
            self.close()


class CrashDialog(QW.QDialog):
    _GITHUB_URL = "https://github.com/albdag/X-Min-Learn/issues"

    def __init__(self, logger: crashlog.CrashLogger, parent=None) -> None:
        """
        A dialog that is displayed when the application crashes.

        Parameters
        ----------
        logger : CrashLogger
            The logger instance.
        parent : QWidget | None, optional
            The GUI parent of this dialog. The default is None.
        """
        super().__init__(parent)

        # Set dialog properties
        self.setFixedSize(420, 580)
        self.setWindowIcon(style.getIcon("LOGO_32"))
        self.setWindowTitle("Application Error")

        # Set main attribute
        self._logger = logger

        # Initialize GUI and connect its signals with slots
        self._init_ui()
        self._connect_slots()

    def _init_ui(self) -> None:
        """
        GUI constructor.

        """
        # Critical error icon
        icon_label = QW.QLabel()
        pixmap = QPixmap(str(style.ICONS.get("LOGO_32")))
        transform = Qt.TransformationMode.SmoothTransformation
        icon_label.setPixmap(pixmap.scaled(48, 48, style.ARM_KEEP, transform))

        # Header text
        header_text = "<b>The app encountered an unexpected issue</b>"
        header_label = QW.QLabel(header_text)

        # Info text
        info_text = (
            "An unexpected error occurred and the application crashed. \n\n"
            "Need support? Please report this issue on X-Min Learn GitHub "
            "repository. Don't forget to include the crash log file!"
        )
        info_label = QW.QLabel(info_text)
        info_label.setWordWrap(True)

        # Repository hyperlink
        link_text = f'<a href="{self._GITHUB_URL}">Report crash on GitHub</a>'
        link_label = QW.QLabel(link_text)
        link_label.setOpenExternalLinks(True)

        # Open log button
        self.open_log_btn = CW.StyledButton(text="Open log")

        # Close app button
        self.close_btn = CW.StyledButton(text="Close app")

        # Adjust layout
        header_layout = QW.QHBoxLayout()
        header_layout.addWidget(icon_label)
        header_layout.addStretch()
        header_layout.addWidget(header_label)

        btn_layout = QW.QHBoxLayout()
        btn_layout.addWidget(self.open_log_btn)
        btn_layout.addStretch()
        btn_layout.addWidget(self.close_btn)

        main_layout = QW.QVBoxLayout()
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.addSpacing(30)
        main_layout.addLayout(header_layout)
        main_layout.addSpacing(50)
        main_layout.addWidget(info_label)
        main_layout.addSpacing(30)
        main_layout.addWidget(link_label)
        main_layout.addStretch()
        main_layout.addLayout(btn_layout)
        self.setLayout(main_layout)

    def _connect_slots(self) -> None:
        """
        Signals-slots connector.

        """
        # Button actions
        self.open_log_btn.clicked.connect(self._logger.open_log)
        self.close_btn.clicked.connect(self.accept)
