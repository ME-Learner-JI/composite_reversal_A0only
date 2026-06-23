"""Tkinter GUI mirroring the MATLAB SAFE-DISPERSION workflow."""

from __future__ import annotations

from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from .config import (
    build_symmetric_stack,
    default_config,
    ensure_stack_has_elements,
    parse_laminate_stack,
    parse_vector_expression,
    stack_is_symmetric,
    stack_to_text,
    vector_to_expr,
)
from .io_utils import save_csv, save_mat
from .polar import build_polar_data
from .postprocess import postprocess_mode_shape
from .solver import safe_run

safe_dispersion_gui_result = None
safe_dispersion_gui_config = None


class ScrollableFrame(ttk.Frame):
    def __init__(self, master):
        super().__init__(master)
        self.canvas = tk.Canvas(self, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.content = ttk.Frame(self.canvas)
        self.content.bind("<Configure>", lambda _event: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.window_id = self.canvas.create_window((0, 0), window=self.content, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.scrollbar.grid(row=0, column=1, sticky="ns")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.canvas.bind("<Configure>", self._resize_content)

    def _resize_content(self, event):
        self.canvas.itemconfigure(self.window_id, width=event.width)


class EditableMatrix(ttk.Frame):
    def __init__(self, master, columns: list[str], rows: int, row_labels: list[str] | None = None, width: int = 10):
        super().__init__(master)
        self.columns = columns
        self.width = width
        self.row_labels = row_labels
        self.entries: list[list[ttk.Entry]] = []
        self.set_shape(rows, len(columns))

    def set_shape(self, rows: int, cols: int) -> None:
        for child in self.winfo_children():
            child.destroy()
        self.entries = []
        offset = 1 if self.row_labels is not None else 0
        if self.row_labels is not None:
            ttk.Label(self, text="").grid(row=0, column=0, padx=2, pady=1)
        for col, name in enumerate(self.columns[:cols]):
            ttk.Label(self, text=name, anchor="center").grid(row=0, column=col + offset, padx=2, pady=1, sticky="ew")
        for row in range(rows):
            if self.row_labels is not None:
                label = self.row_labels[row] if row < len(self.row_labels) else str(row + 1)
                ttk.Label(self, text=label, anchor="e").grid(row=row + 1, column=0, padx=2, pady=1, sticky="e")
            row_entries = []
            for col in range(cols):
                entry = ttk.Entry(self, width=self.width)
                entry.grid(row=row + 1, column=col + offset, padx=2, pady=1, sticky="ew")
                row_entries.append(entry)
            self.entries.append(row_entries)
        for col in range(cols + offset):
            self.columnconfigure(col, weight=1)

    def set_data(self, data: np.ndarray) -> None:
        data = np.asarray(data)
        rows, cols = data.shape
        if rows != len(self.entries) or cols != len(self.entries[0]):
            self.set_shape(rows, cols)
        for row in range(rows):
            for col in range(cols):
                entry = self.entries[row][col]
                entry.delete(0, tk.END)
                value = data[row, col]
                if np.isfinite(value):
                    entry.insert(0, f"{float(value):.12g}")

    def get_data(self) -> np.ndarray:
        rows = len(self.entries)
        cols = len(self.entries[0]) if rows else 0
        data = np.full((rows, cols), np.nan)
        for row in range(rows):
            for col in range(cols):
                text = self.entries[row][col].get().strip()
                if text:
                    data[row, col] = float(text)
        return data


class SafeDispersionGUI:
    MATERIAL_LABELS = {"Aluminum Plate": "aluminum", "Laminated Composite": "laminate"}
    MATERIAL_NAMES = {value: key for key, value in MATERIAL_LABELS.items()}
    PLOT_TYPES = {"Phase velocity": "phase", "Group velocity": "group", "Wave number": "wave"}
    SHAPE_TYPES = {"Displacement": "displacement", "Strain": "strain", "Stress": "stress"}
    DIRECTIVITY_TYPES = {"Phase velocity": "phase", "Group velocity": "group", "Slowness": "slowness"}
    PRESET_LABELS = {
        "All 0 deg": "all0",
        "0/90 symmetric": "0_90",
        "0/45 symmetric": "0_45",
        "0/-45 symmetric": "0_m45",
        "0/30/60 symmetric": "0_30_60",
        "0/45/-45 symmetric": "0_45_m45",
        "0/45/-45/90 symmetric": "0_45_m45_90",
        "45/-45/0 symmetric": "45_m45_0",
    }

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("SAFE-DISPERSION Python GUI")
        self.root.geometry("1500x900")
        self.config = default_config("laminate")
        self.result: dict | None = None
        self.assigned_result: dict | None = None
        self.assigned_config: dict | None = None
        self.current_direction_deg = 0.0
        self.stack_command_dirty = False
        self.solve_queue: queue.Queue = queue.Queue()
        self.line_modes: dict[object, int] = {}

        self._build_layout()
        self.load_config_to_controls(self.config)
        self.set_status("Ready.")

    def _build_layout(self) -> None:
        paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True)
        left = ttk.Frame(paned, padding=6)
        right = ttk.Frame(paned, padding=6)
        paned.add(left, weight=0)
        paned.add(right, weight=1)

        self.notebook = ttk.Notebook(left)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        self._create_material_tab()
        self._create_frequency_tab()
        self._create_solver_tab()

        status_frame = ttk.Frame(left)
        status_frame.pack(fill=tk.X, pady=(6, 0))
        self.progress = ttk.Progressbar(status_frame, mode="determinate", maximum=1.0)
        self.progress.pack(fill=tk.X)
        self.status_var = tk.StringVar(value="")
        ttk.Label(status_frame, textvariable=self.status_var, foreground="#18384c").pack(fill=tk.X, pady=(3, 0))

        self.figure = Figure(figsize=(9, 7), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas, right)
        toolbar.update()
        self.canvas.mpl_connect("pick_event", self._on_curve_picked)

    def _create_material_tab(self) -> None:
        frame = ScrollableFrame(self.notebook)
        self.notebook.add(frame, text="Material / Stack")
        tab = frame.content
        tab.columnconfigure(1, weight=1)

        ttk.Label(tab, text="Material", anchor="e").grid(row=0, column=0, sticky="e", padx=4, pady=4)
        self.material_var = tk.StringVar()
        material = ttk.Combobox(tab, textvariable=self.material_var, values=list(self.MATERIAL_LABELS), state="readonly")
        material.grid(row=0, column=1, sticky="ew", padx=4, pady=4)
        material.bind("<<ComboboxSelected>>", self._on_material_changed)

        aluminum = ttk.LabelFrame(tab, text="Aluminum Plate", padding=6)
        aluminum.grid(row=1, column=0, columnspan=2, sticky="ew", padx=4, pady=4)
        for col in range(4):
            aluminum.columnconfigure(col, weight=1)
        self.thickness_var = self._field(aluminum, "Thickness mm", 4.0, 0, 0)
        self.young_var = self._field(aluminum, "E GPa", 72.4, 0, 2)
        self.poisson_var = self._field(aluminum, "Poisson", 0.33, 1, 0)
        self.al_density_var = self._field(aluminum, "Density", 2780, 1, 2)
        self.al_damping_var = self._field(aluminum, "Damping", 0, 2, 0)
        self.al_elements_var = self._field(aluminum, "Elements", 20, 2, 2)

        c_frame = ttk.LabelFrame(tab, text="C matrix GPa", padding=6)
        c_frame.grid(row=2, column=0, columnspan=2, sticky="ew", padx=4, pady=4)
        self.stiffness_table = EditableMatrix(c_frame, [f"C{i}" for i in range(1, 7)], 6, [str(i) for i in range(1, 7)], width=9)
        self.stiffness_table.pack(fill=tk.X)
        ttk.Button(c_frame, text="Laminate defaults", command=self._reset_laminate_defaults).pack(anchor="e", pady=(5, 0))

        layer = ttk.LabelFrame(tab, text="Layer props", padding=6)
        layer.grid(row=3, column=0, columnspan=2, sticky="ew", padx=4, pady=4)
        self.lam_density_var = self._field(layer, "Density", 1685.8, 0, 0)
        self.lam_damping_var = self._field(layer, "Damping", 0, 1, 0)
        self.lam_elements_var = self._field(layer, "ele/layer", 2, 2, 0)

        builder = ttk.LabelFrame(tab, text="Laminate stack builder", padding=6)
        builder.grid(row=4, column=0, columnspan=2, sticky="ew", padx=4, pady=4)
        builder.columnconfigure(1, weight=1)
        self.symmetric_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(builder, text="Symmetric laminate preset", variable=self.symmetric_var, command=self._on_stack_builder_changed).grid(row=0, column=0, columnspan=4, sticky="w")
        ttk.Label(builder, text="Preset", anchor="e").grid(row=1, column=0, sticky="e", padx=4, pady=3)
        self.preset_var = tk.StringVar(value="All 0 deg")
        preset = ttk.Combobox(builder, textvariable=self.preset_var, values=list(self.PRESET_LABELS), state="readonly")
        preset.grid(row=1, column=1, columnspan=3, sticky="ew", padx=4, pady=3)
        preset.bind("<<ComboboxSelected>>", self._on_stack_builder_changed)
        self.sym_layers_var = self._field(builder, "Total layers", 10, 2, 0)
        self.sym_ply_var = self._field(builder, "Ply mm", 0.2, 2, 2)
        self.sym_elem_var = self._field(builder, "Elements/layer", 2, 3, 0)
        ttk.Button(builder, text="Build stack", command=lambda: self._apply_symmetric_stack(True)).grid(row=3, column=2, columnspan=2, sticky="ew", padx=4, pady=3)
        self.builder_summary_var = tk.StringVar(value="")
        ttk.Label(builder, textvariable=self.builder_summary_var, wraplength=390, foreground="#385166").grid(row=4, column=0, columnspan=4, sticky="ew", pady=(4, 0))

        ttk.Label(tab, text="Stack command").grid(row=5, column=0, sticky="ne", padx=4, pady=4)
        self.stack_text = tk.Text(tab, height=4, width=40)
        self.stack_text.grid(row=5, column=1, sticky="ew", padx=4, pady=4)
        self.stack_text.bind("<<Modified>>", self._on_stack_text_modified)

        buttons = ttk.Frame(tab)
        buttons.grid(row=6, column=0, columnspan=2, sticky="ew", padx=4, pady=4)
        for idx, (text, command) in enumerate(
            [
                ("Apply command", self._apply_stack_command),
                ("Use table", self._use_stack_table),
                ("Add row", self._add_stack_row),
                ("Delete row", self._delete_stack_row),
            ]
        ):
            buttons.columnconfigure(idx, weight=1)
            ttk.Button(buttons, text=text, command=command).grid(row=0, column=idx, sticky="ew", padx=2)

        stack_frame = ttk.LabelFrame(tab, text="Stack table", padding=6)
        stack_frame.grid(row=7, column=0, columnspan=2, sticky="ew", padx=4, pady=4)
        self.stack_table = EditableMatrix(stack_frame, ["thickness_mm", "angle_deg", "elements"], 1, None, width=12)
        self.stack_table.pack(fill=tk.X)

    def _create_frequency_tab(self) -> None:
        frame = ScrollableFrame(self.notebook)
        self.notebook.add(frame, text="Frequency / Direction")
        tab = frame.content
        tab.columnconfigure(1, weight=1)
        self.freq_step_var = self._field(tab, "Frequency step kHz", 1, 0, 0)
        self.freq_end_var = self._field(tab, "End frequency kHz", 1000, 1, 0)
        self.current_freq_var = self._field(tab, "Current frequency kHz", 100, 2, 0)
        ttk.Label(tab, text="Solve mode", anchor="e").grid(row=3, column=0, sticky="e", padx=4, pady=4)
        self.direction_mode_var = tk.StringVar(value="single")
        ttk.Combobox(tab, textvariable=self.direction_mode_var, values=["single", "multi"], state="readonly").grid(row=3, column=1, sticky="ew", padx=4, pady=4)
        self.display_direction_var = self._field(tab, "Display direction deg", 0, 4, 0)
        ttk.Label(tab, text="Scan directions deg", anchor="e").grid(row=5, column=0, sticky="e", padx=4, pady=4)
        self.scan_directions_var = tk.StringVar(value="0:10:90")
        ttk.Entry(tab, textvariable=self.scan_directions_var).grid(row=5, column=1, sticky="ew", padx=4, pady=4)
        self.polar_freq_var = self._field(tab, "Polar frequency kHz", 200, 6, 0)
        ttk.Label(tab, text="Polar symmetry", anchor="e").grid(row=7, column=0, sticky="e", padx=4, pady=4)
        self.polar_symmetry_var = tk.StringVar(value="periodic")
        polar = ttk.Combobox(tab, textvariable=self.polar_symmetry_var, values=["periodic", "central", "quadrant"], state="readonly")
        polar.grid(row=7, column=1, sticky="ew", padx=4, pady=4)
        polar.bind("<<ComboboxSelected>>", self._on_polar_symmetry_changed)
        self.polar_abs_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(tab, text="Use absolute group velocity in polar plots", variable=self.polar_abs_var).grid(row=8, column=0, columnspan=2, sticky="w", padx=4, pady=5)
        hint = "Multi solves every scan angle. periodic: 0:10:350. central: 0:10:180. quadrant: 0:10:90."
        ttk.Label(tab, text=hint, wraplength=410, foreground="#385166").grid(row=9, column=0, columnspan=2, sticky="ew", padx=4, pady=8)

    def _create_solver_tab(self) -> None:
        frame = ScrollableFrame(self.notebook)
        self.notebook.add(frame, text="Solver / Display")
        tab = frame.content
        tab.columnconfigure(1, weight=1)
        ttk.Label(tab, text="Solver", font=("", 10, "bold"), foreground="#18384c").grid(row=0, column=0, columnspan=2, sticky="w", pady=(2, 6))
        self.min_wave_var = self._field(tab, "Min real wavenumber", 1.0, 1, 0)
        self.angle_threshold_var = self._field(tab, "Angle threshold deg", 2.0, 2, 0)
        self.match_tolerance_var = self._field(tab, "Match tolerance", 180.0, 3, 0)
        self.direction_workers_var = self._field(tab, "Direction workers", 1.0, 4, 0)
        self.solve_button = ttk.Button(tab, text="Run SAFE", command=self._run_solve)
        self.solve_button.grid(row=5, column=0, columnspan=2, sticky="ew", padx=4, pady=8)
        ttk.Label(tab, text="Display / Export", font=("", 10, "bold"), foreground="#18384c").grid(row=6, column=0, columnspan=2, sticky="w", pady=(8, 6))

        self.plot_type_var = self._combo(tab, "Main plot", list(self.PLOT_TYPES), 7, self._refresh_plots)
        self.shape_type_var = self._combo(tab, "Mode shape", list(self.SHAPE_TYPES), 8, self._refresh_plots)
        self.directivity_var = self._combo(tab, "Directivity", list(self.DIRECTIVITY_TYPES), 9, self._refresh_plots)
        self.show_sh_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(tab, text="Show SH modes", variable=self.show_sh_var, command=self._refresh_plots).grid(row=10, column=0, columnspan=2, sticky="w", padx=4, pady=4)
        ttk.Label(tab, text="Direction", anchor="e").grid(row=11, column=0, sticky="e", padx=4, pady=4)
        self.direction_selector_var = tk.StringVar(value="0 deg")
        self.direction_selector = ttk.Combobox(tab, textvariable=self.direction_selector_var, values=["0 deg"], state="readonly")
        self.direction_selector.grid(row=11, column=1, sticky="ew", padx=4, pady=4)
        self.direction_selector.bind("<<ComboboxSelected>>", self._on_direction_changed)
        ttk.Label(tab, text="Mode id", anchor="e").grid(row=12, column=0, sticky="e", padx=4, pady=4)
        self.mode_var = tk.IntVar(value=1)
        self.mode_spin = ttk.Spinbox(tab, from_=1, to=1, textvariable=self.mode_var, command=self._refresh_plots, width=8)
        self.mode_spin.grid(row=12, column=1, sticky="ew", padx=4, pady=4)
        self.mode_spin.bind("<Return>", lambda _event: self._refresh_plots())
        ttk.Label(tab, text="Mode class", anchor="e").grid(row=13, column=0, sticky="e", padx=4, pady=4)
        self.mode_class_var = tk.StringVar(value="-")
        ttk.Label(tab, textvariable=self.mode_class_var, font=("", 10, "bold"), foreground="#18384c").grid(row=13, column=1, sticky="w", padx=4, pady=4)
        ttk.Label(tab, text="Frequency", anchor="e").grid(row=14, column=0, sticky="e", padx=4, pady=4)
        self.frequency_slider_var = tk.DoubleVar(value=100.0)
        self.frequency_slider = ttk.Scale(tab, variable=self.frequency_slider_var, from_=1.0, to=1000.0, command=self._on_frequency_slider)
        self.frequency_slider.grid(row=14, column=1, sticky="ew", padx=4, pady=4)
        self.assign_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(tab, text="Assign result to Python session after solve", variable=self.assign_var).grid(row=15, column=0, columnspan=2, sticky="w", padx=4, pady=6)
        ttk.Button(tab, text="Save MAT", command=self._save_mat).grid(row=16, column=0, sticky="ew", padx=4, pady=4)
        ttk.Button(tab, text="Save CSV", command=self._save_csv).grid(row=16, column=1, sticky="ew", padx=4, pady=4)
        ttk.Button(tab, text="Save PNG", command=self._save_png).grid(row=17, column=0, sticky="ew", padx=4, pady=4)
        ttk.Button(tab, text="Assign now", command=self._assign_now).grid(row=17, column=1, sticky="ew", padx=4, pady=4)

    def _field(self, parent, label: str, value: float, row: int, column: int) -> tk.StringVar:
        ttk.Label(parent, text=label, anchor="e").grid(row=row, column=column, sticky="e", padx=4, pady=3)
        var = tk.StringVar(value=f"{float(value):.12g}")
        ttk.Entry(parent, textvariable=var).grid(row=row, column=column + 1, sticky="ew", padx=4, pady=3)
        parent.columnconfigure(column + 1, weight=1)
        return var

    def _combo(self, parent, label: str, values: list[str], row: int, callback) -> tk.StringVar:
        ttk.Label(parent, text=label, anchor="e").grid(row=row, column=0, sticky="e", padx=4, pady=4)
        var = tk.StringVar(value=values[0])
        combo = ttk.Combobox(parent, textvariable=var, values=values, state="readonly")
        combo.grid(row=row, column=1, sticky="ew", padx=4, pady=4)
        combo.bind("<<ComboboxSelected>>", lambda _event: callback())
        return var

    def load_config_to_controls(self, config: dict) -> None:
        self.config = config
        self.material_var.set(self.MATERIAL_NAMES[config["materialType"]])
        self.freq_step_var.set(f"{config['frequency']['stepKHz']:.12g}")
        self.freq_end_var.set(f"{config['frequency']['endKHz']:.12g}")
        self.current_freq_var.set(f"{config['frequency']['currentKHz']:.12g}")
        self.direction_mode_var.set(config["direction"]["mode"])
        self.display_direction_var.set(f"{config['direction']['displayDeg']:.12g}")
        self.scan_directions_var.set(vector_to_expr(config["direction"]["scanDeg"]))
        self.polar_freq_var.set(f"{config['direction']['polarFrequencyKHz']:.12g}")
        self.polar_symmetry_var.set(config["direction"]["polarSymmetry"])
        self.polar_abs_var.set(bool(config["direction"]["polarGroupVelocityUseAbsolute"]))
        self.min_wave_var.set(f"{config['solver']['minRealWavenumber']:.12g}")
        self.angle_threshold_var.set(f"{config['solver']['angleThresholdDeg']:.12g}")
        self.match_tolerance_var.set(f"{config['solver']['matchTolerance']:.12g}")
        self.direction_workers_var.set(f"{config['solver'].get('directionWorkers', 1):.12g}")
        self.show_sh_var.set(bool(config.get("display", {}).get("showSHModes", True)))
        self.thickness_var.set(f"{config['aluminum']['thicknessMm']:.12g}")
        self.young_var.set(f"{config['aluminum']['youngsModulusGPa']:.12g}")
        self.poisson_var.set(f"{config['aluminum']['poissonRatio']:.12g}")
        self.al_density_var.set(f"{config['aluminum']['density']:.12g}")
        self.al_damping_var.set(f"{config['aluminum']['dampingRatio']:.12g}")
        self.al_elements_var.set(f"{config['aluminum']['numelem']:.12g}")
        self.stiffness_table.set_data(config["laminate"]["stiffnessGPa"])
        self.lam_density_var.set(f"{config['laminate']['density']:.12g}")
        self.lam_damping_var.set(f"{config['laminate']['dampingRatio']:.12g}")
        self.lam_elements_var.set(f"{config['laminate']['defaultElementsPerLayer']:.12g}")
        self._set_stack_controls(config["laminate"]["stack"])
        self._sync_stack_builder_from_stack(config["laminate"]["stack"])
        self.frequency_slider.configure(from_=config["frequency"]["stepKHz"], to=config["frequency"]["endKHz"])
        self.frequency_slider_var.set(config["frequency"]["currentKHz"])
        self.plot_type_var.set("Phase velocity")
        self.shape_type_var.set("Displacement")
        self.directivity_var.set("Phase velocity")

    def gather_config(self) -> dict:
        material_type = self.MATERIAL_LABELS[self.material_var.get()]
        config = default_config(material_type)
        config["frequency"]["stepKHz"] = self._float(self.freq_step_var)
        config["frequency"]["endKHz"] = self._float(self.freq_end_var)
        config["frequency"]["currentKHz"] = self._float(self.current_freq_var)
        config["direction"]["mode"] = self.direction_mode_var.get()
        config["direction"]["displayDeg"] = self._float(self.display_direction_var)
        config["direction"]["scanDeg"] = parse_vector_expression(self.scan_directions_var.get())
        config["direction"]["polarFrequencyKHz"] = self._float(self.polar_freq_var)
        config["direction"]["polarSymmetry"] = self.polar_symmetry_var.get()
        config["direction"]["polarGroupVelocityUseAbsolute"] = bool(self.polar_abs_var.get())
        config["solver"]["minRealWavenumber"] = self._float(self.min_wave_var)
        config["solver"]["angleThresholdDeg"] = self._float(self.angle_threshold_var)
        config["solver"]["matchTolerance"] = self._float(self.match_tolerance_var)
        config["solver"]["directionWorkers"] = int(round(self._float(self.direction_workers_var)))
        config["display"]["showSHModes"] = bool(self.show_sh_var.get())
        config["aluminum"]["thicknessMm"] = self._float(self.thickness_var)
        config["aluminum"]["youngsModulusGPa"] = self._float(self.young_var)
        config["aluminum"]["poissonRatio"] = self._float(self.poisson_var)
        config["aluminum"]["density"] = self._float(self.al_density_var)
        config["aluminum"]["dampingRatio"] = self._float(self.al_damping_var)
        config["aluminum"]["numelem"] = int(round(self._float(self.al_elements_var)))
        if self.stack_command_dirty:
            stack = parse_laminate_stack(self.stack_text.get("1.0", tk.END))
            self._set_stack_controls(stack)
            self.stack_command_dirty = False
        else:
            stack = self._remove_empty_rows(self.stack_table.get_data())
        config["laminate"]["stiffnessGPa"] = self.stiffness_table.get_data()
        config["laminate"]["density"] = self._float(self.lam_density_var)
        config["laminate"]["dampingRatio"] = self._float(self.lam_damping_var)
        config["laminate"]["defaultElementsPerLayer"] = int(round(self._float(self.lam_elements_var)))
        config["laminate"]["stack"] = stack
        return config

    def _float(self, var: tk.StringVar) -> float:
        return float(var.get())

    def _on_material_changed(self, _event=None) -> None:
        defaults = default_config(self.MATERIAL_LABELS[self.material_var.get()])
        self.load_config_to_controls(defaults)
        self.set_status(f"Material set to {defaults['materialType']}.")

    def _on_polar_symmetry_changed(self, _event=None) -> None:
        current = self.scan_directions_var.get().strip()
        if current in {"0:10:90", "0:10:180", "0:10:350"}:
            self.scan_directions_var.set({"quadrant": "0:10:90", "central": "0:10:180"}.get(self.polar_symmetry_var.get(), "0:10:350"))
        self.set_status(f"Polar symmetry set to {self.polar_symmetry_var.get()}.")

    def _reset_laminate_defaults(self) -> None:
        defaults = default_config("laminate")
        self.stiffness_table.set_data(defaults["laminate"]["stiffnessGPa"])
        self.lam_density_var.set(f"{defaults['laminate']['density']:.12g}")
        self.lam_damping_var.set(f"{defaults['laminate']['dampingRatio']:.12g}")
        self.lam_elements_var.set(f"{defaults['laminate']['defaultElementsPerLayer']:.12g}")
        self._set_stack_controls(defaults["laminate"]["stack"])
        self._sync_stack_builder_from_stack(defaults["laminate"]["stack"])
        self.set_status("Laminate defaults restored.")

    def _on_stack_builder_changed(self, _event=None) -> None:
        if self.symmetric_var.get():
            self._apply_symmetric_stack(False)
        else:
            self._update_stack_summary()
            self.set_status("Manual stack editing enabled for asymmetric/custom stacks.")

    def _apply_symmetric_stack(self, show_alert: bool) -> None:
        try:
            stack = build_symmetric_stack(
                self.PRESET_LABELS[self.preset_var.get()],
                int(round(self._float(self.sym_layers_var))),
                self._float(self.sym_ply_var),
                int(round(self._float(self.sym_elem_var))),
            )
            self.symmetric_var.set(True)
            self.lam_elements_var.set(f"{int(round(self._float(self.sym_elem_var)))}")
            self._set_stack_controls(stack)
            self.stack_command_dirty = False
            self._update_stack_summary(stack)
            self.set_status(f"Built {stack.shape[0]}-layer symmetric laminate stack.")
        except Exception as exc:
            if show_alert:
                messagebox.showerror("Laminate stack builder error", str(exc), parent=self.root)
            self.set_status(str(exc))

    def _on_stack_text_modified(self, _event=None) -> None:
        if self.stack_text.edit_modified():
            self.symmetric_var.set(False)
            self.stack_command_dirty = True
            self.stack_text.edit_modified(False)
            self._update_stack_summary()

    def _apply_stack_command(self) -> None:
        try:
            stack = parse_laminate_stack(self.stack_text.get("1.0", tk.END))
            self.symmetric_var.set(False)
            self._set_stack_controls(stack)
            self.stack_command_dirty = False
            self.set_status(f"Parsed {stack.shape[0]} laminate layers.")
        except Exception as exc:
            messagebox.showerror("Stack command error", str(exc), parent=self.root)
            self.set_status("Stack command failed.")

    def _use_stack_table(self) -> None:
        try:
            stack = self._remove_empty_rows(self.stack_table.get_data())
            parse_laminate_stack(stack_to_text(stack))
            self.symmetric_var.set(False)
            self._set_stack_controls(stack)
            self.stack_command_dirty = False
            self.set_status("Stack command updated from table.")
        except Exception as exc:
            messagebox.showerror("Stack table error", str(exc), parent=self.root)

    def _add_stack_row(self) -> None:
        try:
            data = self._current_stack_for_manual_edit()
            if data.size == 0:
                template = np.array([[0.15, 0.0, round(self._float(self.lam_elements_var))]])
                data = template
            else:
                template = data[0:1, :]
                data = np.vstack([data, template])
            self.symmetric_var.set(False)
            self._set_stack_controls(data)
            self.stack_command_dirty = False
            self.set_status("Added row from first stack row: " + " ".join(f"{v:.12g}" for v in template.reshape(-1)) + ".")
        except Exception as exc:
            messagebox.showerror("Add stack row error", str(exc), parent=self.root)
            self.set_status("Add row failed.")

    def _delete_stack_row(self) -> None:
        try:
            data = self._current_stack_for_manual_edit()
            if data.shape[0] > 1:
                data = data[:-1, :]
            self.symmetric_var.set(False)
            self._set_stack_controls(data)
            self.stack_command_dirty = False
            self.set_status("Deleted the last stack row.")
        except Exception as exc:
            messagebox.showerror("Delete stack row error", str(exc), parent=self.root)
            self.set_status("Delete row failed.")

    def _current_stack_for_manual_edit(self) -> np.ndarray:
        if self.stack_command_dirty:
            data = parse_laminate_stack(self.stack_text.get("1.0", tk.END))
        else:
            data = self._remove_empty_rows(self.stack_table.get_data())
        return ensure_stack_has_elements(data, int(round(self._float(self.lam_elements_var))))

    def _remove_empty_rows(self, data: np.ndarray) -> np.ndarray:
        data = np.asarray(data, dtype=float)
        data = data[~np.all(np.isnan(data), axis=1), :]
        if data.size == 0:
            raise ValueError("The laminate stack table is empty.")
        return data

    def _set_stack_controls(self, stack: np.ndarray) -> None:
        stack = np.asarray(stack, dtype=float)
        table_stack = ensure_stack_has_elements(stack, int(round(float(self.lam_elements_var.get()))))
        self.stack_table.set_data(table_stack)
        self.stack_text.delete("1.0", tk.END)
        self.stack_text.insert("1.0", stack_to_text(stack))
        self.stack_text.edit_modified(False)
        self._update_stack_summary(table_stack)

    def _sync_stack_builder_from_stack(self, stack: np.ndarray) -> None:
        stack3 = ensure_stack_has_elements(stack, int(round(float(self.lam_elements_var.get()))))
        if stack3.size:
            self.sym_layers_var.set(str(stack3.shape[0]))
            self.sym_ply_var.set(f"{stack3[0, 0]:.12g}")
            self.sym_elem_var.set(f"{int(round(stack3[0, 2]))}")
        self.symmetric_var.set(False)
        self._update_stack_summary(stack3)

    def _update_stack_summary(self, stack: np.ndarray | None = None) -> None:
        try:
            if stack is None:
                stack = parse_laminate_stack(self.stack_text.get("1.0", tk.END)) if self.stack_command_dirty else self._remove_empty_rows(self.stack_table.get_data())
            stack3 = ensure_stack_has_elements(stack, int(round(float(self.lam_elements_var.get()))))
            symmetry = "symmetric" if stack_is_symmetric(stack3) else "custom/asymmetric"
            mode = "Preset mode" if self.symmetric_var.get() else "Manual mode"
            row_text = " ".join(f"{value:.12g}" for value in stack3[0, :])
            self.builder_summary_var.set(f"{mode}: {stack3.shape[0]} layers, total {np.sum(stack3[:, 0]):.6g} mm, {symmetry}. Add row copies first row [{row_text}].")
        except Exception:
            self.builder_summary_var.set("Manual mode: edit the command or table for asymmetric stacks.")

    def _run_solve(self) -> None:
        try:
            config = self.gather_config()
        except Exception as exc:
            messagebox.showerror("Configuration error", str(exc), parent=self.root)
            self.set_status("Configuration failed.")
            return
        self.config = config
        self.solve_button.configure(state=tk.DISABLED)
        self.progress["value"] = 0.0
        self.set_status("Solving SAFE eigenvalue problem...")

        def worker():
            try:
                result = safe_run(config, lambda frac, msg: self.solve_queue.put(("progress", frac, msg)))
                self.solve_queue.put(("done", result))
            except Exception as exc:
                self.solve_queue.put(("error", exc))

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(100, self._poll_solve_queue)

    def _poll_solve_queue(self) -> None:
        keep_polling = True
        while True:
            try:
                item = self.solve_queue.get_nowait()
            except queue.Empty:
                break
            kind = item[0]
            if kind == "progress":
                _, frac, msg = item
                self.progress["value"] = frac
                self.set_status(msg)
            elif kind == "done":
                self.result = item[1]
                self.current_direction_deg = float(self.result["display_direction_deg"])
                self._update_after_solve()
                if self.assign_var.get():
                    self._assign_to_session()
                self.solve_button.configure(state=tk.NORMAL)
                self.progress["value"] = 1.0
                self.set_status("Solve complete.")
                keep_polling = False
            elif kind == "error":
                self.solve_button.configure(state=tk.NORMAL)
                messagebox.showerror("SAFE solve error", str(item[1]), parent=self.root)
                self.set_status("Solve failed.")
                keep_polling = False
        if keep_polling:
            self.root.after(100, self._poll_solve_queue)

    def _update_after_solve(self) -> None:
        result = self.result
        if result is None:
            return
        directions = np.asarray(result["direction_scan_deg"], dtype=float).reshape(-1)
        labels = [f"{value:.6g} deg" for value in directions]
        self.direction_selector.configure(values=labels)
        idx = int(np.argmin(np.abs(directions - result["display_direction_deg"])))
        self.direction_selector_var.set(labels[idx])
        freq = np.asarray(result["frequency_vector_hz"], dtype=float) / 1e3
        self.frequency_slider.configure(from_=float(np.min(freq)), to=float(np.max(freq)))
        self.frequency_slider_var.set(float(np.clip(self._float(self.current_freq_var), np.min(freq), np.max(freq))))
        mode_count = self._display_result()["wave_number_rad_per_m"].shape[1]
        self.mode_spin.configure(from_=1, to=max(1, mode_count))
        self.mode_var.set(min(max(1, self.mode_var.get()), max(1, mode_count)))
        self._refresh_plots()

    def _display_result(self) -> dict:
        if self.result is None:
            raise ValueError("No result.")
        directional = self.result.get("directional_results", [])
        if len(directional) > 1:
            directions = np.asarray(self.result["direction_scan_deg"], dtype=float)
            idx = int(np.argmin(np.abs(directions - self.current_direction_deg)))
            return directional[idx]
        return self.result

    def _visible_mode_indices(self, display: dict) -> list[int]:
        wave = np.asarray(display["wave_number_rad_per_m"])
        mode_count = wave.shape[1]
        if bool(self.show_sh_var.get()):
            return list(range(mode_count))
        families = np.asarray(display.get("mode_families", np.full(mode_count, "", dtype=object)), dtype=object)
        return [idx for idx in range(mode_count) if idx >= families.size or str(families[idx]).upper() != "SH"]

    def _on_direction_changed(self, _event=None) -> None:
        text = self.direction_selector_var.get().split()[0]
        try:
            self.current_direction_deg = float(text)
        except ValueError:
            self.current_direction_deg = 0.0
        self._refresh_plots()

    def _on_frequency_slider(self, value) -> None:
        self.current_freq_var.set(f"{float(value):.6g}")
        self._refresh_plots()

    def _nearest_frequency_index(self, display: dict, mode_id: int | None = None, require_mode_valid: bool = False) -> int:
        freq = np.asarray(display["frequency_vector_hz"], dtype=float) / 1e3
        if mode_id is not None and require_mode_valid:
            wave = np.asarray(display["wave_number_rad_per_m"])
            mode_idx = min(max(0, mode_id - 1), wave.shape[1] - 1)
            valid = np.isfinite(wave[:, mode_idx])
            if np.any(valid):
                candidate = np.where(valid)[0]
                local = int(np.argmin(np.abs(freq[candidate] - self.frequency_slider_var.get())))
                return int(candidate[local])
        return int(np.argmin(np.abs(freq - self.frequency_slider_var.get())))

    def _refresh_plots(self) -> None:
        if self.result is None:
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            ax.text(0.5, 0.5, "Run SAFE to show dispersion results", ha="center", va="center")
            ax.set_axis_off()
            self.canvas.draw_idle()
            return
        self.figure.clear()
        self.main_axes = self.figure.add_subplot(2, 2, (1, 2))
        self.mode_axes = self.figure.add_subplot(2, 2, 3)
        self.polar_axes = self.figure.add_subplot(2, 2, 4, projection="polar")
        display = self._display_result()
        self._plot_main(display)
        self._refresh_mode_class_label(display)
        self._plot_mode_shape(display)
        self._plot_polar()
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def _plot_main(self, display: dict) -> None:
        ax = self.main_axes
        self.line_modes.clear()
        plot_type = self.PLOT_TYPES.get(self.plot_type_var.get(), "phase")
        freq_khz = np.asarray(display["frequency_hz_matrix"], dtype=float) / 1e3
        wave = np.asarray(display["wave_number_rad_per_m"])
        mode_count = wave.shape[1]
        visible_modes = self._visible_mode_indices(display)
        selected_mode = min(max(1, self.mode_var.get()), max(1, mode_count))
        freq_id = self._nearest_frequency_index(display)
        if plot_type == "phase":
            y_data = np.real(display["phase_velocity_m_per_s"]) / 1e3
            y_label = "Phase velocity (km/s)"
            title = "Phase Velocity"
            y_limits = (0.0, 12.0)
        elif plot_type == "group":
            y_data = np.real(display["group_velocity_m_per_s"]) / 1e3
            y_label = "Group velocity (km/s)"
            title = "Group Velocity"
            y_limits = (-2.0, 7.0)
        elif plot_type == "wave":
            y_data = np.real(wave)
            y_label = "Wave number (rad/m)"
            title = "Wave Number"
            y_limits = (0.0, 1200.0)
        else:
            plot_type = "phase"
            y_data = np.real(display["phase_velocity_m_per_s"]) / 1e3
            y_label = "Phase velocity (km/s)"
            title = "Phase Velocity"
            y_limits = (0.0, 12.0)
        for mode in visible_modes:
            (line,) = ax.plot(freq_khz[:, mode], y_data[:, mode], linewidth=1.4, picker=5, label=f"Mode {mode + 1}")
            self.line_modes[line] = mode + 1
        if selected_mode - 1 in visible_modes and selected_mode <= mode_count and freq_id < y_data.shape[0] and np.isfinite(y_data[freq_id, selected_mode - 1]):
            ax.plot(freq_khz[freq_id, selected_mode - 1], y_data[freq_id, selected_mode - 1], "ro", markersize=5)
        ax.set_xlabel("Frequency (kHz)")
        ax.set_ylabel(y_label)
        ax.set_title(f"{title} at {display['direction_deg']:.6g} deg")
        ax.grid(True, alpha=0.3)
        x_values = np.asarray(display["frequency_vector_hz"], dtype=float) / 1e3
        if x_values.size and np.all(np.isfinite(x_values)):
            ax.set_xlim(0.0, float(np.max(x_values)))
            ax.margins(x=0)
        ax.set_ylim(*y_limits)

    def _on_curve_picked(self, event) -> None:
        line = event.artist
        if line not in self.line_modes or event.ind is None or len(event.ind) == 0:
            return
        mode = self.line_modes[line]
        x_data = np.asarray(line.get_xdata())
        y_data = np.asarray(line.get_ydata())
        finite = np.isfinite(x_data) & np.isfinite(y_data)
        if not np.any(finite):
            return
        if event.mouseevent is not None and event.mouseevent.xdata is not None and event.mouseevent.ydata is not None:
            x_span = np.nanmax(x_data[finite]) - np.nanmin(x_data[finite])
            y_span = np.nanmax(y_data[finite]) - np.nanmin(y_data[finite])
            x_scale = x_span if np.isfinite(x_span) and x_span > 0 else 1.0
            y_scale = y_span if np.isfinite(y_span) and y_span > 0 else 1.0
            distance = ((x_data - event.mouseevent.xdata) / x_scale) ** 2 + ((y_data - event.mouseevent.ydata) / y_scale) ** 2
            distance[~finite] = np.inf
            idx = int(np.argmin(distance))
        else:
            finite_indices = np.asarray(event.ind, dtype=int)
            finite_indices = finite_indices[(finite_indices >= 0) & (finite_indices < x_data.size) & finite[finite_indices]]
            if finite_indices.size == 0:
                return
            idx = int(finite_indices[0])
        if idx < x_data.size and np.isfinite(x_data[idx]):
            self.mode_var.set(mode)
            self.frequency_slider_var.set(float(x_data[idx]))
            self.current_freq_var.set(f"{float(x_data[idx]):.6g}")
            self._refresh_plots()

    def _plot_mode_shape(self, display: dict) -> None:
        ax = self.mode_axes
        mode_id = min(max(1, self.mode_var.get()), max(1, display["wave_number_rad_per_m"].shape[1]))
        freq_id = self._nearest_frequency_index(display, mode_id, require_mode_valid=True) + 1
        try:
            quantity = self.SHAPE_TYPES.get(self.shape_type_var.get(), "displacement")
            data = postprocess_mode_shape(display, mode_id, freq_id, quantity)
            for col, label in enumerate(data["labels"]):
                ax.plot(data["values"][:, col], data["z_mm"], linewidth=1.6, label=label)
            ax.set_xlabel(data["unitLabel"])
            ax.set_ylabel("Thickness coordinate (mm)")
            ax.set_xlim(-1.0, 1.0)
            ax.legend(loc="best", fontsize=8)
            label = self._point_label(display, mode_id, freq_id)
            if label and label != "Unknown":
                ax.set_title(f"Mode {mode_id} ({label}), {data['frequency_khz']:.4g} kHz, {data['direction_deg']:.6g} deg")
            else:
                ax.set_title(f"Mode {mode_id}, {data['frequency_khz']:.4g} kHz, {data['direction_deg']:.6g} deg")
            ax.grid(True, alpha=0.3)
        except Exception as exc:
            ax.text(0.05, 0.5, str(exc), transform=ax.transAxes)
            ax.set_title("Mode Shape")

    def _refresh_mode_class_label(self, display: dict) -> None:
        mode_id = min(max(1, self.mode_var.get()), max(1, display["wave_number_rad_per_m"].shape[1]))
        freq_id = self._nearest_frequency_index(display, mode_id, require_mode_valid=True) + 1
        label = self._point_label(display, mode_id, freq_id) or "Unknown"
        freq_khz = self._frequency_khz_for_mode_point(display, mode_id, freq_id)
        if np.isfinite(freq_khz):
            label = f"{label}  current {freq_khz:.6g} kHz"
        rows = display.get("mode_classification", [])
        info = next((row for row in rows if row.get("mode_id") == mode_id), None)
        if info:
            conf = info.get("classification_confidence", np.nan)
            if np.isfinite(conf):
                label = f"{label}  conf {conf:.2f}"
        self.mode_class_var.set(label)

    def _frequency_khz_for_mode_point(self, display: dict, mode_id: int, freq_id: int) -> float:
        freq = display.get("frequency_hz_matrix")
        if freq is None:
            freq = display.get("frequency_vector_hz")
        if freq is None:
            return float(self.frequency_slider_var.get())
        arr = np.asarray(freq, dtype=float)
        row = max(0, min(freq_id - 1, arr.shape[0] - 1))
        if arr.ndim == 2:
            col = max(0, min(mode_id - 1, arr.shape[1] - 1))
            value = arr[row, col]
            if np.isfinite(value):
                return float(value / 1e3)
        elif arr.ndim == 1:
            value = arr[row]
            if np.isfinite(value):
                return float(value / 1e3)
        return float(self.frequency_slider_var.get())

    def _point_label(self, display: dict, mode_id: int, freq_id: int) -> str:
        labels = display.get("mode_point_labels")
        if labels is not None:
            labels = np.asarray(labels, dtype=object)
            if 0 <= freq_id - 1 < labels.shape[0] and 0 <= mode_id - 1 < labels.shape[1]:
                label = str(labels[freq_id - 1, mode_id - 1])
                if label:
                    return label
        mode_labels = display.get("mode_labels")
        if mode_labels is not None and 0 <= mode_id - 1 < len(mode_labels):
            return str(mode_labels[mode_id - 1])
        return ""

    def _plot_polar(self) -> None:
        ax = self.polar_axes
        if self.result is None or self.result.get("solve_mode") != "multi":
            ax.set_title("Run multi-direction solve")
            return
        try:
            p = build_polar_data(
                self.result["directional_results"],
                self.result["direction_scan_deg"],
                self.frequency_slider_var.get(),
                self.result.get("polar_mode_ids", []),
                bool(self.polar_abs_var.get()),
                self.polar_symmetry_var.get(),
            )
            selected_mode = self.mode_var.get()
            directivity = self.DIRECTIVITY_TYPES.get(self.directivity_var.get(), "phase")
            visible = set(idx + 1 for idx in self._visible_mode_indices(self._display_result()))
            mode_ids = np.asarray(p["mode_ids"], dtype=int)
            visible_cols = [col for col, mode_id in enumerate(mode_ids) if int(mode_id) in visible]
            for col in visible_cols:
                mode_id = int(mode_ids[col])
                linewidth = 2.2 if int(mode_id) == selected_mode else 1.2
                if directivity == "phase":
                    theta = np.deg2rad(p["full_angle_deg"])
                    radius = p["phase_velocity_km_per_s"][:, col]
                    title = f"Phase at {p['requested_frequency_khz']:.4g} kHz"
                elif directivity == "group":
                    theta = np.deg2rad(p["group_angle_deg"][:, col])
                    radius = p["group_velocity_km_per_s"][:, col]
                    title = f"Group at {p['requested_frequency_khz']:.4g} kHz"
                else:
                    theta = np.deg2rad(p["full_angle_deg"])
                    radius = p["slowness_s_per_km"][:, col]
                    title = f"Slowness at {p['requested_frequency_khz']:.4g} kHz"
                ax.plot(theta, radius, linewidth=linewidth)
            ax.set_title(title if visible_cols else f"No directivity data at {self.frequency_slider_var.get():.4g} kHz")
        except Exception as exc:
            ax.set_title("Directivity unavailable")
            self.set_status(str(exc))

    def _save_mat(self) -> None:
        if not self._ensure_result():
            return
        filename = filedialog.asksaveasfilename(parent=self.root, title="Save SAFE result", defaultextension=".mat", initialfile="safe_dispersion_result.mat", filetypes=[("MAT files", "*.mat")])
        if filename:
            save_mat(filename, self.result, self.config)
            self.set_status("MAT result saved.")

    def _save_csv(self) -> None:
        if not self._ensure_result():
            return
        filename = filedialog.asksaveasfilename(parent=self.root, title="Save solved curves", defaultextension=".csv", initialfile="safe_dispersion_curves.csv", filetypes=[("CSV files", "*.csv")])
        if filename:
            save_csv(filename, self.result)
            self.set_status("CSV curves saved.")

    def _save_png(self) -> None:
        if not self._ensure_result():
            return
        filename = filedialog.asksaveasfilename(parent=self.root, title="Save plot", defaultextension=".png", initialfile="safe_dispersion_plot.png", filetypes=[("PNG files", "*.png")])
        if filename:
            Path(filename).parent.mkdir(parents=True, exist_ok=True)
            self.figure.savefig(filename, dpi=200, bbox_inches="tight")
            self.set_status("PNG plot saved.")

    def _assign_now(self) -> None:
        if self._ensure_result():
            self._assign_to_session()
            self.set_status("Assigned result to Python session globals.")

    def _assign_to_session(self) -> None:
        global safe_dispersion_gui_result, safe_dispersion_gui_config
        self.assigned_result = self.result
        self.assigned_config = self.config
        safe_dispersion_gui_result = self.result
        safe_dispersion_gui_config = self.config

    def _ensure_result(self) -> bool:
        if self.result is None:
            messagebox.showwarning("No result", "Run SAFE before exporting.", parent=self.root)
            return False
        return True

    def set_status(self, message: str) -> None:
        self.status_var.set(str(message))
        self.root.update_idletasks()


def main() -> None:
    root = tk.Tk()
    SafeDispersionGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
