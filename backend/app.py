import csv
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

from backend.analysis.accident_detection import AccidentDetector
from backend.analysis.event_detection import EventDetector
from backend.analysis.group_detection import GroupDetector
from backend.analysis.illegal_parking import IllegalParkingDetector
from backend.analysis.motion_detection import MotionDetector
from backend.camera.stream import CameraStream
from backend.detection.yolo_detector import ObjectDetector
from backend.storage.database import GroupDatabase
from backend.summarization.segment_generator import SegmentGenerator

try:
    import winsound
except ImportError:
    winsound = None


COLORS = {
    "bg": "#070c14",
    "panel": "#0d1522",
    "panel_light": "#131e30",
    "panel_hover": "#1a2840",
    "panel_active": "#1e3252",
    "border": "#24344d",
    "border_strong": "#334b6e",
    "text": "#eef3f8",
    "text_soft": "#c2cedd",
    "muted": "#8396ad",
    "accent": "#3b82f6",
    "accent_hover": "#5596ff",
    "green": "#10b981",
    "green_bg": "#0d2a24",
    "red": "#ef4444",
    "red_bg": "#2e1217",
    "yellow": "#f59e0b",
    "yellow_bg": "#2d220e",
    "orange": "#fb923c",
    "cyan": "#06b6d4",
    "purple": "#c084fc",
    "magenta": "#e879f9",
}

EVENT_TAG_STYLES = {
    "accident": ("ACCIDENT", COLORS["red"]),
    "illegal_parking": ("PARKING", COLORS["orange"]),
    "unauthorized_entry": ("ZONE", COLORS["magenta"]),
    "group_forming": ("GROUP", COLORS["cyan"]),
    "motion": ("MOTION", COLORS["yellow"]),
    "info": ("INFO", COLORS["muted"]),
    "error": ("ERROR", COLORS["red"]),
}

VEHICLE_CLASSES = {"car", "motorcycle", "motorbike", "bus", "truck", "bicycle"}


class CCTVDesktopApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Vision CCTV Monitor")
        assets = Path(__file__).resolve().parent / "assets"
        self.icon_ico_path = assets / "cctv_icon.ico"
        if (assets / "cctv_icon.png").exists():
            icon_image = Image.open(assets / "cctv_icon.png").convert("RGBA")
            icon_image.thumbnail((256, 256), Image.Resampling.LANCZOS)
            self.icon_photo = ImageTk.PhotoImage(icon_image)
            self.root.iconphoto(True, self.icon_photo)
        if self.icon_ico_path.exists():
            try:
                self.root.iconbitmap(str(self.icon_ico_path))
            except tk.TclError:
                pass

        self.root.geometry("1460x900")
        self.root.minsize(1120, 680)
        self.root.configure(bg=COLORS["bg"])

        # Paths
        base_dir = Path(__file__).resolve().parent
        self.parking_zone_path = base_dir / "analysis" / "no_parking_zones.json"
        self.restricted_zone_path = base_dir / "analysis" / "restricted_zones_normalized.json"
        self.summary_settings_path = base_dir / "storage" / "summary_settings.json"
        self.group_database_path = base_dir / "storage" / "cctv_events.db"

        # Settings
        self.summary_settings, self.settings_load_error = self._load_summary_settings()

        # Source state
        self.source_value = 0
        self.source_label_text = "Webcam 0 (Default)"
        self.source_kind = "camera"  # "camera" | "file" | "rtsp"
        self.camera = CameraStream(
            source=self.source_value,
            loop_video=self.summary_settings.get("loop_video", True),
        )

        # Detectors
        self.detector = None
        self.ai_available = False
        self.motion_detector = MotionDetector()
        self.parking_detector = IllegalParkingDetector(
            dwell_seconds=self.summary_settings.get("parking_dwell_seconds", 15),
            movement_fraction=self.summary_settings.get("parking_movement_fraction", 0.03),
            stale_track_seconds=3.0,
            overlap_threshold=0.30,
        )
        self.group_detector = GroupDetector(
            min_group_size=self.summary_settings.get("group_min_size", 2),
        )
        self.event_detector = EventDetector(zone_cooldown=10.0)
        self.accident_detector = AccidentDetector(
            sensitivity=self.summary_settings.get("accident_sensitivity", 1.0),
        )

        # Feature toggles
        self.enabled_features = {
            "accidents": True,
            "unauthorized": True,
            "parking": True,
            "groups": True,
            "motion": True,
        }

        # Database
        self.group_database = None
        self.group_database_error = None
        self.summary_recorder = None

        # Zones
        self.no_parking_zones, self.zone_load_error = self._load_normalized_zones(
            self.parking_zone_path, "No Parking Zone"
        )
        self.restricted_zones, self.restricted_load_error = self._load_normalized_zones(
            self.restricted_zone_path, "Restricted Zone"
        )
        self.zone_mode = tk.StringVar(value="parking")  # "parking" | "restricted"
        self.zone_points = []
        self.drawing_zone = False
        self.zones_lock = threading.Lock()

        # Runtime state
        self.running = False
        self.paused = False
        self.closing = False
        self.stream_started_at = None
        self.photo = None
        self.motion_streak = 0
        self.motion_active = False
        self.frame_size = None
        self.displayed_frame_size = None
        self.displayed_frame_offset = (0, 0)
        self.latest_annotated_frame = None
        self.latest_frame_lock = threading.Lock()

        # Alert & Event log state
        self.active_tab = "Live"
        self.event_filter = "all"
        self.event_history = []  # list of (timestamp_str, category, message)
        self.session_counts = {
            "accident": 0,
            "illegal_parking": 0,
            "unauthorized_entry": 0,
            "group_forming": 0,
        }
        self._banner_clear_job = None
        self._last_beep_time = 0.0

        # Build UI
        self._configure_ttk_styles()
        self._build_layout()

        # Initialize DB
        try:
            self.group_database = GroupDatabase(db_path=str(self.group_database_path))
        except (OSError, sqlite3.Error) as exc:
            self.group_database_error = str(exc)
            self.root.after(
                300,
                lambda error=self.group_database_error: self._group_storage_failed(error),
            )

        self._refresh_zone_ui()
        self._refresh_detection_badges()
        self._refresh_kpi_cards()

        if self.zone_load_error:
            self.root.after(
                300,
                lambda error=self.zone_load_error: self._add_event(
                    f"Could not load no-parking zones: {error}", category="error"
                ),
            )
        if self.restricted_load_error:
            self.root.after(
                300,
                lambda error=self.restricted_load_error: self._add_event(
                    f"Could not load restricted zones: {error}", category="error"
                ),
            )
        if self.settings_load_error:
            self.root.after(
                300,
                lambda error=self.settings_load_error: self._add_event(
                    f"Could not load settings: {error}", category="error"
                ),
            )

        self.root.after(120, self._draw_placeholder)
        self.root.after(1000, self._tick_clock)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------
    # Styling & Config Loading
    # ------------------------------------------------------------------

    def _configure_ttk_styles(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "CCTV.Treeview",
            background=COLORS["panel_light"],
            foreground=COLORS["text"],
            fieldbackground=COLORS["panel_light"],
            borderwidth=0,
            rowheight=28,
            font=("Segoe UI", 9),
        )
        style.configure(
            "CCTV.Treeview.Heading",
            background=COLORS["panel_hover"],
            foreground=COLORS["text_soft"],
            relief="flat",
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "CCTV.Treeview",
            background=[("selected", COLORS["panel_active"])],
            foreground=[("selected", COLORS["text"])],
        )

    def _load_normalized_zones(self, path, default_prefix):
        if not path.exists():
            return [], None

        try:
            with path.open("r", encoding="utf-8") as zone_file:
                zones = json.load(zone_file)
            if not isinstance(zones, list):
                raise ValueError("zone data must be a list")

            validated = []
            for index, zone in enumerate(zones, start=1):
                points = zone.get("points") if isinstance(zone, dict) else None
                if not isinstance(points, list) or len(points) < 3:
                    raise ValueError(f"zone {index} must have at least 3 points")

                normalized_points = []
                for point in points:
                    if not isinstance(point, (list, tuple)) or len(point) != 2:
                        raise ValueError(f"zone {index} has an invalid point")
                    x, y = float(point[0]), float(point[1])
                    if not 0 <= x <= 1 or not 0 <= y <= 1:
                        raise ValueError(f"zone {index} coordinates must be between 0 and 1")
                    normalized_points.append((x, y))

                validated.append({
                    "name": str(zone.get("name") or f"{default_prefix} {index}"),
                    "points": normalized_points,
                })
            return validated, None
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
            return [], str(exc)

    def _load_summary_settings(self):
        settings = {
            "interval_hours": 1,
            "daily_merge_enabled": True,
            "output_directory": str(Path.home() / "Videos" / "CCTV Summaries"),
            "parking_dwell_seconds": 15,
            "parking_movement_fraction": 0.03,
            "group_min_size": 2,
            "accident_sensitivity": 1.0,
            "detect_animals": True,
            "sound_alerts": True,
            "loop_video": True,
        }
        if not self.summary_settings_path.exists():
            return settings, None

        try:
            with self.summary_settings_path.open("r", encoding="utf-8") as settings_file:
                saved = json.load(settings_file)
            if not isinstance(saved, dict):
                raise ValueError("settings data must be an object")

            interval_hours = saved.get("interval_hours", 1)
            daily_merge_enabled = saved.get("daily_merge_enabled", True)
            output_directory = saved.get("output_directory", settings["output_directory"])
            if (
                not isinstance(interval_hours, int)
                or isinstance(interval_hours, bool)
                or not 1 <= interval_hours <= 24
            ):
                raise ValueError("summary interval must be between 1 and 24 hours")
            if not isinstance(daily_merge_enabled, bool):
                raise ValueError("daily_merge_enabled must be true or false")
            if not isinstance(output_directory, str) or not output_directory.strip():
                raise ValueError("summary output folder cannot be empty")

            settings["interval_hours"] = interval_hours
            settings["daily_merge_enabled"] = daily_merge_enabled
            settings["output_directory"] = output_directory.strip()

            dwell = saved.get("parking_dwell_seconds", 15)
            if isinstance(dwell, (int, float)) and not isinstance(dwell, bool) and 2 <= dwell <= 120:
                settings["parking_dwell_seconds"] = int(dwell)

            mov = saved.get("parking_movement_fraction", 0.03)
            if isinstance(mov, (int, float)) and not isinstance(mov, bool) and 0.005 <= mov <= 0.15:
                settings["parking_movement_fraction"] = float(mov)

            grp = saved.get("group_min_size", 2)
            if isinstance(grp, int) and not isinstance(grp, bool) and 2 <= grp <= 15:
                settings["group_min_size"] = grp

            sens = saved.get("accident_sensitivity", 1.0)
            if isinstance(sens, (int, float)) and not isinstance(sens, bool) and 0.5 <= sens <= 2.0:
                settings["accident_sensitivity"] = float(sens)

            for key in ("detect_animals", "sound_alerts", "loop_video"):
                if isinstance(saved.get(key), bool):
                    settings[key] = saved[key]

            return settings, None
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
            return settings, str(exc)

    # ------------------------------------------------------------------
    # Layout Construction
    # ------------------------------------------------------------------

    def _build_layout(self):
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        self._build_header()

        # Stacked content area for tabs
        self.content_area = tk.Frame(self.root, bg=COLORS["bg"])
        self.content_area.grid(row=1, column=0, sticky="nsew")
        self.content_area.grid_rowconfigure(0, weight=1)
        self.content_area.grid_columnconfigure(0, weight=1)

        self.live_page = tk.Frame(self.content_area, bg=COLORS["bg"])
        self.live_page.grid(row=0, column=0, sticky="nsew")
        self.live_page.grid_rowconfigure(0, weight=1)
        self.live_page.grid_columnconfigure(1, weight=1)

        self._build_sidebar(self.live_page)
        self._build_video_panel(self.live_page)
        self._build_inspector(self.live_page)

        self.recordings_page = tk.Frame(self.content_area, bg=COLORS["bg"])
        self.recordings_page.grid(row=0, column=0, sticky="nsew")
        self._build_recordings_page(self.recordings_page)

        self.analytics_page = tk.Frame(self.content_area, bg=COLORS["bg"])
        self.analytics_page.grid(row=0, column=0, sticky="nsew")
        self._build_analytics_page(self.analytics_page)

        self.live_page.tkraise()
        self._build_status_bar()

    def _build_header(self):
        header = tk.Frame(self.root, bg=COLORS["panel"], height=60)
        header.grid(row=0, column=0, sticky="ew")
        header.grid_propagate(False)

        # Subtle bottom border
        tk.Frame(self.root, bg=COLORS["border"], height=1).place(
            in_=header, relx=0, rely=1.0, relwidth=1.0, anchor="sw"
        )

        brand = tk.Frame(header, bg=COLORS["panel"])
        brand.pack(side="left", padx=20)
        tk.Label(
            brand,
            text="VISION",
            bg=COLORS["accent"],
            fg="white",
            font=("Segoe UI", 9, "bold"),
            padx=8,
            pady=3,
        ).pack(side="left")
        tk.Label(
            brand,
            text="  CCTV AI MONITOR",
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI", 11, "bold"),
        ).pack(side="left", padx=(6, 0))
        tk.Label(
            brand,
            text="  v2",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 8, "bold"),
        ).pack(side="left", pady=(2, 0))

        # Navigation tabs
        nav = tk.Frame(header, bg=COLORS["panel"])
        nav.pack(side="left", padx=48, fill="y")
        self.nav_buttons = {}
        for name in ("Live", "Recordings", "Analytics", "Settings"):
            cmd = (
                self._open_settings
                if name == "Settings"
                else lambda n=name: self._switch_tab(n)
            )
            btn = tk.Button(
                nav,
                text=name,
                command=cmd,
                bg=COLORS["panel"],
                fg=COLORS["text"] if name == "Live" else COLORS["muted"],
                activebackground=COLORS["panel_hover"],
                activeforeground=COLORS["text"],
                relief="flat",
                bd=0,
                padx=18,
                font=("Segoe UI", 9, "bold" if name == "Live" else "normal"),
                cursor="hand2",
            )
            btn.pack(side="left", fill="y")
            self.nav_buttons[name] = btn

        # Right status pill
        account = tk.Frame(header, bg=COLORS["panel"])
        account.pack(side="right", padx=20)
        self.header_status_pill = tk.Label(
            account,
            text="●  SYSTEM READY",
            bg=COLORS["green_bg"],
            fg=COLORS["green"],
            font=("Segoe UI", 8, "bold"),
            padx=12,
            pady=5,
        )
        self.header_status_pill.pack(side="left")
        tk.Label(
            account,
            text="ADMIN",
            bg=COLORS["panel_light"],
            fg=COLORS["text_soft"],
            font=("Segoe UI", 8, "bold"),
            padx=10,
            pady=5,
            highlightthickness=1,
            highlightbackground=COLORS["border"],
        ).pack(side="left", padx=(10, 0))

    def _switch_tab(self, name):
        self.active_tab = name
        for tab_name, btn in self.nav_buttons.items():
            if tab_name == "Settings":
                continue
            active = tab_name == name
            btn.configure(
                fg=COLORS["text"] if active else COLORS["muted"],
                bg=COLORS["panel_light"] if active else COLORS["panel"],
                font=("Segoe UI", 9, "bold" if active else "normal"),
            )
        if name == "Live":
            self.live_page.tkraise()
        elif name == "Recordings":
            self._refresh_recordings_list()
            self.recordings_page.tkraise()
        elif name == "Analytics":
            self._refresh_analytics_page()
            self.analytics_page.tkraise()

    def _section_title(self, parent, text, pady=(12, 4)):
        tk.Label(
            parent,
            text=text,
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 7, "bold"),
            anchor="w",
        ).pack(fill="x", padx=12, pady=pady)

    def _make_card(self, parent, padx=12, pady=(0, 8)):
        card = tk.Frame(
            parent,
            bg=COLORS["panel_light"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
        )
        card.pack(fill="x", padx=padx, pady=pady)
        return card

    def _build_sidebar(self, parent):
        outer = tk.Frame(parent, bg=COLORS["panel"], width=258)
        outer.grid(row=0, column=0, sticky="ns")
        outer.grid_propagate(False)

        # Scrollable sidebar canvas for smaller screens
        canvas = tk.Canvas(outer, bg=COLORS["panel"], highlightthickness=0, bd=0)
        scrollbar = tk.Scrollbar(
            outer, orient="vertical", command=canvas.yview, width=8
        )
        sidebar = tk.Frame(canvas, bg=COLORS["panel"])
        sidebar_window = canvas.create_window((0, 0), window=sidebar, anchor="nw")

        def _on_frame_configure(_event):
            canvas.configure(scrollregion=canvas.bbox("all"))

        def _on_canvas_configure(event):
            canvas.itemconfigure(sidebar_window, width=event.width)

        sidebar.bind("<Configure>", _on_frame_configure)
        canvas.bind("<Configure>", _on_canvas_configure)
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Mouse wheel scrolling on sidebar
        def _on_wheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        canvas.bind("<Enter>", lambda _e: canvas.bind_all("<MouseWheel>", _on_wheel))
        canvas.bind("<Leave>", lambda _e: canvas.unbind_all("<MouseWheel>"))

        # --- VIDEO SOURCE ---
        self._section_title(sidebar, "VIDEO SOURCE", pady=(12, 4))
        sources = self._make_card(sidebar)

        selected = tk.Frame(sources, bg=COLORS["panel_hover"], height=48)
        selected.pack(fill="x", padx=6, pady=(6, 6))
        selected.pack_propagate(False)
        tk.Frame(selected, bg=COLORS["accent"], width=3).pack(side="left", fill="y")
        info = tk.Frame(selected, bg=COLORS["panel_hover"])
        info.pack(side="left", fill="both", expand=True, padx=8, pady=6)
        self.source_title_label = tk.Label(
            info,
            text="CH 01 · Webcam",
            bg=COLORS["panel_hover"],
            fg=COLORS["text"],
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        )
        self.source_title_label.pack(fill="x")
        self.source_sub_label = tk.Label(
            info,
            text="Camera index 0",
            bg=COLORS["panel_hover"],
            fg=COLORS["muted"],
            font=("Segoe UI", 7),
            anchor="w",
        )
        self.source_sub_label.pack(fill="x")
        self.source_dot = tk.Label(
            selected,
            text="●",
            bg=COLORS["panel_hover"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
            padx=8,
        )
        self.source_dot.pack(side="right")

        src_btns = tk.Frame(sources, bg=COLORS["panel_light"])
        src_btns.pack(fill="x", padx=6, pady=(0, 6))
        for text, cmd in (
            ("Webcam", self._select_webcam),
            ("Video file", self._select_video_file),
            ("RTSP URL", self._select_rtsp_source),
        ):
            tk.Button(
                src_btns,
                text=text,
                command=cmd,
                bg=COLORS["panel_hover"],
                fg=COLORS["text_soft"],
                activebackground=COLORS["border_strong"],
                activeforeground="white",
                relief="flat",
                font=("Segoe UI", 7, "bold"),
                pady=5,
                cursor="hand2",
            ).pack(side="left", expand=True, fill="x", padx=2)

        # --- PLAYBACK CONTROLS ---
        self._section_title(sidebar, "LIVE CONTROLS")
        controls = self._make_card(sidebar)

        self.start_button = tk.Button(
            controls,
            text="▶  Start live view",
            command=self._toggle_camera,
            bg=COLORS["accent"],
            fg="white",
            activebackground=COLORS["accent_hover"],
            activeforeground="white",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            pady=9,
            cursor="hand2",
        )
        self.start_button.pack(fill="x", padx=8, pady=(8, 6))

        btn_row = tk.Frame(controls, bg=COLORS["panel_light"])
        btn_row.pack(fill="x", padx=8, pady=(0, 8))
        self.pause_button = tk.Button(
            btn_row,
            text="Pause",
            command=self._toggle_pause,
            bg=COLORS["panel_hover"],
            fg=COLORS["text"],
            activebackground=COLORS["border_strong"],
            activeforeground="white",
            relief="flat",
            font=("Segoe UI", 8),
            pady=6,
            cursor="hand2",
        )
        self.pause_button.pack(side="left", expand=True, fill="x", padx=(0, 2))
        tk.Button(
            btn_row,
            text="Snapshot",
            command=self._save_snapshot,
            bg=COLORS["panel_hover"],
            fg=COLORS["text"],
            activebackground=COLORS["border_strong"],
            activeforeground="white",
            relief="flat",
            font=("Segoe UI", 8),
            pady=6,
            cursor="hand2",
        ).pack(side="left", expand=True, fill="x", padx=(2, 0))

        # --- AI DETECTION MODULES ---
        self._section_title(sidebar, "AI DETECTION MODULES (CLICK TO TOGGLE)")
        detection = self._make_card(sidebar)
        self.detection_state_labels = {}
        self.detection_rows = {}
        module_specs = (
            ("accidents", "Accident detection"),
            ("unauthorized", "Person / animal zone"),
            ("parking", "Illegal parking"),
            ("groups", "Group forming"),
            ("motion", "Motion detection"),
        )
        for key, label in module_specs:
            row = tk.Frame(detection, bg=COLORS["panel_light"], cursor="hand2")
            row.pack(fill="x", padx=8, pady=4)
            lbl = tk.Label(
                row,
                text=label,
                bg=COLORS["panel_light"],
                fg=COLORS["text_soft"],
                font=("Segoe UI", 8),
                cursor="hand2",
            )
            lbl.pack(side="left")
            state_lbl = tk.Label(
                row,
                text="Ready",
                bg=COLORS["panel_light"],
                fg=COLORS["green"],
                font=("Segoe UI", 7, "bold"),
                cursor="hand2",
            )
            state_lbl.pack(side="right")
            for w in (row, lbl, state_lbl):
                w.bind("<Button-1>", lambda _e, k=key: self._toggle_feature(k))
            self.detection_state_labels[key] = state_lbl
            self.detection_rows[key] = (row, lbl)

        # --- ZONE MANAGER ---
        self._section_title(sidebar, "ZONE CONFIGURATION")
        zones_card = self._make_card(sidebar, pady=(0, 12))

        mode_row = tk.Frame(zones_card, bg=COLORS["panel_light"])
        mode_row.pack(fill="x", padx=8, pady=(8, 6))
        self.zone_mode_btns = {}
        for mode_key, text, accent in (
            ("parking", "No-Parking", COLORS["orange"]),
            ("restricted", "Restricted", COLORS["red"]),
        ):
            b = tk.Button(
                mode_row,
                text=text,
                command=lambda m=mode_key: self._set_zone_mode(m),
                bg=accent if mode_key == "parking" else COLORS["panel_hover"],
                fg="#0b111b" if mode_key == "parking" else COLORS["text_soft"],
                relief="flat",
                font=("Segoe UI", 7, "bold"),
                pady=5,
                cursor="hand2",
            )
            b.pack(side="left", expand=True, fill="x", padx=2)
            self.zone_mode_btns[mode_key] = b

        self.zone_count_label = tk.Label(
            zones_card,
            text="Parking: 0 · Restricted: 0",
            bg=COLORS["panel_light"],
            fg=COLORS["text_soft"],
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        )
        self.zone_count_label.pack(fill="x", padx=10, pady=(2, 2))
        self.zone_action_label = tk.Label(
            zones_card,
            text="Start video/camera, pick a zone type, then click Draw zone.",
            bg=COLORS["panel_light"],
            fg=COLORS["muted"],
            font=("Segoe UI", 7),
            anchor="w",
            justify="left",
            wraplength=216,
        )
        self.zone_action_label.pack(fill="x", padx=10, pady=(0, 7))

        actions = tk.Frame(zones_card, bg=COLORS["panel_light"])
        actions.pack(fill="x", padx=8, pady=(0, 8))
        zone_actions = (
            ("Draw zone", self._start_zone_drawing, COLORS["accent"], "white"),
            ("Save zone", self._save_active_zone, COLORS["green"], "#071a14"),
            ("Undo point", self._undo_zone_point, COLORS["panel_hover"], COLORS["text"]),
            ("Cancel", self._cancel_zone_drawing, COLORS["panel_hover"], COLORS["text"]),
            ("Remove last", self._remove_last_zone, COLORS["panel_hover"], COLORS["text_soft"]),
            ("Clear all", self._clear_mode_zones, COLORS["red_bg"], COLORS["red"]),
        )
        for index, (text, command, bg_col, fg_col) in enumerate(zone_actions):
            btn = tk.Button(
                actions,
                text=text,
                command=command,
                bg=bg_col,
                fg=fg_col,
                activebackground=COLORS["border_strong"],
                activeforeground="white",
                relief="flat",
                font=("Segoe UI", 7, "bold"),
                pady=5,
                cursor="hand2",
            )
            btn.grid(row=index // 2, column=index % 2, sticky="ew", padx=2, pady=2)
        actions.grid_columnconfigure(0, weight=1)
        actions.grid_columnconfigure(1, weight=1)

    def _build_video_panel(self, parent):
        center = tk.Frame(parent, bg=COLORS["bg"])
        center.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        center.grid_rowconfigure(0, weight=1)
        center.grid_columnconfigure(0, weight=3)
        center.grid_columnconfigure(1, weight=1)

        feed = tk.Frame(
            center,
            bg=COLORS["panel"],
            highlightthickness=2,
            highlightbackground=COLORS["accent"],
        )
        feed.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        header = tk.Frame(feed, bg=COLORS["panel"], height=52)
        header.pack(fill="x")
        header.pack_propagate(False)
        identity = tk.Frame(header, bg=COLORS["panel"])
        identity.pack(side="left", padx=16, pady=8)
        self.feed_title_label = tk.Label(
            identity,
            text="CAMERA 01",
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        )
        self.feed_title_label.pack(anchor="w")
        self.feed_subtitle_label = tk.Label(
            identity,
            text="Webcam 0 (Default)  •  AI Monitoring",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 7),
            anchor="w",
        )
        self.feed_subtitle_label.pack(anchor="w")

        self.live_label = tk.Label(
            header,
            text="●  OFFLINE",
            bg=COLORS["panel_light"],
            fg=COLORS["muted"],
            font=("Segoe UI", 8, "bold"),
            padx=12,
            pady=4,
        )
        self.live_label.pack(side="right", padx=14)

        # Video container (Hero View with high-contrast framing)
        video_container = tk.Frame(feed, bg="#000000")
        video_container.pack(fill="both", expand=True, padx=2, pady=2)
        self.video_label = tk.Label(video_container, bg="#000000", bd=0)
        self.video_label.pack(fill="both", expand=True)
        self.video_label.bind("<Button-1>", self._add_zone_point)
        self.video_label.bind("<Configure>", self._on_video_resize)

        # Active alert banner (hidden until alert fires)
        self.alert_banner = tk.Frame(feed, bg=COLORS["red_bg"], height=36)
        self.alert_banner_label = tk.Label(
            self.alert_banner,
            text="",
            bg=COLORS["red_bg"],
            fg=COLORS["red"],
            font=("Segoe UI", 9, "bold"),
            anchor="w",
            padx=14,
        )
        self.alert_banner_label.pack(side="left", fill="x", expand=True)
        tk.Button(
            self.alert_banner,
            text="Dismiss",
            command=self._hide_alert_banner,
            bg=COLORS["red_bg"],
            fg=COLORS["text_soft"],
            relief="flat",
            font=("Segoe UI", 7, "bold"),
            padx=10,
            cursor="hand2",
        ).pack(side="right")

        footer = tk.Frame(feed, bg=COLORS["panel"], height=40)
        footer.pack(fill="x")
        footer.pack_propagate(False)
        self.video_footer = footer
        self.feed_status = tk.Label(
            footer,
            text="Camera disconnected  •  Select Webcam, Video file, or RTSP URL",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 7),
            padx=16,
        )
        self.feed_status.pack(side="left")

        # Multi-Camera Grid Panel (Right - Xiaomi Camera Viewer style)
        grid_panel = tk.Frame(
            center,
            bg=COLORS["panel"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
        )
        grid_panel.grid(row=0, column=1, sticky="nsew")
        grid_panel.grid_propagate(False)

        grid_header = tk.Frame(grid_panel, bg=COLORS["panel"], height=44)
        grid_header.pack(fill="x")
        grid_header.pack_propagate(False)
        tk.Label(
            grid_header,
            text="MULTI-CAMERA GRID",
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI", 9, "bold"),
            padx=14,
        ).pack(side="left", fill="y")
        tk.Label(
            grid_header,
            text="4-CH NVR",
            bg=COLORS["panel_light"],
            fg=COLORS["muted"],
            font=("Segoe UI", 7, "bold"),
            padx=8,
            pady=3,
        ).pack(side="right", padx=12)

        tiles_container = tk.Frame(grid_panel, bg=COLORS["bg"])
        tiles_container.pack(fill="both", expand=True, padx=8, pady=8)
        tiles_container.grid_rowconfigure((0, 1, 2), weight=1)
        tiles_container.grid_columnconfigure(0, weight=1)

        sub_cameras = [
            ("CH 02 · Master Room", 2),
            ("CH 03 · Hall", 3),
            ("CH 04 · Perimeter", 4),
        ]

        for idx, (cam_title, ch_num) in enumerate(sub_cameras):
            tile = tk.Frame(
                tiles_container,
                bg="#090e17",
                highlightthickness=1,
                highlightbackground=COLORS["border"],
            )
            tile.grid(row=idx, column=0, sticky="nsew", pady=4)
            tile.grid_rowconfigure(1, weight=1)
            tile.grid_columnconfigure(0, weight=1)

            t_head = tk.Frame(tile, bg="#0d131f", height=24)
            t_head.grid(row=0, column=0, sticky="ew")
            t_head.grid_propagate(False)
            tk.Label(
                t_head,
                text=cam_title,
                bg="#0d131f",
                fg=COLORS["text_soft"],
                font=("Segoe UI", 8, "bold"),
                padx=8,
            ).pack(side="left")
            tk.Label(
                t_head,
                text="● STANDBY",
                bg="#0d131f",
                fg=COLORS["muted"],
                font=("Segoe UI", 7),
                padx=8,
            ).pack(side="right")

            t_body = tk.Frame(tile, bg="#05080d")
            t_body.grid(row=1, column=0, sticky="nsew")
            room_name = cam_title.split("·")[1].strip()
            tk.Button(
                t_body,
                text=f"Switch to {cam_title}",
                command=lambda r=room_name, c=ch_num: self._select_room(r, c),
                bg="#05080d",
                fg=COLORS["muted"],
                activebackground=COLORS["panel_hover"],
                activeforeground="white",
                relief="flat",
                font=("Segoe UI", 7),
                cursor="hand2",
            ).pack(fill="both", expand=True)
        self.alert_banner_label.pack(side="left", fill="x", expand=True)
        tk.Button(
            self.alert_banner,
            text="Dismiss",
            command=self._hide_alert_banner,
            bg=COLORS["red_bg"],
            fg=COLORS["text_soft"],
            relief="flat",
            font=("Segoe UI", 7, "bold"),
            padx=10,
            cursor="hand2",
        ).pack(side="right")

        footer = tk.Frame(feed, bg=COLORS["panel"], height=40)
        footer.pack(fill="x")
        footer.pack_propagate(False)
        self.video_footer = footer
        self.feed_status = tk.Label(
            footer,
            text="Camera disconnected  •  Select Webcam, Video file, or RTSP URL",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 8),
            padx=16,
        )
        self.feed_status.pack(side="left")
        self.timestamp_label = tk.Label(
            footer,
            text=datetime.now().strftime("%d %b %Y  •  %H:%M:%S"),
            bg=COLORS["panel"],
            fg=COLORS["text_soft"],
            font=("Segoe UI", 8),
            padx=16,
        )
        self.timestamp_label.pack(side="right")
        self.session_elapsed_label = tk.Label(
            footer,
            text="TIME  --:--:--",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Consolas", 8, "bold"),
            padx=10,
        )
        self.session_elapsed_label.pack(side="right")

    def _build_inspector(self, parent):
        inspector = tk.Frame(parent, bg=COLORS["panel"], width=308)
        inspector.grid(row=0, column=2, sticky="ns")
        inspector.grid_propagate(False)

        # --- SESSION ALERT COUNTS (KPIs) ---
        self._section_title(inspector, "SESSION ALERTS", pady=(12, 4))
        kpi_grid = tk.Frame(inspector, bg=COLORS["panel"])
        kpi_grid.pack(fill="x", padx=12, pady=(0, 6))
        self.kpi_labels = {}
        kpi_specs = (
            ("accident", "Accidents", COLORS["red"]),
            ("illegal_parking", "Parking", COLORS["orange"]),
            ("unauthorized_entry", "Zone Entry", COLORS["magenta"]),
            ("group_forming", "Groups", COLORS["cyan"]),
        )
        for idx, (key, label, color) in enumerate(kpi_specs):
            tile = tk.Frame(
                kpi_grid,
                bg=COLORS["panel_light"],
                highlightthickness=1,
                highlightbackground=COLORS["border"],
            )
            tile.grid(row=idx // 2, column=idx % 2, sticky="ew", padx=2, pady=2)
            tk.Frame(tile, bg=color, height=2).pack(fill="x")
            val_lbl = tk.Label(
                tile,
                text="0",
                bg=COLORS["panel_light"],
                fg=color,
                font=("Segoe UI", 14, "bold"),
            )
            val_lbl.pack(pady=(4, 0))
            tk.Label(
                tile,
                text=label,
                bg=COLORS["panel_light"],
                fg=COLORS["muted"],
                font=("Segoe UI", 7),
            ).pack(pady=(0, 5))
            self.kpi_labels[key] = val_lbl
        kpi_grid.grid_columnconfigure(0, weight=1)
        kpi_grid.grid_columnconfigure(1, weight=1)

        # --- SYSTEM STATUS ---
        self._section_title(inspector, "SYSTEM STATUS", pady=(8, 4))
        status = self._make_card(inspector, pady=(0, 6))
        self.status_values = {}
        for label, value in (
            ("Connection", "Offline"),
            ("Resolution / FPS", "Auto  •  -- FPS"),
            ("AI engine", "Ready"),
            ("Motion", "Waiting"),
            ("Accidents", "Monitoring"),
            ("Zone entry", "Setup needed"),
            ("Parking", "Setup needed"),
            ("Groups", "Waiting"),
            ("Summary", "Waiting"),
        ):
            row = tk.Frame(status, bg=COLORS["panel_light"])
            row.pack(fill="x", padx=10, pady=3)
            tk.Label(
                row,
                text=label,
                bg=COLORS["panel_light"],
                fg=COLORS["muted"],
                font=("Segoe UI", 7),
            ).pack(side="left")
            val = tk.Label(
                row,
                text=value,
                bg=COLORS["panel_light"],
                fg=COLORS["text"],
                font=("Segoe UI", 7, "bold"),
            )
            val.pack(side="right")
            self.status_values[label] = val
        tk.Frame(status, bg=COLORS["panel_light"], height=4).pack()

        # --- EVENT LOG ---
        log_hdr = tk.Frame(inspector, bg=COLORS["panel"])
        log_hdr.pack(fill="x", padx=12, pady=(8, 4))
        tk.Label(
            log_hdr,
            text="RECENT EVENTS",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 7, "bold"),
        ).pack(side="left")
        tk.Button(
            log_hdr,
            text="Clear",
            command=self._clear_event_log,
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            relief="flat",
            font=("Segoe UI", 7),
            cursor="hand2",
        ).pack(side="right")
        tk.Button(
            log_hdr,
            text="CSV",
            command=self._export_events_csv,
            bg=COLORS["panel"],
            fg=COLORS["accent"],
            relief="flat",
            font=("Segoe UI", 7, "bold"),
            cursor="hand2",
        ).pack(side="right", padx=(0, 4))

        # Filter pills
        filter_row = tk.Frame(inspector, bg=COLORS["panel"])
        filter_row.pack(fill="x", padx=12, pady=(0, 4))
        self.filter_buttons = {}
        for f_key, f_lbl in (
            ("all", "All"),
            ("alerts", "Alerts"),
            ("parking", "Park"),
            ("zones", "Zone"),
            ("groups", "Group"),
        ):
            fb = tk.Button(
                filter_row,
                text=f_lbl,
                command=lambda fk=f_key: self._set_event_filter(fk),
                bg=COLORS["accent"] if f_key == "all" else COLORS["panel_light"],
                fg="white" if f_key == "all" else COLORS["muted"],
                relief="flat",
                font=("Segoe UI", 7, "bold"),
                pady=3,
                cursor="hand2",
            )
            fb.pack(side="left", expand=True, fill="x", padx=1)
            self.filter_buttons[f_key] = fb

        event_card = tk.Frame(
            inspector,
            bg=COLORS["panel_light"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
        )
        event_card.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        self.event_list = tk.Text(
            event_card,
            bg=COLORS["panel_light"],
            fg=COLORS["text"],
            relief="flat",
            font=("Consolas", 8),
            padx=8,
            pady=8,
            wrap="word",
            insertbackground=COLORS["text"],
        )
        ev_scroll = tk.Scrollbar(event_card, command=self.event_list.yview, width=8)
        self.event_list.configure(yscrollcommand=ev_scroll.set)
        ev_scroll.pack(side="right", fill="y")
        self.event_list.pack(side="left", fill="both", expand=True)

        self.event_list.tag_configure("time", foreground=COLORS["muted"])
        self.event_list.tag_configure("msg", foreground=COLORS["text_soft"])
        for cat, (_, color) in EVENT_TAG_STYLES.items():
            self.event_list.tag_configure(
                f"tag_{cat}", foreground=color, font=("Consolas", 8, "bold")
            )
        self.event_list.configure(state="disabled")
        self._add_event("System ready. Waiting for camera or video file.", category="info")

    def _build_recordings_page(self, parent):
        container = tk.Frame(parent, bg=COLORS["bg"])
        container.pack(fill="both", expand=True, padx=24, pady=20)

        top = tk.Frame(container, bg=COLORS["bg"])
        top.pack(fill="x", pady=(0, 14))
        tk.Label(
            top,
            text="Recordings & Summary Reports",
            bg=COLORS["bg"],
            fg=COLORS["text"],
            font=("Segoe UI", 16, "bold"),
        ).pack(side="left")
        tk.Button(
            top,
            text="Open Folder",
            command=self._open_summary_folder,
            bg=COLORS["panel_hover"],
            fg=COLORS["text"],
            relief="flat",
            font=("Segoe UI", 9),
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right", padx=(6, 0))
        tk.Button(
            top,
            text="Open Selected",
            command=self._open_selected_recording,
            bg=COLORS["accent"],
            fg="white",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right", padx=(6, 0))
        tk.Button(
            top,
            text="Refresh",
            command=self._refresh_recordings_list,
            bg=COLORS["panel_hover"],
            fg=COLORS["text"],
            relief="flat",
            font=("Segoe UI", 9),
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right")

        self.recordings_path_label = tk.Label(
            container,
            text=f"Folder: {self.summary_settings['output_directory']}",
            bg=COLORS["bg"],
            fg=COLORS["muted"],
            font=("Segoe UI", 8),
            anchor="w",
        )
        self.recordings_path_label.pack(fill="x", pady=(0, 8))

        table_frame = tk.Frame(
            container,
            bg=COLORS["panel"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
        )
        table_frame.pack(fill="both", expand=True)

        cols = ("name", "type", "size", "modified")
        self.recordings_tree = ttk.Treeview(
            table_frame, columns=cols, show="headings", style="CCTV.Treeview"
        )
        for col, title, width in (
            ("name", "File Name", 520),
            ("type", "Type", 120),
            ("size", "Size", 120),
            ("modified", "Modified", 200),
        ):
            self.recordings_tree.heading(col, text=title)
            self.recordings_tree.column(col, width=width, anchor="w")
        self.recordings_tree.pack(fill="both", expand=True, padx=1, pady=1)
        self.recordings_tree.bind("<Double-1>", lambda _e: self._open_selected_recording())
        self._recording_paths = {}

    def _build_analytics_page(self, parent):
        container = tk.Frame(parent, bg=COLORS["bg"])
        container.pack(fill="both", expand=True, padx=24, pady=20)

        top = tk.Frame(container, bg=COLORS["bg"])
        top.pack(fill="x", pady=(0, 14))
        tk.Label(
            top,
            text="Security Analytics Dashboard",
            bg=COLORS["bg"],
            fg=COLORS["text"],
            font=("Segoe UI", 16, "bold"),
        ).pack(side="left")
        tk.Button(
            top,
            text="Export All CSV",
            command=self._export_db_csv,
            bg=COLORS["accent"],
            fg="white",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right", padx=(6, 0))
        tk.Button(
            top,
            text="Refresh",
            command=self._refresh_analytics_page,
            bg=COLORS["panel_hover"],
            fg=COLORS["text"],
            relief="flat",
            font=("Segoe UI", 9),
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right")

        # KPI Row
        kpi_row = tk.Frame(container, bg=COLORS["bg"])
        kpi_row.pack(fill="x", pady=(0, 14))
        self.analytics_kpis = {}
        for key, label, color in (
            ("accident", "Total Accidents", COLORS["red"]),
            ("illegal_parking", "Illegal Parking Alerts", COLORS["orange"]),
            ("unauthorized_entry", "Unauthorized Entries", COLORS["magenta"]),
            ("group_forming", "Group Events", COLORS["cyan"]),
        ):
            card = tk.Frame(
                kpi_row,
                bg=COLORS["panel"],
                highlightthickness=1,
                highlightbackground=COLORS["border"],
            )
            card.pack(side="left", expand=True, fill="x", padx=4)
            tk.Frame(card, bg=color, height=3).pack(fill="x")
            val = tk.Label(
                card,
                text="0",
                bg=COLORS["panel"],
                fg=color,
                font=("Segoe UI", 22, "bold"),
            )
            val.pack(pady=(12, 2))
            tk.Label(
                card,
                text=label,
                bg=COLORS["panel"],
                fg=COLORS["muted"],
                font=("Segoe UI", 9),
            ).pack(pady=(0, 12))
            self.analytics_kpis[key] = val

        # Distribution bar chart canvas
        chart_card = tk.Frame(
            container,
            bg=COLORS["panel"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
        )
        chart_card.pack(fill="x", pady=(0, 14))
        tk.Label(
            chart_card,
            text="EVENT DISTRIBUTION (ALL RECORDED HISTORY)",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        ).pack(fill="x", padx=16, pady=(10, 4))
        self.analytics_canvas = tk.Canvas(
            chart_card, bg=COLORS["panel"], height=120, highlightthickness=0
        )
        self.analytics_canvas.pack(fill="x", padx=16, pady=(0, 10))

        # History table
        table_card = tk.Frame(
            container,
            bg=COLORS["panel"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
        )
        table_card.pack(fill="both", expand=True)
        cols = ("timestamp", "type", "severity", "title", "zone", "details")
        self.analytics_tree = ttk.Treeview(
            table_card, columns=cols, show="headings", style="CCTV.Treeview"
        )
        for col, title, width in (
            ("timestamp", "Timestamp", 160),
            ("type", "Type", 150),
            ("severity", "Severity", 90),
            ("title", "Title", 200),
            ("zone", "Zone", 150),
            ("details", "Details", 380),
        ):
            self.analytics_tree.heading(col, text=title)
            self.analytics_tree.column(col, width=width, anchor="w")
        self.analytics_tree.pack(fill="both", expand=True, padx=1, pady=1)

    def _build_status_bar(self):
        status = tk.Frame(self.root, bg=COLORS["panel"], height=28)
        status.grid(row=2, column=0, sticky="ew")
        status.grid_propagate(False)
        tk.Label(
            status,
            text="●  SYSTEM OPERATIONAL",
            bg=COLORS["panel"],
            fg=COLORS["green"],
            font=("Segoe UI", 8, "bold"),
            padx=14,
        ).pack(side="left")
        self.status_bar_detectors = tk.Label(
            status,
            text="Detectors: Accident • Zone (Person/Animal) • Parking • Group • Motion",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 7),
            padx=10,
        )
        self.status_bar_detectors.pack(side="left")
        self.clock_label = tk.Label(
            status,
            text="",
            bg=COLORS["panel"],
            fg=COLORS["text_soft"],
            font=("Consolas", 8, "bold"),
            padx=14,
        )
        self.clock_label.pack(side="right")

    # ------------------------------------------------------------------
    # Video Sources & Controls
    # ------------------------------------------------------------------

    def _set_source(self, source_value, label_text, subtitle, kind):
        was_running = self.running
        if was_running:
            self._stop_stream()

        self.source_value = source_value
        self.source_label_text = label_text
        self.source_kind = kind
        self.camera = CameraStream(
            source=self.source_value,
            loop_video=self.summary_settings.get("loop_video", True),
        )
        self.source_title_label.configure(text=label_text)
        self.source_sub_label.configure(text=subtitle)
        self.feed_subtitle_label.configure(text=f"{label_text}  •  {subtitle}")
        self._add_event(f"Source switched to {label_text}.", category="info")

        if was_running:
            self._start_stream()

    def _select_webcam(self):
        self._set_source(0, "CH 01 · Webcam", "Camera index 0", "camera")

    def _select_video_file(self):
        file_path = filedialog.askopenfilename(
            parent=self.root,
            title="Select CCTV Video File",
            filetypes=[
                ("Video Files", "*.mp4 *.avi *.mov *.mkv *.wmv *.m4v"),
                ("All Files", "*.*"),
            ],
        )
        if not file_path:
            return
        name = Path(file_path).name
        self._set_source(file_path, f"FILE · {name[:20]}", name, "file")
        if not self.running:
            self._start_stream()

    def _select_rtsp_source(self):
        url = simpledialog.askstring(
            "RTSP / IP Camera URL",
            "Enter RTSP or HTTP stream URL (e.g., rtsp://user:pass@ip:554/stream):",
            parent=self.root,
        )
        if not url or not url.strip():
            return
        url = url.strip()
        self._set_source(url, "IP · RTSP Stream", url[:34], "rtsp")

    def _save_snapshot(self):
        with self.latest_frame_lock:
            frame = None if self.latest_annotated_frame is None else self.latest_annotated_frame.copy()
        if frame is None:
            messagebox.showinfo(
                "No frame available",
                "Start the camera or a video file before taking a snapshot.",
                parent=self.root,
            )
            return
        out_dir = Path(self.summary_settings["output_directory"]) / "snapshots"
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            filename = f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            out_path = out_dir / filename
            cv2.imwrite(str(out_path), frame)
            self._add_event(f"Snapshot saved: {out_path.name}", category="info")
        except OSError as exc:
            self._add_event(f"Snapshot failed: {exc}", category="error")

    def _toggle_feature(self, key):
        self.enabled_features[key] = not self.enabled_features[key]
        self._refresh_detection_badges()
        state = "enabled" if self.enabled_features[key] else "paused"
        self._add_event(f"Module '{key}' {state}.", category="info")

    def _refresh_detection_badges(self):
        def _set(key, text, color):
            lbl = self.detection_state_labels.get(key)
            if lbl:
                lbl.configure(text=text, fg=color)
            _, title_lbl = self.detection_rows.get(key, (None, None))
            if title_lbl:
                title_lbl.configure(
                    fg=COLORS["text_soft"] if self.enabled_features.get(key) else COLORS["muted"]
                )

        if not self.enabled_features["accidents"]:
            _set("accidents", "Off", COLORS["muted"])
        elif self.running and not self.ai_available:
            _set("accidents", "No AI", COLORS["yellow"])
        else:
            _set("accidents", "Active" if self.running else "Ready", COLORS["green"])

        if not self.enabled_features["unauthorized"]:
            _set("unauthorized", "Off", COLORS["muted"])
        elif not self.restricted_zones:
            _set("unauthorized", "Draw zone", COLORS["yellow"])
        elif self.running and not self.ai_available:
            _set("unauthorized", "No AI", COLORS["yellow"])
        else:
            _set("unauthorized", "Active" if self.running else "Ready", COLORS["green"])

        if not self.enabled_features["parking"]:
            _set("parking", "Off", COLORS["muted"])
        elif not self.no_parking_zones:
            _set("parking", "Draw zone", COLORS["yellow"])
        elif self.running and not self.ai_available:
            _set("parking", "No AI", COLORS["yellow"])
        else:
            _set("parking", "Active" if self.running else "Ready", COLORS["green"])

        if not self.enabled_features["groups"]:
            _set("groups", "Off", COLORS["muted"])
        elif self.running and not self.ai_available:
            _set("groups", "No AI", COLORS["yellow"])
        else:
            _set("groups", "Active" if self.running else "Ready", COLORS["green"])

        if not self.enabled_features["motion"]:
            _set("motion", "Off", COLORS["muted"])
        else:
            _set("motion", "Active" if self.running else "Ready", COLORS["green"])

    # ------------------------------------------------------------------
    # Settings Dialog (Summary + Detection Thresholds)
    # ------------------------------------------------------------------

    def _open_settings(self):
        dialog = tk.Toplevel(self.root)
        dialog.title("CCTV Settings")
        dialog.configure(bg=COLORS["bg"])
        dialog.geometry("580x590")
        dialog.resizable(False, False)
        dialog.transient(self.root)
        dialog.grab_set()

        tk.Label(
            dialog,
            text="CCTV & Detection Settings",
            bg=COLORS["bg"],
            fg=COLORS["text"],
            font=("Segoe UI", 15, "bold"),
        ).pack(anchor="w", padx=24, pady=(18, 2))
        tk.Label(
            dialog,
            text="Configure summary schedule and AI detection thresholds.",
            bg=COLORS["bg"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
        ).pack(anchor="w", padx=24, pady=(0, 12))

        # Summary card
        form = tk.Frame(
            dialog,
            bg=COLORS["panel"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
        )
        form.pack(fill="x", padx=24, pady=(0, 12))
        tk.Label(
            form, text="SUMMARY SCHEDULE", bg=COLORS["panel"], fg=COLORS["muted"],
            font=("Segoe UI", 7, "bold"),
        ).pack(anchor="w", padx=16, pady=(12, 6))

        interval_row = tk.Frame(form, bg=COLORS["panel"])
        interval_row.pack(fill="x", padx=16, pady=4)
        tk.Label(
            interval_row, text="Generate summary every", bg=COLORS["panel"],
            fg=COLORS["text"], font=("Segoe UI", 9),
        ).pack(side="left")
        interval_var = tk.StringVar(master=dialog, value=str(self.summary_settings["interval_hours"]))
        tk.Spinbox(
            interval_row, from_=1, to=24, width=5, textvariable=interval_var,
            bg=COLORS["panel_light"], fg=COLORS["text"],
            buttonbackground=COLORS["panel_hover"], relief="flat", font=("Segoe UI", 9),
        ).pack(side="left", padx=(10, 6))
        tk.Label(
            interval_row, text="hour(s)", bg=COLORS["panel"],
            fg=COLORS["muted"], font=("Segoe UI", 9),
        ).pack(side="left")

        daily_merge_var = tk.BooleanVar(
            master=dialog, value=self.summary_settings["daily_merge_enabled"]
        )
        tk.Checkbutton(
            form, text="Merge interval summaries after each 24-hour cycle",
            variable=daily_merge_var, bg=COLORS["panel"], fg=COLORS["text"],
            activebackground=COLORS["panel"], activeforeground=COLORS["text"],
            selectcolor=COLORS["panel_light"], font=("Segoe UI", 9),
        ).pack(anchor="w", padx=14, pady=4)

        tk.Label(
            form, text="Output folder", bg=COLORS["panel"], fg=COLORS["muted"],
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", padx=16, pady=(6, 3))
        output_row = tk.Frame(form, bg=COLORS["panel"])
        output_row.pack(fill="x", padx=16, pady=(0, 12))
        output_var = tk.StringVar(master=dialog, value=self.summary_settings["output_directory"])
        tk.Entry(
            output_row, textvariable=output_var, bg=COLORS["panel_light"],
            fg=COLORS["text"], insertbackground=COLORS["text"], relief="flat", font=("Segoe UI", 8),
        ).pack(side="left", fill="x", expand=True, ipady=6)
        tk.Button(
            output_row, text="Browse",
            command=lambda: self._choose_summary_folder(output_var, dialog),
            bg=COLORS["panel_hover"], fg=COLORS["text"], relief="flat",
            font=("Segoe UI", 8, "bold"), padx=12, pady=5, cursor="hand2",
        ).pack(side="left", padx=(6, 0))

        # Detection settings card
        det_form = tk.Frame(
            dialog,
            bg=COLORS["panel"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
        )
        det_form.pack(fill="x", padx=24, pady=(0, 14))
        tk.Label(
            det_form, text="DETECTION THRESHOLDS", bg=COLORS["panel"], fg=COLORS["muted"],
            font=("Segoe UI", 7, "bold"),
        ).pack(anchor="w", padx=16, pady=(12, 6))

        dwell_row = tk.Frame(det_form, bg=COLORS["panel"])
        dwell_row.pack(fill="x", padx=16, pady=4)
        tk.Label(
            dwell_row, text="Illegal parking dwell time (seconds)", bg=COLORS["panel"],
            fg=COLORS["text"], font=("Segoe UI", 9),
        ).pack(side="left")
        dwell_var = tk.StringVar(
            master=dialog, value=str(self.summary_settings.get("parking_dwell_seconds", 15))
        )
        tk.Spinbox(
            dwell_row, from_=2, to=120, width=6, textvariable=dwell_var,
            bg=COLORS["panel_light"], fg=COLORS["text"],
            buttonbackground=COLORS["panel_hover"], relief="flat", font=("Segoe UI", 9),
        ).pack(side="right")

        grp_row = tk.Frame(det_form, bg=COLORS["panel"])
        grp_row.pack(fill="x", padx=16, pady=4)
        tk.Label(
            grp_row, text="Minimum people for group alert", bg=COLORS["panel"],
            fg=COLORS["text"], font=("Segoe UI", 9),
        ).pack(side="left")
        grp_var = tk.StringVar(
            master=dialog, value=str(self.summary_settings.get("group_min_size", 2))
        )
        tk.Spinbox(
            grp_row, from_=2, to=15, width=6, textvariable=grp_var,
            bg=COLORS["panel_light"], fg=COLORS["text"],
            buttonbackground=COLORS["panel_hover"], relief="flat", font=("Segoe UI", 9),
        ).pack(side="right")

        sens_row = tk.Frame(det_form, bg=COLORS["panel"])
        sens_row.pack(fill="x", padx=16, pady=4)
        tk.Label(
            sens_row, text="Accident detection sensitivity (0.5 - 2.0)", bg=COLORS["panel"],
            fg=COLORS["text"], font=("Segoe UI", 9),
        ).pack(side="left")
        sens_var = tk.StringVar(
            master=dialog, value=str(self.summary_settings.get("accident_sensitivity", 1.0))
        )
        tk.Spinbox(
            sens_row, from_=0.5, to=2.0, increment=0.1, width=6, textvariable=sens_var,
            bg=COLORS["panel_light"], fg=COLORS["text"],
            buttonbackground=COLORS["panel_hover"], relief="flat", font=("Segoe UI", 9),
        ).pack(side="right")

        animals_var = tk.BooleanVar(
            master=dialog, value=self.summary_settings.get("detect_animals", True)
        )
        tk.Checkbutton(
            det_form, text="Detect animals entering restricted zones (dog, cat, cow, etc.)",
            variable=animals_var, bg=COLORS["panel"], fg=COLORS["text"],
            activebackground=COLORS["panel"], activeforeground=COLORS["text"],
            selectcolor=COLORS["panel_light"], font=("Segoe UI", 9),
        ).pack(anchor="w", padx=14, pady=3)

        sound_var = tk.BooleanVar(
            master=dialog, value=self.summary_settings.get("sound_alerts", True)
        )
        tk.Checkbutton(
            det_form, text="Play audible alert beep for critical events",
            variable=sound_var, bg=COLORS["panel"], fg=COLORS["text"],
            activebackground=COLORS["panel"], activeforeground=COLORS["text"],
            selectcolor=COLORS["panel_light"], font=("Segoe UI", 9),
        ).pack(anchor="w", padx=14, pady=3)

        loop_var = tk.BooleanVar(
            master=dialog, value=self.summary_settings.get("loop_video", True)
        )
        tk.Checkbutton(
            det_form, text="Loop video files automatically",
            variable=loop_var, bg=COLORS["panel"], fg=COLORS["text"],
            activebackground=COLORS["panel"], activeforeground=COLORS["text"],
            selectcolor=COLORS["panel_light"], font=("Segoe UI", 9),
        ).pack(anchor="w", padx=14, pady=(3, 12))

        buttons = tk.Frame(dialog, bg=COLORS["bg"])
        buttons.pack(fill="x", padx=24, pady=(0, 18))
        tk.Button(
            buttons, text="Cancel", command=dialog.destroy,
            bg=COLORS["panel_hover"], fg=COLORS["text"],
            activebackground=COLORS["border"], relief="flat",
            font=("Segoe UI", 9), padx=16, pady=8, cursor="hand2",
        ).pack(side="right", padx=(8, 0))
        tk.Button(
            buttons, text="Save settings",
            command=lambda: self._save_summary_settings(
                dialog, interval_var, daily_merge_var, output_var,
                dwell_var, grp_var, sens_var, animals_var, sound_var, loop_var,
            ),
            bg=COLORS["accent"], fg="white",
            activebackground=COLORS["accent_hover"], relief="flat",
            font=("Segoe UI", 9, "bold"), padx=18, pady=8, cursor="hand2",
        ).pack(side="right")

    def _choose_summary_folder(self, output_var, parent):
        folder = filedialog.askdirectory(
            parent=parent,
            initialdir=output_var.get() or str(Path.home()),
            title="Choose summary output folder",
        )
        if folder:
            output_var.set(folder)

    def _save_summary_settings(
        self, dialog, interval_var, daily_merge_var, output_var,
        dwell_var, grp_var, sens_var, animals_var, sound_var, loop_var,
    ):
        try:
            interval_hours = int(interval_var.get())
            output_directory = str(Path(output_var.get()).expanduser().resolve())
            dwell_seconds = int(dwell_var.get())
            group_min_size = int(grp_var.get())
            accident_sensitivity = float(sens_var.get())

            if not 1 <= interval_hours <= 24:
                raise ValueError("Summary interval must be between 1 and 24 hours.")
            if not output_var.get().strip():
                raise ValueError("Choose an output folder.")
            if not 2 <= dwell_seconds <= 120:
                raise ValueError("Parking dwell time must be between 2 and 120 seconds.")
            if not 2 <= group_min_size <= 15:
                raise ValueError("Group min size must be between 2 and 15 people.")
            if not 0.5 <= accident_sensitivity <= 2.0:
                raise ValueError("Accident sensitivity must be between 0.5 and 2.0.")
        except (ValueError, OSError) as exc:
            messagebox.showerror("Invalid settings", str(exc), parent=dialog)
            return

        settings = {
            "interval_hours": interval_hours,
            "daily_merge_enabled": daily_merge_var.get(),
            "output_directory": output_directory,
            "parking_dwell_seconds": dwell_seconds,
            "parking_movement_fraction": self.summary_settings.get("parking_movement_fraction", 0.03),
            "group_min_size": group_min_size,
            "accident_sensitivity": round(accident_sensitivity, 2),
            "detect_animals": animals_var.get(),
            "sound_alerts": sound_var.get(),
            "loop_video": loop_var.get(),
        }
        try:
            self.summary_settings_path.parent.mkdir(parents=True, exist_ok=True)
            with self.summary_settings_path.open("w", encoding="utf-8") as settings_file:
                json.dump(settings, settings_file, indent=2)
        except OSError as exc:
            messagebox.showerror("Could not save settings", str(exc), parent=dialog)
            return

        self.summary_settings = settings
        self.settings_load_error = None
        self.parking_detector.set_dwell_seconds(dwell_seconds)
        self.group_detector.min_group_size = group_min_size
        self.accident_detector.set_sensitivity(accident_sensitivity)
        self.camera.loop_video = settings["loop_video"]
        self._refresh_zone_ui()
        self._add_event(
            f"Settings saved (parking dwell: {dwell_seconds}s, group: {group_min_size}+, "
            f"animals: {'on' if settings['detect_animals'] else 'off'}).",
            category="info",
        )
        dialog.destroy()

    # ------------------------------------------------------------------
    # Unified Zone Drawing (No-Parking & Restricted)
    # ------------------------------------------------------------------

    def _set_zone_mode(self, mode):
        self.zone_mode.set(mode)
        with self.zones_lock:
            self.drawing_zone = False
            self.zone_points.clear()
        self.video_label.configure(cursor="")
        for key, btn in self.zone_mode_btns.items():
            if key == mode:
                col = COLORS["orange"] if key == "parking" else COLORS["red"]
                btn.configure(bg=col, fg="#0b111b")
            else:
                btn.configure(bg=COLORS["panel_hover"], fg=COLORS["text_soft"])
        label = "No-Parking (vehicles)" if mode == "parking" else "Restricted (person/animal)"
        self.zone_action_label.configure(
            text=f"Selected mode: {label}. Click Draw zone.",
            fg=COLORS["text_soft"],
        )

    def _refresh_zone_ui(self):
        p_count = len(self.no_parking_zones)
        r_count = len(self.restricted_zones)
        dwell = self.summary_settings.get("parking_dwell_seconds", 15)
        self.zone_count_label.configure(
            text=f"Parking: {p_count} ({dwell}s)  •  Restricted: {r_count}",
            fg=COLORS["text"] if (p_count or r_count) else COLORS["yellow"],
        )
        if p_count:
            state = (
                "No AI" if (self.running and not self.ai_available)
                else "Monitoring" if self.running else "Ready"
            )
            color = COLORS["yellow"] if state == "No AI" else COLORS["green"]
        else:
            state, color = "Setup needed", COLORS["yellow"]
        self.status_values["Parking"].configure(text=state, fg=color)

        if r_count:
            r_state = (
                "No AI" if (self.running and not self.ai_available)
                else "Monitoring" if self.running else "Ready"
            )
            r_color = COLORS["yellow"] if r_state == "No AI" else COLORS["green"]
        else:
            r_state, r_color = "Setup needed", COLORS["yellow"]
        self.status_values["Zone entry"].configure(text=r_state, fg=r_color)
        self._refresh_detection_badges()

    def _start_zone_drawing(self):
        if not self.running or self.frame_size is None:
            self.zone_action_label.configure(
                text="Start live view or open a video file before drawing a zone.",
                fg=COLORS["yellow"],
            )
            return

        with self.zones_lock:
            self.drawing_zone = True
            self.zone_points.clear()
        self.video_label.configure(cursor="crosshair")
        kind = "no-parking" if self.zone_mode.get() == "parking" else "restricted"
        self.zone_action_label.configure(
            text=f"Click 3+ points around the {kind} area, then press Save zone.",
            fg=COLORS["accent"],
        )

    def _add_zone_point(self, event):
        if not self.drawing_zone or self.frame_size is None:
            return
        if self.displayed_frame_size is None:
            return

        image_width, image_height = self.displayed_frame_size
        offset_x, offset_y = self.displayed_frame_offset
        x = event.x - offset_x
        y = event.y - offset_y
        if not 0 <= x < image_width or not 0 <= y < image_height:
            return

        normalized_point = (x / image_width, y / image_height)
        with self.zones_lock:
            self.zone_points.append(normalized_point)
            point_count = len(self.zone_points)
        self.zone_action_label.configure(
            text=f"{point_count} point(s) added. Click Save zone when done (3+ needed).",
            fg=COLORS["accent"],
        )

    def _undo_zone_point(self):
        with self.zones_lock:
            if self.zone_points:
                self.zone_points.pop()
            point_count = len(self.zone_points)
        self.zone_action_label.configure(
            text=f"{point_count} point(s) remaining in draft.",
            fg=COLORS["muted"],
        )

    def _cancel_zone_drawing(self):
        with self.zones_lock:
            self.drawing_zone = False
            self.zone_points.clear()
        self.video_label.configure(cursor="")
        self.zone_action_label.configure(text="Zone drawing cancelled.", fg=COLORS["muted"])

    def _save_active_zone(self):
        mode = self.zone_mode.get()
        with self.zones_lock:
            points = list(self.zone_points)
            existing = list(self.no_parking_zones if mode == "parking" else self.restricted_zones)

        if len(points) < 3:
            self.zone_action_label.configure(
                text="A zone needs at least 3 points.", fg=COLORS["yellow"]
            )
            return

        prefix = "No Parking Zone" if mode == "parking" else "Restricted Zone"
        path = self.parking_zone_path if mode == "parking" else self.restricted_zone_path
        zone = {"name": f"{prefix} {len(existing) + 1}", "points": points}
        updated = existing + [zone]
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as zone_file:
                json.dump(updated, zone_file, indent=2)
        except OSError as exc:
            self.zone_action_label.configure(text=f"Could not save: {exc}", fg=COLORS["red"])
            self._add_event(f"Could not save zone: {exc}", category="error")
            return

        with self.zones_lock:
            if mode == "parking":
                self.no_parking_zones = updated
                self.parking_detector.reset()
            else:
                self.restricted_zones = updated
                self.event_detector.reset_zone_states()
            self.zone_points.clear()
            self.drawing_zone = False
        self.video_label.configure(cursor="")
        self._refresh_zone_ui()
        self.zone_action_label.configure(text=f"Saved {zone['name']}.", fg=COLORS["green"])
        self._add_event(f"{zone['name']} saved.", category="info")

    def _remove_last_zone(self):
        mode = self.zone_mode.get()
        path = self.parking_zone_path if mode == "parking" else self.restricted_zone_path
        with self.zones_lock:
            zones = self.no_parking_zones if mode == "parking" else self.restricted_zones
            if not zones:
                self.zone_action_label.configure(
                    text="No saved zones in this mode to remove.", fg=COLORS["muted"]
                )
                return
            zone = zones[-1]
            remaining = zones[:-1]

        if not messagebox.askyesno("Remove zone", f"Remove {zone['name']}?", parent=self.root):
            return

        try:
            with path.open("w", encoding="utf-8") as zone_file:
                json.dump(remaining, zone_file, indent=2)
        except OSError as exc:
            self._add_event(f"Could not remove zone: {exc}", category="error")
            return

        with self.zones_lock:
            if mode == "parking":
                self.no_parking_zones = remaining
                self.parking_detector.reset()
            else:
                self.restricted_zones = remaining
                self.event_detector.reset_zone_states()
        self._refresh_zone_ui()
        self.zone_action_label.configure(text=f"Removed {zone['name']}.", fg=COLORS["muted"])
        self._add_event(f"{zone['name']} removed.", category="info")

    def _clear_mode_zones(self):
        mode = self.zone_mode.get()
        label = "no-parking" if mode == "parking" else "restricted"
        path = self.parking_zone_path if mode == "parking" else self.restricted_zone_path
        with self.zones_lock:
            zones = self.no_parking_zones if mode == "parking" else self.restricted_zones
            if not zones:
                return
        if not messagebox.askyesno(
            "Clear zones", f"Remove ALL {label} zones?", parent=self.root
        ):
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as zone_file:
                json.dump([], zone_file)
        except OSError as exc:
            self._add_event(f"Could not clear zones: {exc}", category="error")
            return
        with self.zones_lock:
            if mode == "parking":
                self.no_parking_zones = []
                self.parking_detector.reset()
            else:
                self.restricted_zones = []
                self.event_detector.reset_zone_states()
        self._refresh_zone_ui()
        self.zone_action_label.configure(text=f"Cleared all {label} zones.", fg=COLORS["muted"])
        self._add_event(f"Cleared all {label} zones.", category="info")

    # ------------------------------------------------------------------
    # Camera / Video Stream Lifecycle
    # ------------------------------------------------------------------

    def _toggle_camera(self):
        if self.running:
            self._stop_stream()
        else:
            self._start_stream()

    def _start_stream(self):
        self.running = True
        self.paused = False
        self.stream_started_at = None
        self.motion_streak = 0
        self.motion_active = False
        self.parking_detector.reset()
        self.event_detector.reset_zone_states()
        self.accident_detector.reset()
        self.group_detector = GroupDetector(
            min_group_size=self.summary_settings.get("group_min_size", 2)
        )
        self.start_button.configure(text="■  Stop monitoring", bg=COLORS["red"])
        self.pause_button.configure(text="Pause")
        self.feed_status.configure(text="Connecting to source...", fg=COLORS["yellow"])
        self.live_label.configure(text="●  CONNECTING", fg=COLORS["yellow"])
        self.header_status_pill.configure(
            text="●  CONNECTING", bg=COLORS["yellow_bg"], fg=COLORS["yellow"]
        )
        self.status_values["Connection"].configure(text="Connecting", fg=COLORS["yellow"])
        self._add_event(f"Starting stream from {self.source_label_text}.", category="info")
        threading.Thread(target=self._capture_loop, daemon=True).start()

    def _stop_stream(self):
        self.running = False
        self.stream_started_at = None
        self.camera.release()
        self._stop_summary_recorder()
        self.start_button.configure(text="▶  Start live view", bg=COLORS["accent"])
        self.pause_button.configure(text="Pause")
        self.feed_status.configure(text="Stream stopped", fg=COLORS["muted"])
        self.live_label.configure(text="●  OFFLINE", fg=COLORS["muted"])
        self.source_dot.configure(fg=COLORS["muted"])
        self.header_status_pill.configure(
            text="●  SYSTEM READY", bg=COLORS["green_bg"], fg=COLORS["green"]
        )
        self.status_values["Connection"].configure(text="Offline", fg=COLORS["muted"])
        self.status_values["Resolution / FPS"].configure(text="Auto  •  -- FPS")
        self.status_values["Motion"].configure(text="Waiting", fg=COLORS["muted"])
        self.status_values["Summary"].configure(text="Finalizing", fg=COLORS["yellow"])
        self.parking_detector.reset()
        self.event_detector.reset_zone_states()
        self.accident_detector.reset()
        self.group_detector = GroupDetector(
            min_group_size=self.summary_settings.get("group_min_size", 2)
        )
        self._refresh_zone_ui()
        self._refresh_group_status([])
        self._add_event("Monitoring stopped.", category="info")

    def _toggle_pause(self):
        if not self.running:
            return
        self.paused = not self.paused
        self.pause_button.configure(text="Resume" if self.paused else "Pause")
        self.feed_status.configure(
            text="Stream paused" if self.paused else "Stream active",
            fg=COLORS["yellow"] if self.paused else COLORS["green"],
        )

    def _start_summary_recorder(self):
        try:
            recorder = SegmentGenerator(
                output_directory=self.summary_settings["output_directory"],
                interval_hours=self.summary_settings["interval_hours"],
                daily_merge_enabled=self.summary_settings["daily_merge_enabled"],
                on_result=self._dispatch_summary_result,
            )
            recorder.start()
        except (OSError, RuntimeError, ValueError) as exc:
            self.root.after(0, lambda error=str(exc): self._summary_failed(error))
            return

        self.summary_recorder = recorder
        self.root.after(0, lambda: (
            self.status_values["Summary"].configure(
                text=f"Every {self.summary_settings['interval_hours']}h", fg=COLORS["green"]
            ),
            self._add_event("Interval summary recorder started.", category="info"),
        ))

    def _stop_summary_recorder(self, wait=False):
        recorder = self.summary_recorder
        self.summary_recorder = None
        if recorder is not None:
            recorder.close(wait=wait)

    def _dispatch_summary_result(self, result):
        if self.closing:
            return
        try:
            self.root.after(0, lambda item=result: self._handle_summary_result(item))
        except tk.TclError:
            return

    def _handle_summary_result(self, result):
        if result["type"] == "error":
            self._summary_failed(result["message"])
            return
        if result["type"] == "interval":
            title = "Partial summary saved" if result["partial"] else "Interval summary saved"
            self.status_values["Summary"].configure(text="Interval saved", fg=COLORS["green"])
            details = f"{title}: {result['report_path']}"
            if result["video_path"]:
                details += f" | video: {result['video_path']}"
            self._add_event(details, category="info")
        else:
            self.status_values["Summary"].configure(text="24h merge done", fg=COLORS["green"])
            details = f"24-hour summary generated: {result['report_path']}"
            if result["video_path"]:
                details += f" | video: {result['video_path']}"
            self._add_event(details, category="info")

    def _summary_failed(self, error):
        self.status_values["Summary"].configure(text="Error", fg=COLORS["red"])
        self._add_event(f"Summary failed: {error}", category="error")

    # ------------------------------------------------------------------
    # Main Detection Loop
    # ------------------------------------------------------------------

    def _capture_loop(self):
        if not self.camera.connect():
            if self.running:
                self.root.after(0, self._camera_failed)
            return
        if not self.running:
            self.camera.release()
            return
        self.stream_started_at = time.monotonic()
        source_fps = self.camera.get_source_fps()
        min_frame_interval = (1.0 / source_fps) if self.camera.is_video_file and source_fps > 0 else 0.0

        try:
            if self.detector is None:
                self.detector = ObjectDetector(conf=0.45, iou=0.50)
            self.ai_available = True
        except Exception as exc:
            self.detector = None
            self.ai_available = False
            self.root.after(0, lambda err=type(exc).__name__: self._ai_unavailable(err))

        if not self.running:
            self.camera.release()
            return

        self.root.after(0, lambda: (
            self.feed_status.configure(text="Monitoring active", fg=COLORS["green"]),
            self.live_label.configure(
                text="●  PLAYING" if self.camera.is_video_file else "●  LIVE",
                fg=COLORS["green"],
            ),
            self.source_dot.configure(fg=COLORS["green"]),
            self.header_status_pill.configure(
                text="●  MONITORING LIVE", bg=COLORS["green_bg"], fg=COLORS["green"]
            ),
            self.status_values["Connection"].configure(text="Connected", fg=COLORS["green"]),
            self.status_values["AI engine"].configure(
                text="YOLO Active" if self.ai_available else "Unavailable",
                fg=COLORS["green"] if self.ai_available else COLORS["yellow"],
            ),
            self._refresh_zone_ui(),
            self._add_event(f"Connected to {self.source_label_text}.", category="info"),
        ))
        self._start_summary_recorder()

        frame_count = 0
        fps_start = time.time()
        fps = 0

        while self.running:
            loop_start = time.monotonic()
            if self.paused:
                time.sleep(0.05)
                continue

            frame, timestamp = self.camera.read_frame()
            if frame is None:
                if self.camera.is_video_file and not self.camera.loop_video:
                    self.root.after(0, self._stop_stream)
                    self.root.after(
                        0, lambda: self._add_event("Video playback finished.", category="info")
                    )
                    break
                time.sleep(0.05)
                continue

            # Motion detection
            motion_percentage = 0.0
            motion_now = False
            summary_events = []
            if self.enabled_features["motion"]:
                _, motion_percentage, is_motion = self.motion_detector.detect_motion(frame)
                self.motion_streak = self.motion_streak + 1 if is_motion else 0
                motion_now = self.motion_streak >= 3
                if motion_now != self.motion_active:
                    self.motion_active = motion_now
                    summary_events.append("Motion detected" if motion_now else "Scene clear")
                    self.root.after(
                        0,
                        lambda active=motion_now, pct=motion_percentage: self._update_motion(active, pct),
                    )
            else:
                self.motion_active = False

            # YOLO tracking
            results = None
            if self.detector is not None:
                try:
                    frame, results = self.detector.track_objects(frame)
                except Exception as exc:
                    self.detector = None
                    self.ai_available = False
                    self.root.after(0, lambda err=type(exc).__name__: self._ai_unavailable(err))

            frame_height, frame_width = frame.shape[:2]
            with self.zones_lock:
                parking_zones = list(self.no_parking_zones)
                restricted_zones = list(self.restricted_zones)
                draft_points = list(self.zone_points)
                drawing_zone = self.drawing_zone
                drawing_mode = self.zone_mode.get()

            # 1) Accident Detection
            active_accidents = []
            if self.enabled_features["accidents"] and results is not None:
                active_accidents, accident_events = self.accident_detector.update(
                    results,
                    motion_percentage=motion_percentage,
                    frame_shape=frame.shape,
                )
                for acc_event in accident_events:
                    summary_events.append(
                        f"ACCIDENT ({acc_event['severity']}): {acc_event['accident_type']}"
                    )
                    self._record_and_notify_accident(acc_event)

            # 2) Unauthorized Entry (Person & Animal)
            active_intrusions = []
            if self.enabled_features["unauthorized"] and restricted_zones and results is not None:
                active_intrusions, unauth_events = self.event_detector.detect_unauthorized_entry(
                    results,
                    restricted_zones,
                    include_animals=self.summary_settings.get("detect_animals", True),
                    normalized_zones=True,
                    frame_shape=frame.shape,
                    alert_if_already_inside=True,
                    return_active=True,
                    confirm_frames=3,
                    zone_type_cooldown=10.0,
                )
                for unauth_event in unauth_events:
                    summary_events.append(
                        f"Unauthorized {unauth_event['class_name']} entered {unauth_event['zone']}"
                    )
                    self._record_and_notify_unauthorized(unauth_event)

            # 3) Illegal Parking
            active_parked = {}
            if self.enabled_features["parking"] and parking_zones:
                vehicle_tracks = self._extract_vehicle_tracks(results)
                parking_events = self.parking_detector.update(
                    vehicle_tracks, parking_zones, frame_width, frame_height
                )
                active_parked = self.parking_detector.active_vehicles
                for parking_event in parking_events:
                    summary_events.append(
                        f"Illegal parking: {parking_event['vehicle']} in {parking_event['zone']} "
                        f"for {parking_event['duration_seconds']}s"
                    )
                    self._record_and_notify_parking(parking_event)

            # 4) Group Forming
            active_groups = []
            if self.enabled_features["groups"] and results is not None:
                active_groups, group_events = self.group_detector.update(results)
                for group_event in group_events:
                    summary_events.append(
                        f"Group forming: {group_event['person_count']} people "
                        f"for {group_event['duration']:.1f}s"
                    )
                    self._save_group_event(group_event)

            # Draw zone polygons (semi-transparent tinted fills!)
            self._draw_zones(
                frame,
                parking_zones,
                color=(0, 145, 255),
                fill_alpha=0.14,
                prefix="NO PARKING",
            )
            self._draw_zones(
                frame,
                restricted_zones,
                color=(60, 60, 240),
                fill_alpha=0.14,
                prefix="RESTRICTED",
            )
            if drawing_zone and draft_points:
                self._draw_draft_zone(frame, draft_points, drawing_mode)

            # Draw detector overlays
            self._draw_illegal_parking(frame, active_parked)
            self.event_detector.draw_unauthorized_intrusions(frame, active_intrusions)
            self.accident_detector.draw_accidents(frame, active_accidents)
            self.group_detector.draw_groups(frame, active_groups)

            # HUD header overlay
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (frame_width, 58), (7, 12, 20), -1)
            cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
            cv2.putText(
                frame,
                f"VISION CCTV  |  {self.source_label_text.upper()}",
                (14, 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (238, 243, 248), 1, cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                timestamp.strftime("%Y-%m-%d  %H:%M:%S"),
                (14, 46),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 196, 214), 1, cv2.LINE_AA,
            )

            badge_text = "PLAY" if self.camera.is_video_file else "LIVE"
            cv2.circle(frame, (frame_width - 66, 22), 5, (70, 80, 245), -1, cv2.LINE_AA)
            cv2.putText(
                frame, badge_text, (frame_width - 54, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (238, 243, 248), 1, cv2.LINE_AA,
            )

            # Motion pill at bottom-left
            motion_text = (
                f"MOTION {motion_percentage:.1f}%"
                if motion_now else f"CLEAR {motion_percentage:.1f}%"
            )
            motion_color = (70, 80, 245) if motion_now else (130, 210, 150)
            cv2.putText(
                frame, motion_text, (14, frame_height - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, motion_color, 2, cv2.LINE_AA,
            )

            # Store latest frame for snapshot
            with self.latest_frame_lock:
                self.latest_annotated_frame = frame

            # Summarizer recorder
            if self.summary_recorder is not None:
                try:
                    self.summary_recorder.process_frame(frame, motion_now, timestamp, summary_events)
                except Exception as exc:
                    self._stop_summary_recorder()
                    self.root.after(0, lambda err=str(exc): self._summary_failed(err))

            # Periodic status refresh
            frame_count += 1
            elapsed = time.time() - fps_start
            if elapsed >= 0.75:
                fps = round(frame_count / elapsed)
                frame_count = 0
                fps_start = time.time()
                violating_ids = tuple(
                    tid for tid, info in active_parked.items() if info["alerted"]
                )
                parked_count = len(active_parked)
                intrusion_count = len(active_intrusions)
                accident_count = len(active_accidents)
                groups_snapshot = tuple(active_groups)
                p_cnt, v_cnt, a_cnt = self._count_detected_entities(results)
                self.root.after(
                    0,
                    lambda v=fps, w=frame_width, h=frame_height, pct=motion_percentage,
                    ms=motion_now, vids=violating_ids, pc=parked_count,
                    ic=intrusion_count, ac=accident_count, gr=groups_snapshot,
                    p_c=p_cnt, v_c=v_cnt, a_c=a_cnt: (
                        self.status_values["Resolution / FPS"].configure(text=f"{w}x{h}  •  {v} FPS"),
                        self.status_values["AI engine"].configure(
                            text=f"YOLO · {p_c}P {v_c}V {a_c}A",
                            fg=COLORS["green"],
                        ) if self.ai_available else None,
                        self._refresh_motion_status(ms, pct),
                        self._refresh_parking_status(vids, pc),
                        self._refresh_zone_status(ic),
                        self._refresh_accident_status(ac),
                        self._refresh_group_status(gr),
                    ),
                )

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.root.after(0, lambda img=rgb, tv=timestamp: self._update_frame(img, tv))

            # Pace video file playback near native FPS
            if min_frame_interval > 0:
                spent = time.monotonic() - loop_start
                sleep_time = min_frame_interval - spent
                if sleep_time > 0.002:
                    time.sleep(sleep_time)

    # ------------------------------------------------------------------
    # Drawing Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _count_detected_entities(results):
        if results is None or results.boxes is None:
            return 0, 0, 0
        from backend.analysis.event_detection import ANIMAL_CLASSES
        class_ids = results.boxes.cls.cpu().numpy().astype(int)
        conf_attr = getattr(results.boxes, "conf", None)
        confs = (
            conf_attr.cpu().numpy()
            if conf_attr is not None
            else [1.0] * len(class_ids)
        )
        persons = vehicles = animals = 0
        for class_id, conf in zip(class_ids, confs):
            if float(conf) < 0.45:
                continue
            name = str(results.names[int(class_id)]).lower()
            if name == "person":
                persons += 1
            elif name in VEHICLE_CLASSES:
                vehicles += 1
            elif name in ANIMAL_CLASSES and float(conf) >= 0.55:
                animals += 1
        return persons, vehicles, animals

    def _extract_vehicle_tracks(self, results, min_confidence=0.45):
        if results is None or results.boxes is None or results.boxes.id is None:
            return []

        boxes = results.boxes.xyxy.cpu().numpy()
        track_ids = results.boxes.id.cpu().numpy().astype(int)
        class_ids = results.boxes.cls.cpu().numpy().astype(int)
        conf_attr = getattr(results.boxes, "conf", None)
        confs = (
            conf_attr.cpu().numpy()
            if conf_attr is not None
            else [1.0] * len(track_ids)
        )
        vehicles = []
        for box, track_id, class_id, conf in zip(boxes, track_ids, class_ids, confs):
            if float(conf) < min_confidence:
                continue
            name = results.names[int(class_id)]
            if isinstance(name, str) and name.lower() in VEHICLE_CLASSES:
                x1, y1, x2, y2 = (float(v) for v in box)
                vehicles.append({
                    "track_id": int(track_id),
                    "class_name": name.lower(),
                    "confidence": float(conf),
                    "center": ((x1 + x2) / 2.0, y2),
                    "bbox": (x1, y1, x2, y2),
                })
        return vehicles

    @staticmethod
    def _draw_zones(frame, zones, color, fill_alpha=0.14, prefix="ZONE"):
        if not zones:
            return
        height, width = frame.shape[:2]
        overlay = frame.copy()
        for zone in zones:
            points = np.asarray(
                [(round(x * width), round(y * height)) for x, y in zone["points"]],
                dtype=np.int32,
            )
            if len(points) < 3:
                continue
            cv2.fillPoly(overlay, [points], color)
        cv2.addWeighted(overlay, fill_alpha, frame, 1.0 - fill_alpha, 0, frame)

        for zone in zones:
            points = np.asarray(
                [(round(x * width), round(y * height)) for x, y in zone["points"]],
                dtype=np.int32,
            )
            if len(points) < 3:
                continue
            cv2.polylines(frame, [points], True, color, 2, cv2.LINE_AA)
            label = f"{prefix}: {zone['name']}"
            lx, ly = int(points[0][0]), max(22, int(points[0][1]) - 6)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            cv2.rectangle(frame, (lx, ly - th - 6), (lx + tw + 8, ly + 2), color, -1)
            cv2.putText(
                frame, label, (lx + 4, ly - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA,
            )

    @staticmethod
    def _draw_draft_zone(frame, draft_points, mode):
        height, width = frame.shape[:2]
        color = (0, 165, 255) if mode == "parking" else (80, 80, 255)
        draft = np.asarray(
            [(round(x * width), round(y * height)) for x, y in draft_points],
            dtype=np.int32,
        )
        for point in draft:
            cv2.circle(frame, tuple(point), 6, (80, 230, 120), -1, cv2.LINE_AA)
        if len(draft) > 1:
            cv2.polylines(frame, [draft], False, color, 2, cv2.LINE_AA)

    @staticmethod
    def _draw_illegal_parking(frame, active_parked):
        if not active_parked:
            return
        for info in active_parked.values():
            bbox = info.get("bbox")
            if bbox is None:
                continue
            x1, y1, x2, y2 = (int(v) for v in bbox)
            alerted = info["alerted"]
            parked_for = info["parked_for"]
            dwell = info["dwell_seconds"]
            if alerted:
                color = (50, 50, 245)
                label = f"ILLEGAL PARKING: {info['class_name'].upper()} ({int(parked_for)}s)"
                thickness = 3
            else:
                color = (0, 165, 255)
                label = f"IN NO-PARKING: {parked_for:.0f}/{dwell}s"
                thickness = 2

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
            top = max(th + 8, y1)
            cv2.rectangle(frame, (x1, top - th - 8), (x1 + tw + 10, top), color, -1)
            cv2.putText(
                frame, label, (x1 + 5, top - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA,
            )

    # ------------------------------------------------------------------
    # Event Persistence & Alert Dispatch
    # ------------------------------------------------------------------

    def _play_alert_beep(self):
        if not self.summary_settings.get("sound_alerts", True) or winsound is None:
            return
        now = time.monotonic()
        if now - self._last_beep_time < 3.0:
            return
        self._last_beep_time = now
        try:
            threading.Thread(
                target=lambda: winsound.Beep(950, 180), daemon=True
            ).start()
        except Exception:
            pass

    def _save_security_event_bg(self, event_type, severity, title, details, timestamp, zone=""):
        if self.group_database is None:
            return
        try:
            self.group_database.save_security_event(
                event_type=event_type,
                severity=severity,
                title=title,
                details=details,
                timestamp=timestamp,
                zone=zone,
            )
        except (OSError, sqlite3.Error):
            pass

    def _record_and_notify_accident(self, event):
        details = (
            f"{event['accident_type']} ({event['severity']}, "
            f"{int(round(event['confidence'] * 100))}%) — {', '.join(event['labels'])}"
        )
        self._save_security_event_bg(
            "accident", event["severity"], event["accident_type"], details, event["timestamp"]
        )
        self.root.after(0, lambda e=event, d=details: self._handle_accident_alert(e, d))

    def _handle_accident_alert(self, event, details):
        self.session_counts["accident"] += 1
        self._refresh_kpi_cards()
        self.status_values["Accidents"].configure(text="ALERT!", fg=COLORS["red"])
        self._show_alert_banner(f"⚠  ACCIDENT DETECTED: {details}", bg=COLORS["red_bg"], fg=COLORS["red"])
        self._add_event(details, category="accident")
        self._play_alert_beep()

    def _record_and_notify_unauthorized(self, event):
        label = event["class_name"].title()
        details = f"{label} #{event['track_id']} entered {event['zone']}"
        self._save_security_event_bg(
            "unauthorized_entry",
            "HIGH",
            event["event"],
            details,
            event["timestamp"],
            zone=event["zone"],
        )
        self.root.after(0, lambda e=event, d=details: self._handle_unauthorized_alert(e, d))

    def _handle_unauthorized_alert(self, event, details):
        self.session_counts["unauthorized_entry"] += 1
        self._refresh_kpi_cards()
        self.status_values["Zone entry"].configure(
            text=f"ALERT · {event['class_name'].title()}", fg=COLORS["magenta"]
        )
        self._show_alert_banner(f"⚠  UNAUTHORIZED ENTRY: {details}", bg="#2a1230", fg=COLORS["magenta"])
        self._add_event(details, category="unauthorized_entry")
        self._play_alert_beep()

    def _record_and_notify_parking(self, event):
        details = (
            f"{event['vehicle'].title()} #{event['track_id']} parked in "
            f"{event['zone']} for {event['duration_seconds']}s"
        )
        self._save_security_event_bg(
            "illegal_parking",
            "MEDIUM",
            "Illegal Parking",
            details,
            event["timestamp"],
            zone=event["zone"],
        )
        self.root.after(0, lambda e=event, d=details: self._handle_parking_violation(e, d))

    def _handle_parking_violation(self, event, details):
        self.session_counts["illegal_parking"] += 1
        self._refresh_kpi_cards()
        self.status_values["Parking"].configure(
            text=f"ALERT · ID {event['track_id']}", fg=COLORS["orange"]
        )
        self._show_alert_banner(f"⚠  ILLEGAL PARKING: {details}", bg=COLORS["yellow_bg"], fg=COLORS["orange"])
        self._add_event(details, category="illegal_parking")

    def _save_group_event(self, event):
        details = f"Group #{event['group_id']}: {event['person_count']} people for {event['duration']:.1f}s"
        if self.group_database is None:
            error = self.group_database_error or "Group event database unavailable."
            self.root.after(0, lambda item=event, msg=error: self._handle_group_event(item, msg))
            return
        try:
            self.group_database.save_group_event(event)
            self.group_database.save_security_event(
                "group_forming", "MEDIUM", "Group Forming", details, event["timestamp"]
            )
        except (OSError, sqlite3.Error) as exc:
            self.root.after(0, lambda item=event, err=str(exc): self._handle_group_event(item, err))
        else:
            self.root.after(0, lambda item=event: self._handle_group_event(item))

    def _handle_group_event(self, event, storage_error=None):
        self.session_counts["group_forming"] += 1
        self._refresh_kpi_cards()
        self._add_event(
            f"Group #{event['group_id']}: {event['person_count']} people ({event['duration']:.1f}s)",
            category="group_forming",
        )
        if storage_error:
            self._group_storage_failed(storage_error)

    def _group_storage_failed(self, error):
        self.status_values["Groups"].configure(text="Storage err", fg=COLORS["red"])
        self._add_event(f"DB save failed: {error}", category="error")

    def _show_alert_banner(self, message, bg, fg):
        self.alert_banner.configure(bg=bg)
        self.alert_banner_label.configure(text=message, bg=bg, fg=fg)
        self.alert_banner.pack(fill="x", before=self.video_footer)
        if self._banner_clear_job is not None:
            self.root.after_cancel(self._banner_clear_job)
        self._banner_clear_job = self.root.after(8000, self._hide_alert_banner)

    def _hide_alert_banner(self):
        if self._banner_clear_job is not None:
            self.root.after_cancel(self._banner_clear_job)
            self._banner_clear_job = None
        self.alert_banner.pack_forget()

    # ------------------------------------------------------------------
    # Status Refreshers
    # ------------------------------------------------------------------

    def _refresh_kpi_cards(self):
        for key, lbl in self.kpi_labels.items():
            lbl.configure(text=str(self.session_counts.get(key, 0)))

    def _refresh_accident_status(self, active_count):
        if not self.enabled_features["accidents"]:
            self.status_values["Accidents"].configure(text="Off", fg=COLORS["muted"])
        elif active_count:
            self.status_values["Accidents"].configure(
                text=f"ALERT ({active_count})", fg=COLORS["red"]
            )
            self.detection_state_labels["accidents"].configure(text="ALERT", fg=COLORS["red"])
        else:
            self.status_values["Accidents"].configure(text="Monitoring", fg=COLORS["green"])
            self.detection_state_labels["accidents"].configure(text="Active", fg=COLORS["green"])

    def _refresh_zone_status(self, intrusion_count):
        if not self.enabled_features["unauthorized"]:
            self.status_values["Zone entry"].configure(text="Off", fg=COLORS["muted"])
        elif not self.restricted_zones:
            self.status_values["Zone entry"].configure(text="Setup needed", fg=COLORS["yellow"])
        elif intrusion_count:
            self.status_values["Zone entry"].configure(
                text=f"ALERT ({intrusion_count})", fg=COLORS["magenta"]
            )
            self.detection_state_labels["unauthorized"].configure(
                text="ALERT", fg=COLORS["magenta"]
            )
        else:
            self.status_values["Zone entry"].configure(text="Monitoring", fg=COLORS["green"])
            self.detection_state_labels["unauthorized"].configure(
                text="Active", fg=COLORS["green"]
            )

    def _refresh_parking_status(self, violating_ids, parked_count=0):
        if not self.enabled_features["parking"]:
            self.status_values["Parking"].configure(text="Off", fg=COLORS["muted"])
        elif not self.no_parking_zones:
            self.status_values["Parking"].configure(text="Setup needed", fg=COLORS["yellow"])
        elif not self.ai_available:
            self.status_values["Parking"].configure(text="No AI", fg=COLORS["yellow"])
        elif violating_ids:
            self.status_values["Parking"].configure(
                text=f"ALERT ({len(violating_ids)})", fg=COLORS["red"]
            )
            self.detection_state_labels["parking"].configure(text="ALERT", fg=COLORS["red"])
        elif parked_count:
            self.status_values["Parking"].configure(
                text=f"Counting ({parked_count})", fg=COLORS["orange"]
            )
            self.detection_state_labels["parking"].configure(text="Timer", fg=COLORS["orange"])
        else:
            self.status_values["Parking"].configure(
                text="Monitoring" if self.running else "Ready", fg=COLORS["green"]
            )
            self.detection_state_labels["parking"].configure(text="Active", fg=COLORS["green"])

    def _refresh_group_status(self, active_groups):
        count = len(active_groups)
        confirmed_count = sum(group["confirmed"] for group in active_groups)
        if not self.enabled_features["groups"]:
            state, color = "Off", COLORS["muted"]
        elif not self.running:
            state, color = "Ready", COLORS["muted"]
        elif not self.ai_available:
            state, color = "No AI", COLORS["yellow"]
        elif confirmed_count:
            state, color = "Group formed", COLORS["cyan"]
        elif count:
            state, color = "Gathering", COLORS["yellow"]
        else:
            state, color = "Monitoring", COLORS["green"]

        self.status_values["Groups"].configure(
            text=f"{count} active" if count else state, fg=color
        )
        self.detection_state_labels["groups"].configure(text=state, fg=color)

    def _update_motion(self, active, percentage):
        state = "Detected" if active else "Clear"
        color = COLORS["yellow"] if active else COLORS["green"]
        self.status_values["Motion"].configure(text=f"{state} ({percentage:.1f}%)", fg=color)
        self.feed_status.configure(
            text=f"Motion detected ({percentage:.1f}%)" if active else "Monitoring active — scene clear",
            fg=color,
        )
        self._add_event(
            f"Motion detected ({percentage:.1f}%)" if active else "Scene clear",
            category="motion",
        )

    def _refresh_motion_status(self, active, percentage):
        if not self.enabled_features["motion"]:
            self.status_values["Motion"].configure(text="Off", fg=COLORS["muted"])
            return
        state = "Detected" if active else "Clear"
        color = COLORS["yellow"] if active else COLORS["green"]
        self.status_values["Motion"].configure(text=f"{state} ({percentage:.1f}%)", fg=color)

    def _camera_failed(self):
        self.running = False
        self.stream_started_at = None
        self.start_button.configure(text="▶  Start live view", bg=COLORS["accent"])
        self.feed_status.configure(text="Could not open camera/video source", fg=COLORS["red"])
        self.live_label.configure(text="●  OFFLINE", fg=COLORS["red"])
        self.source_dot.configure(fg=COLORS["red"])
        self.header_status_pill.configure(
            text="●  SOURCE ERROR", bg=COLORS["red_bg"], fg=COLORS["red"]
        )
        self.status_values["Connection"].configure(text="Offline", fg=COLORS["red"])
        self._add_event(f"Failed to connect to {self.source_label_text}.", category="error")
        self.camera.release()

    def _ai_unavailable(self, error):
        self.feed_status.configure(
            text=f"Live view active — AI unavailable ({error})", fg=COLORS["yellow"]
        )
        self.status_values["AI engine"].configure(text="Unavailable", fg=COLORS["yellow"])
        self._refresh_detection_badges()
        self._add_event(f"AI object tracking unavailable ({error}).", category="error")

    # ------------------------------------------------------------------
    # Frame Rendering & Placeholder
    # ------------------------------------------------------------------

    def _on_video_resize(self, _event):
        if not self.running:
            self._draw_placeholder()

    def _draw_placeholder(self):
        width = max(self.video_label.winfo_width(), 1)
        height = max(self.video_label.winfo_height(), 1)
        image = Image.new("RGB", (width, height), (5, 8, 13))
        draw = ImageDraw.Draw(image)
        cx, cy = width // 2, height // 2

        for inset in (0, 22, 44):
            draw.rectangle(
                (cx - 120 - inset, cy - 62 - inset, cx + 120 + inset, cy + 62 + inset),
                outline=(28, 42, 64),
                width=1,
            )
        # Corner crosshairs
        draw.line((cx - 16, cy - 16, cx + 16, cy - 16), fill=(59, 130, 246), width=1)
        draw.text((cx - 64, cy - 6), "NO ACTIVE FEED", fill=(131, 150, 173))
        draw.text(
            (cx - 108, cy + 16),
            "Start Webcam or Open Video File",
            fill=(85, 102, 126),
        )
        self.photo = ImageTk.PhotoImage(image)
        self.video_label.configure(image=self.photo)

    def _update_frame(self, rgb, timestamp):
        if not self.running:
            return
        image = Image.fromarray(rgb)
        label_width = max(self.video_label.winfo_width(), 1)
        label_height = max(self.video_label.winfo_height(), 1)
        image.thumbnail((label_width, label_height), Image.Resampling.LANCZOS)
        self.frame_size = (rgb.shape[1], rgb.shape[0])
        self.displayed_frame_size = image.size
        self.displayed_frame_offset = (
            (label_width - image.width) // 2,
            (label_height - image.height) // 2,
        )
        self.photo = ImageTk.PhotoImage(image)
        self.video_label.configure(image=self.photo)
        self.timestamp_label.configure(text=timestamp.strftime("%d %b %Y  •  %H:%M:%S"))

    def _tick_clock(self):
        if self.closing:
            return
        now = datetime.now().astimezone()
        self.clock_label.configure(text=now.strftime("%d %b %Y  %H:%M:%S %Z"))
        if self.running and self.stream_started_at is not None:
            elapsed = max(0, int(time.monotonic() - self.stream_started_at))
            hours, remainder = divmod(elapsed, 3600)
            minutes, seconds = divmod(remainder, 60)
            color = COLORS["yellow"] if self.paused else COLORS["green"]
            state = "PAUSED" if self.paused else "TIME"
            self.session_elapsed_label.configure(
                text=f"{state}  {hours:02}:{minutes:02}:{seconds:02}", fg=color
            )
        else:
            self.session_elapsed_label.configure(text="TIME  --:--:--", fg=COLORS["muted"])
        self.root.after(1000, self._tick_clock)

    # ------------------------------------------------------------------
    # Event Log Filtering & CSV Export
    # ------------------------------------------------------------------

    def _set_event_filter(self, filter_key):
        self.event_filter = filter_key
        for fk, btn in self.filter_buttons.items():
            active = fk == filter_key
            btn.configure(
                bg=COLORS["accent"] if active else COLORS["panel_light"],
                fg="white" if active else COLORS["muted"],
            )
        self._rerender_event_log()

    def _matches_filter(self, category):
        f = self.event_filter
        if f == "all":
            return True
        if f == "alerts":
            return category in ("accident", "illegal_parking", "unauthorized_entry", "group_forming")
        if f == "parking":
            return category == "illegal_parking"
        if f == "zones":
            return category == "unauthorized_entry"
        if f == "groups":
            return category == "group_forming"
        return True

    def _insert_event_line(self, ts, category, message):
        badge, _ = EVENT_TAG_STYLES.get(category, ("INFO", COLORS["muted"]))
        self.event_list.insert("end", f"{ts} ", "time")
        self.event_list.insert("end", f"[{badge}] ", f"tag_{category}")
        self.event_list.insert("end", f"{message}\n", "msg")

    def _rerender_event_log(self):
        self.event_list.configure(state="normal")
        self.event_list.delete("1.0", "end")
        for ts, cat, msg in self.event_history:
            if self._matches_filter(cat):
                self._insert_event_line(ts, cat, msg)
        self.event_list.see("end")
        self.event_list.configure(state="disabled")

    def _clear_event_log(self):
        self.event_history.clear()
        self.event_list.configure(state="normal")
        self.event_list.delete("1.0", "end")
        self.event_list.configure(state="disabled")

    def _add_event(self, message, category="info"):
        ts = datetime.now().strftime("%H:%M:%S")
        self.event_history.append((ts, category, message))
        if len(self.event_history) > 500:
            self.event_history = self.event_history[-500:]
        if not self._matches_filter(category):
            return
        self.event_list.configure(state="normal")
        self._insert_event_line(ts, category, message)
        self.event_list.see("end")
        self.event_list.configure(state="disabled")

    def _export_events_csv(self):
        if not self.event_history:
            messagebox.showinfo("Export CSV", "No session events to export yet.", parent=self.root)
            return
        file_path = filedialog.asksaveasfilename(
            parent=self.root,
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile=f"cctv_events_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        )
        if not file_path:
            return
        try:
            with open(file_path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["Time", "Category", "Message"])
                writer.writerows(self.event_history)
            self._add_event(f"Exported CSV: {Path(file_path).name}", category="info")
        except OSError as exc:
            messagebox.showerror("Export failed", str(exc), parent=self.root)

    # ------------------------------------------------------------------
    # Recordings & Analytics Pages
    # ------------------------------------------------------------------

    def _open_path_with_os(self, target):
        try:
            if sys.platform.startswith("win"):
                os.startfile(str(target))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(target)])
            else:
                subprocess.Popen(["xdg-open", str(target)])
        except OSError as exc:
            messagebox.showerror("Could not open", str(exc), parent=self.root)

    def _open_summary_folder(self):
        folder = Path(self.summary_settings["output_directory"])
        folder.mkdir(parents=True, exist_ok=True)
        self._open_path_with_os(folder)

    def _open_selected_recording(self):
        selected = self.recordings_tree.selection()
        if not selected:
            return
        path = self._recording_paths.get(selected[0])
        if path and path.exists():
            self._open_path_with_os(path)

    def _refresh_recordings_list(self):
        folder = Path(self.summary_settings["output_directory"])
        self.recordings_path_label.configure(text=f"Folder: {folder}")
        for item in self.recordings_tree.get_children():
            self.recordings_tree.delete(item)
        self._recording_paths.clear()

        if not folder.exists():
            return
        files = sorted(
            (p for p in folder.rglob("*") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for path in files[:300]:
            stat = path.stat()
            size_kb = stat.st_size / 1024.0
            size_str = (
                f"{size_kb / 1024.0:.2f} MB" if size_kb >= 1024 else f"{size_kb:.1f} KB"
            )
            mod_str = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            rel = str(path.relative_to(folder))
            ext = path.suffix.upper().lstrip(".") or "FILE"
            item_id = self.recordings_tree.insert("", "end", values=(rel, ext, size_str, mod_str))
            self._recording_paths[item_id] = path

    def _refresh_analytics_page(self):
        counts = {
            "accident": 0,
            "illegal_parking": 0,
            "unauthorized_entry": 0,
            "group_forming": 0,
        }
        events = []
        if self.group_database is not None:
            try:
                counts = self.group_database.get_event_counts()
                events = self.group_database.get_security_events(limit=200)
            except sqlite3.Error:
                pass

        for key, lbl in self.analytics_kpis.items():
            lbl.configure(text=str(counts.get(key, 0)))

        # Draw horizontal bar chart
        canvas = self.analytics_canvas
        canvas.delete("all")
        canvas.update_idletasks()
        w = max(canvas.winfo_width(), 400)
        bars = [
            ("Accidents", counts.get("accident", 0), COLORS["red"]),
            ("Illegal Parking", counts.get("illegal_parking", 0), COLORS["orange"]),
            ("Zone Entries", counts.get("unauthorized_entry", 0), COLORS["magenta"]),
            ("Group Forming", counts.get("group_forming", 0), COLORS["cyan"]),
        ]
        max_val = max([val for _, val, _ in bars] + [1])
        label_w = 120
        right_pad = 60
        bar_area = max(80, w - label_w - right_pad)
        y = 14
        for label, value, color in bars:
            canvas.create_text(
                0, y + 8, text=label, fill=COLORS["text_soft"],
                font=("Segoe UI", 9), anchor="w",
            )
            canvas.create_rectangle(
                label_w, y, label_w + bar_area, y + 16,
                fill=COLORS["panel_light"], outline="",
            )
            fill_w = int((value / max_val) * bar_area) if value > 0 else 0
            if fill_w > 0:
                canvas.create_rectangle(
                    label_w, y, label_w + max(4, fill_w), y + 16,
                    fill=color, outline="",
                )
            canvas.create_text(
                label_w + bar_area + 10, y + 8, text=str(value),
                fill=COLORS["text"], font=("Segoe UI", 9, "bold"), anchor="w",
            )
            y += 26

        for item in self.analytics_tree.get_children():
            self.analytics_tree.delete(item)
        for ev in events:
            self.analytics_tree.insert(
                "", "end",
                values=(
                    ev["timestamp"],
                    ev["event_type"],
                    ev["severity"],
                    ev["title"],
                    ev["zone"] or "—",
                    ev["details"],
                ),
            )

    def _export_db_csv(self):
        if self.group_database is None:
            messagebox.showinfo("Export CSV", "Database unavailable.", parent=self.root)
            return
        events = self.group_database.get_security_events(limit=5000)
        if not events:
            messagebox.showinfo("Export CSV", "No recorded events in database yet.", parent=self.root)
            return
        file_path = filedialog.asksaveasfilename(
            parent=self.root,
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile=f"cctv_security_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        )
        if not file_path:
            return
        try:
            with open(file_path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["Timestamp", "Type", "Severity", "Title", "Zone", "Details"])
                for ev in events:
                    writer.writerow([
                        ev["timestamp"], ev["event_type"], ev["severity"],
                        ev["title"], ev["zone"], ev["details"],
                    ])
            messagebox.showinfo("Export complete", f"Saved to {file_path}", parent=self.root)
        except OSError as exc:
            messagebox.showerror("Export failed", str(exc), parent=self.root)

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def _on_close(self):
        self.closing = True
        self.running = False
        self.stream_started_at = None
        self.camera.release()
        self._stop_summary_recorder(wait=True)
        self.root.destroy()


def main():
    root = tk.Tk()
    CCTVDesktopApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
