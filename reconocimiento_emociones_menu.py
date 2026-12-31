"""Menú único para capturar datos, entrenar y reconocer emociones.

Dependencias: pip install opencv-contrib-python numpy
Ejecución:    python reconocimiento_emociones_menu.py
"""

from __future__ import annotations

import base64
import gc
import json
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np


APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "Data"
MODEL_PATH = APP_DIR / "modelo_emociones_lbph.yml"
LABELS_PATH = APP_DIR / "etiquetas_emociones.json"
EMOTIONS = ("Enojo", "Felicidad", "Sorpresa", "Tristeza")
EMOTION_COLORS = {
    "Enojo": (50, 70, 230),
    "Felicidad": (45, 190, 105),
    "Sorpresa": (20, 190, 245),
    "Tristeza": (220, 130, 55),
    "No identificada": (145, 155, 170),
}
EMOTION_EMOJIS = {
    "Enojo": "😠",
    "Felicidad": "😊",
    "Sorpresa": "😲",
    "Tristeza": "😢",
    "No identificada": "❔",
}
EMOJI_FILES = {
    "Enojo": "enojo.jpeg",
    "Felicidad": "felicidad.jpeg",
    "Sorpresa": "sorpresa.jpeg",
    "Tristeza": "tristeza.jpeg",
}
FACE_SIZE = (150, 150)
SAMPLES_PER_SESSION = 50
MIN_TRAIN_SAMPLES_PER_EMOTION = 10
MAX_TRAIN_SAMPLES_PER_EMOTION = 60
MAX_SAVED_SAMPLES_PER_EMOTION = 180
MAX_TRAINING_IMAGE_BYTES = 1_000_000
CAPTURE_INTERVAL = 0.45
CAMERA_RESOLUTIONS = {
    "640 × 480": (640, 480),
    "1280 × 720": (1280, 720),
    "1920 × 1080": (1920, 1080),
}
FRAME_INTERVAL_MS = 50
UNKNOWN_THRESHOLD = 60.0

COLORS = {
    "bg": "#0b1220",
    "panel": "#111c2e",
    "panel2": "#17243a",
    "border": "#263750",
    "text": "#edf3fb",
    "muted": "#9aabc2",
    "blue": "#3478f6",
    "blue_hover": "#2866d7",
    "green": "#21b686",
    "red": "#d84b58",
}


def face_module_available() -> bool:
    return hasattr(cv2, "face") and hasattr(cv2.face, "LBPHFaceRecognizer_create")


def load_face_detector() -> cv2.CascadeClassifier:
    path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(path))
    if detector.empty():
        raise RuntimeError("No se pudo cargar el detector de rostros de OpenCV.")
    return detector


def read_image_unicode(path: Path, flags: int) -> np.ndarray | None:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, flags) if data.size else None
    except (OSError, cv2.error):
        return None


def write_jpeg(path: Path, image: np.ndarray) -> bool:
    try:
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            return False
        path.write_bytes(data.tobytes())
        return True
    except (OSError, cv2.error):
        return False


def emotion_counts() -> dict[str, int]:
    counts = {}
    for emotion in EMOTIONS:
        folder = DATA_DIR / emotion
        counts[emotion] = sum(
            1 for item in folder.iterdir()
            if item.is_file() and item.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ) if folder.exists() else 0
    return counts


def normalize_face(gray: np.ndarray, rect: tuple[int, int, int, int]) -> np.ndarray | None:
    x, y, w, h = rect
    mx, my = int(w * 0.10), int(h * 0.10)
    x1, y1 = max(0, x - mx), max(0, y - my)
    x2, y2 = min(gray.shape[1], x + w + mx), min(gray.shape[0], y + h + my)
    crop = gray[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    crop = cv2.resize(crop, FACE_SIZE, interpolation=cv2.INTER_CUBIC)
    return cv2.equalizeHist(crop)


def collect_training_data():
    counts = emotion_counts()
    missing = [name for name, count in counts.items() if count < MIN_TRAIN_SAMPLES_PER_EMOTION]
    if missing:
        detail = ", ".join(f"{name}: {counts[name]}/{MIN_TRAIN_SAMPLES_PER_EMOTION}" for name in missing)
        raise ValueError(f"Faltan muestras para entrenar las cuatro emociones.\n{detail}")

    faces: list[np.ndarray] = []
    labels: list[int] = []
    used_counts: dict[str, int] = {}
    for label, emotion in enumerate(EMOTIONS):
        folder = DATA_DIR / emotion
        paths = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if len(paths) > MAX_TRAIN_SAMPLES_PER_EMOTION:
            indices = np.linspace(0, len(paths) - 1, MAX_TRAIN_SAMPLES_PER_EMOTION, dtype=np.int64)
            paths = [paths[int(i)] for i in indices]

        valid = 0
        for path in paths:
            try:
                if path.stat().st_size > MAX_TRAINING_IMAGE_BYTES:
                    continue
            except OSError:
                continue
            image = read_image_unicode(path, cv2.IMREAD_GRAYSCALE)
            if image is None or image.size == 0:
                continue
            if image.shape[::-1] != FACE_SIZE:
                image = cv2.resize(image, FACE_SIZE, interpolation=cv2.INTER_CUBIC)
            faces.append(cv2.equalizeHist(image))
            labels.append(label)
            valid += 1
        if valid < MIN_TRAIN_SAMPLES_PER_EMOTION:
            raise ValueError(f"Solo hay {valid} imágenes válidas de {emotion}; se requieren al menos {MIN_TRAIN_SAMPLES_PER_EMOTION}.")
        used_counts[emotion] = valid

    return faces, np.asarray(labels, dtype=np.int32), used_counts


def train_emotion_model():
    if not face_module_available():
        raise RuntimeError(
            "OpenCV no incluye cv2.face. Instala las dependencias con:\n"
            "pip install opencv-contrib-python numpy"
        )
    faces, labels, used_counts = collect_training_data()
    recognizer = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
    recognizer.train(faces, labels)
    del faces, labels
    gc.collect()

    temporary_model = APP_DIR / "modelo_emociones.tmp.yml"
    try:
        recognizer.write(str(temporary_model))
        temporary_model.replace(MODEL_PATH)
    finally:
        if temporary_model.exists():
            temporary_model.unlink()

    temporary_labels = APP_DIR / "etiquetas_emociones.tmp.json"
    try:
        temporary_labels.write_text(
            json.dumps({str(i): emotion for i, emotion in enumerate(EMOTIONS)}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_labels.replace(LABELS_PATH)
    finally:
        if temporary_labels.exists():
            temporary_labels.unlink()
    return recognizer, {i: emotion for i, emotion in enumerate(EMOTIONS)}, used_counts


def load_emotion_model():
    if not face_module_available():
        raise RuntimeError("Falta cv2.face. Instala opencv-contrib-python y numpy.")
    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        raise FileNotFoundError("No hay un modelo entrenado. Captura al menos 10 muestras de cada emoción y entrena.")
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(MODEL_PATH))
    raw = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    labels = {int(key): str(value) for key, value in raw.items()}
    if set(labels.values()) != set(EMOTIONS):
        raise ValueError("El archivo de etiquetas no coincide con las emociones del proyecto. Vuelve a entrenar.")
    return recognizer, labels


class EmotionApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Reconocimiento de emociones | Proyecto 7")
        self.geometry("1240x850")
        self.minsize(1020, 740)
        self.configure(bg=COLORS["bg"])

        self.detector = load_face_detector()
        self.emotion_icons = self._load_emotion_icons()
        self.camera: cv2.VideoCapture | None = None
        self.camera_after: str | None = None
        self.camera_mode: str | None = None
        self.capture_active = False
        self.model_training = False
        self.model = None
        self.labels: dict[int, str] = {}
        self.preview_image: tk.PhotoImage | None = None
        self.current_page = "Reconocer"
        self.emotion_var = tk.StringVar(value=EMOTIONS[0])
        self.mirror_var = tk.BooleanVar(value=True)
        self.camera_index_var = tk.StringVar(value="0")
        self.camera_resolution_var = tk.StringVar(value="640 × 480")
        self.brightness_var = tk.DoubleVar(value=0)
        self.brightness_text_var = tk.StringVar(value="0")
        self.brightness_var.trace_add("write", self._brightness_changed)
        self.threshold_var = tk.DoubleVar(value=UNKNOWN_THRESHOLD)
        self.status_var = tk.StringVar(value="Listo para reconocer")
        self.name_count_var = tk.StringVar(value="")
        self.session_count = 0
        self.session_target = SAMPLES_PER_SESSION
        self.last_capture_time = 0.0
        self.next_file_number = 1
        self.stable_emotions: list[str] = []

        self._setup_styles()
        self._build_shell()
        self.show_page("Reconocer")
        self.protocol("WM_DELETE_WINDOW", self.close_app)

    def _setup_styles(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TProgressbar", troughcolor=COLORS["panel2"], background=COLORS["green"], bordercolor=COLORS["panel2"], lightcolor=COLORS["green"], darkcolor=COLORS["green"])
        style.configure("Dark.TCombobox", fieldbackground=COLORS["panel2"], background=COLORS["panel2"], foreground=COLORS["text"], arrowcolor=COLORS["text"], padding=7)
        style.map("Dark.TCombobox", fieldbackground=[("readonly", COLORS["panel2"])], foreground=[("readonly", COLORS["text"])])

    def _load_emotion_icons(self):
        """Carga los cuatro emojis una sola vez para no releerlos en cada frame."""
        icons = {}
        for emotion, filename in EMOJI_FILES.items():
            path = APP_DIR / "Emojis" / filename
            image = read_image_unicode(path, cv2.IMREAD_COLOR)
            if image is None:
                continue
            image = cv2.resize(image, (104, 104), interpolation=cv2.INTER_AREA)
            ok, encoded = cv2.imencode(".png", image)
            if ok:
                icons[emotion] = tk.PhotoImage(data=base64.b64encode(encoded.tobytes()).decode("ascii"))
        return icons

    def _build_shell(self):
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        self.sidebar = tk.Frame(self, bg=COLORS["panel"], width=218)
        self.sidebar.grid(row=0, column=0, sticky="nsw")
        self.sidebar.grid_propagate(False)
        brand = tk.Frame(self.sidebar, bg=COLORS["panel"])
        brand.pack(fill="x", padx=20, pady=(24, 26))
        tk.Label(brand, text="VISION", bg=COLORS["panel"], fg=COLORS["blue"], font=("Segoe UI", 10, "bold")).pack(anchor="w")
        tk.Label(brand, text="Reconocimiento\nde emociones", bg=COLORS["panel"], fg=COLORS["text"], font=("Segoe UI", 16, "bold"), justify="left").pack(anchor="w", pady=(4, 0))

        self.nav_buttons = {}
        for title, glyph in [("Reconocer", "◉"), ("Capturar datos", "+"), ("Entrenamiento", "↻")]:
            button = tk.Button(
                self.sidebar, text=f"  {glyph}    {title}", anchor="w", relief="flat", bd=0,
                padx=14, pady=11, cursor="hand2", font=("Segoe UI", 10),
                command=lambda page=title: self.show_page(page),
            )
            button.pack(fill="x", padx=12, pady=3)
            self.nav_buttons[title] = button
        tk.Frame(self.sidebar, bg=COLORS["panel"]).pack(fill="both", expand=True)
        tk.Label(self.sidebar, text="PROYECTO 07  ·  LBPH", bg=COLORS["panel"], fg=COLORS["muted"], font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=20, pady=(0, 18))

        self.main = tk.Frame(self, bg=COLORS["bg"])
        self.main.grid(row=0, column=1, sticky="nsew")
        self.main.rowconfigure(1, weight=1)
        self.main.columnconfigure(0, weight=1)
        header = tk.Frame(self.main, bg=COLORS["bg"], height=76)
        header.grid(row=0, column=0, sticky="ew", padx=28)
        header.grid_propagate(False)
        self.page_title = tk.Label(header, text="", bg=COLORS["bg"], fg=COLORS["text"], font=("Segoe UI", 20, "bold"))
        self.page_title.pack(side="left", pady=19)
        self._button(header, "Cerrar", self.close_app, tone="danger", compact=True).pack(side="right", pady=18)
        tk.Label(header, textvariable=self.status_var, bg=COLORS["bg"], fg=COLORS["muted"], font=("Segoe UI", 9)).pack(side="right", padx=16, pady=20)

        self.content = tk.Frame(self.main, bg=COLORS["bg"])
        self.content.grid(row=1, column=0, sticky="nsew", padx=28, pady=(0, 22))
        self.content.rowconfigure(0, weight=1)
        self.content.columnconfigure(0, weight=1)
        footer = tk.Frame(self.main, bg=COLORS["panel"], height=35)
        footer.grid(row=2, column=0, sticky="ew")
        footer.grid_propagate(False)
        tk.Label(footer, text="Datos y modelos guardados localmente en este proyecto", bg=COLORS["panel"], fg=COLORS["muted"], font=("Segoe UI", 8)).pack(side="left", padx=28, pady=9)

    def _button(self, parent, text, command, tone="neutral", compact=False):
        bg = COLORS["blue"] if tone == "primary" else COLORS["red"] if tone == "danger" else COLORS["panel2"]
        active = COLORS["blue_hover"] if tone == "primary" else COLORS["red"] if tone == "danger" else COLORS["border"]
        return tk.Button(parent, text=text, command=command, relief="flat", bd=0, cursor="hand2", bg=bg, fg=COLORS["text"], activebackground=active, activeforeground=COLORS["text"], font=("Segoe UI", 9 if compact else 10, "bold"), padx=14 if compact else 16, pady=7 if compact else 10)

    def _card(self, parent):
        return tk.Frame(parent, bg=COLORS["panel"], highlightbackground=COLORS["border"], highlightthickness=1)

    def _label(self, parent, text, size=10, color=None, bold=False, **kwargs):
        return tk.Label(parent, text=text, bg=COLORS["panel"], fg=color or COLORS["text"], font=("Segoe UI", size, "bold" if bold else "normal"), **kwargs)

    def show_page(self, page: str):
        if self.current_page == "Capturar datos" and self.capture_active:
            self.capture_active = False
        self.stop_camera()
        self.preview_image = None
        if page != "Reconocer":
            self.model = None
            self.labels = {}
        self.current_page = page
        if not self.model_training:
            self.status_var.set("Listo para reconocer" if page == "Reconocer" else "Selecciona una emoción para capturar" if page == "Capturar datos" else "Revisa los datos antes de entrenar")
        for child in self.content.winfo_children():
            child.destroy()
        for name, button in self.nav_buttons.items():
            active = name == page
            button.configure(bg=COLORS["blue"] if active else COLORS["panel"], fg=COLORS["text"] if active else COLORS["muted"], activebackground=COLORS["blue_hover"] if active else COLORS["panel2"])
        self.page_title.configure(text=page)
        if page == "Reconocer":
            self._recognition_page()
        elif page == "Capturar datos":
            self._capture_page()
        else:
            self._training_page()

    def _video_layout(self, title: str):
        self.content.columnconfigure(0, weight=1)
        self.content.columnconfigure(1, minsize=295, weight=0)
        self.content.rowconfigure(0, weight=1)
        preview = self._card(self.content)
        preview.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        preview.rowconfigure(1, weight=1)
        preview.columnconfigure(0, weight=1)
        self._label(preview, title, size=12, bold=True).grid(row=0, column=0, sticky="w", padx=16, pady=(13, 8))
        display = tk.Label(preview, text="Vista previa\n\nInicia la cámara o abre una fotografía", bg="#070d18", fg=COLORS["muted"], font=("Segoe UI", 12), justify="center")
        display.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 12))
        side = self._card(self.content)
        side.grid(row=0, column=1, sticky="nsew")
        return display, side

    def _add_camera_controls(self, parent):
        self._label(parent, "Webcam", size=11, bold=True).pack(anchor="w", padx=16, pady=(8, 3))
        camera_row = tk.Frame(parent, bg=COLORS["panel"])
        camera_row.pack(fill="x", padx=16, pady=(0, 6))
        self._label(camera_row, "Dispositivo", color=COLORS["muted"]).pack(side="left")
        ttk.Combobox(
            camera_row, textvariable=self.camera_index_var,
            values=("0", "1", "2", "3", "4"), state="readonly", width=5,
            style="Dark.TCombobox",
        ).pack(side="right")
        self._label(parent, "Resolución solicitada", color=COLORS["muted"]).pack(anchor="w", padx=16, pady=(2, 3))
        ttk.Combobox(
            parent, textvariable=self.camera_resolution_var,
            values=tuple(CAMERA_RESOLUTIONS), state="readonly", style="Dark.TCombobox",
        ).pack(fill="x", padx=16, pady=(0, 5))
        brightness_row = tk.Frame(parent, bg=COLORS["panel"])
        brightness_row.pack(fill="x", padx=16, pady=(0, 2))
        self._label(brightness_row, "Brillo", color=COLORS["muted"]).pack(side="left")
        tk.Label(
            brightness_row, textvariable=self.brightness_text_var,
            bg=COLORS["panel"], fg=COLORS["text"], font=("Segoe UI", 9, "bold"),
        ).pack(side="right")
        ttk.Scale(parent, from_=-100, to=100, variable=self.brightness_var).pack(fill="x", padx=16, pady=(0, 4))
        self._label(parent, "0 es neutro; el brillo se ajusta en la vista de cámara.", size=8, color=COLORS["muted"], wraplength=250, justify="left").pack(anchor="w", padx=16, pady=(0, 5))

    def _brightness_changed(self, *_args):
        self.brightness_text_var.set(str(int(round(self.brightness_var.get()))))

    def _recognition_page(self):
        display, side = self._video_layout("Vista de reconocimiento")
        self.recognition_display = display
        self._label(side, "Modo", size=12, bold=True).pack(anchor="w", padx=16, pady=(15, 9))
        row = tk.Frame(side, bg=COLORS["panel"])
        row.pack(fill="x", padx=14)
        self._button(row, "Tiempo real", lambda: self.start_camera("recognition"), tone="primary", compact=True).pack(side="left", fill="x", expand=True, padx=(0, 4))
        self._button(row, "Elegir foto", self.open_photo, compact=True).pack(side="left", fill="x", expand=True, padx=(4, 0))
        self._button(side, "Detener cámara", self.stop_camera, compact=True).pack(fill="x", padx=14, pady=(8, 14))
        self._label(side, "Ajustes", size=12, bold=True).pack(anchor="w", padx=16, pady=(4, 8))
        tk.Checkbutton(side, text="Vista espejo", variable=self.mirror_var, bg=COLORS["panel"], fg=COLORS["text"], activebackground=COLORS["panel"], activeforeground=COLORS["text"], selectcolor=COLORS["panel2"], font=("Segoe UI", 9)).pack(anchor="w", padx=13)
        self._add_camera_controls(side)
        self._label(side, "Umbral LBPH (menor = más estricto)", color=COLORS["muted"], wraplength=250, justify="left").pack(anchor="w", padx=16, pady=(12, 2))
        ttk.Scale(side, from_=35, to=100, variable=self.threshold_var).pack(fill="x", padx=16, pady=(2, 12))
        tk.Frame(side, bg=COLORS["border"], height=1).pack(fill="x", padx=14, pady=5)
        self.emotion_summary = self._label(side, "Emociones: Enojo, Felicidad, Sorpresa y Tristeza", color=COLORS["muted"], wraplength=250, justify="left")
        self.emotion_summary.pack(anchor="w", padx=16, pady=(10, 12))
        self.recognition_emoji_label = tk.Label(side, bg=COLORS["panel"], fg=COLORS["muted"], font=("Segoe UI Emoji", 48), text=EMOTION_EMOJIS["No identificada"])
        self.recognition_emoji_label.pack(pady=(4, 0))
        self.recognition_emotion_label = self._label(side, "Esperando detección", size=12, bold=True)
        self.recognition_emotion_label.pack(pady=(0, 14))

    def _capture_page(self):
        display, side = self._video_layout("Captura guiada")
        self.capture_display = display
        self.session_count = 0
        self.session_target = SAMPLES_PER_SESSION
        self._label(side, "Capturar emoción", size=12, bold=True).pack(anchor="w", padx=16, pady=(15, 5))
        self._label(side, "Selecciona la expresión que vas a representar ante la cámara.", color=COLORS["muted"], wraplength=250, justify="left").pack(anchor="w", padx=16, pady=(0, 10))
        self.emotion_selector = ttk.Combobox(side, textvariable=self.emotion_var, values=EMOTIONS, state="readonly", style="Dark.TCombobox")
        self.emotion_selector.pack(fill="x", padx=16)
        self.emotion_selector.bind("<<ComboboxSelected>>", self._emotion_changed)
        self.emotion_count_label = self._label(side, "", color=COLORS["muted"], wraplength=250, justify="left")
        self.emotion_count_label.pack(anchor="w", padx=16, pady=(8, 0))
        emoji_row = tk.Frame(side, bg=COLORS["panel"])
        emoji_row.pack(fill="x", padx=16, pady=(8, 0))
        self.capture_emoji_label = tk.Label(emoji_row, bg=COLORS["panel"], fg=COLORS["text"], font=("Segoe UI Emoji", 38))
        self.capture_emoji_label.pack(side="left")
        self.capture_emotion_label = self._label(emoji_row, "", size=12, bold=True)
        self.capture_emotion_label.pack(side="left", padx=(10, 0))
        self._label(side, "Muestras de esta sesión", color=COLORS["muted"]).pack(anchor="w", padx=16, pady=(14, 3))
        self.session_label = self._label(side, "0 / 50", size=18, color=COLORS["blue"], bold=True)
        self.session_label.pack(anchor="w", padx=16)
        self.capture_progress = ttk.Progressbar(side, maximum=SAMPLES_PER_SESSION, mode="determinate")
        self.capture_progress.pack(fill="x", padx=16, pady=(8, 10))
        self._label(side, "Mantén una sola cara visible, buena iluminación y haz la expresión de la emoción elegida.", color=COLORS["muted"], wraplength=250, justify="left").pack(anchor="w", padx=16, pady=(0, 12))
        self.start_capture_button = self._button(side, "Iniciar captura", self.begin_capture, tone="primary")
        self.start_capture_button.pack(fill="x", padx=14, pady=4)
        self.finish_capture_button = self._button(side, "Finalizar y entrenar", self.finish_capture, compact=True)
        self.finish_capture_button.pack(fill="x", padx=14, pady=4)
        self.finish_capture_button.configure(state="disabled")
        self.stop_capture_button = self._button(side, "Detener captura", self.cancel_capture, compact=True)
        self.stop_capture_button.pack(fill="x", padx=14, pady=(4, 10))
        self.stop_capture_button.configure(state="disabled")
        tk.Checkbutton(side, text="Vista espejo", variable=self.mirror_var, bg=COLORS["panel"], fg=COLORS["text"], activebackground=COLORS["panel"], activeforeground=COLORS["text"], selectcolor=COLORS["panel2"], font=("Segoe UI", 9)).pack(anchor="w", padx=13, pady=(2, 10))
        self._add_camera_controls(side)
        self._emotion_changed()

    def _emotion_changed(self, _event=None):
        if not hasattr(self, "emotion_count_label") or not self.emotion_count_label.winfo_exists():
            return
        counts = emotion_counts()
        emotion = self.emotion_var.get()
        remaining = MAX_SAVED_SAMPLES_PER_EMOTION - counts[emotion]
        self._set_capture_emotion(emotion)
        self.emotion_count_label.configure(text=f"{counts[emotion]} muestras guardadas. La nueva captura se añadirá a {emotion}.")
        if not self.capture_active:
            self.session_count = 0
            self.session_target = min(SAMPLES_PER_SESSION, max(0, remaining))
            self.session_label.configure(text=f"0 / {self.session_target}")
            self.capture_progress.configure(maximum=max(1, self.session_target), value=0)

    def _set_capture_emotion(self, emotion: str):
        if not hasattr(self, "capture_emoji_label") or not self.capture_emoji_label.winfo_exists():
            return
        icon = self.emotion_icons.get(emotion)
        self.capture_emoji_label.configure(image=icon, text="" if icon else EMOTION_EMOJIS.get(emotion, "🙂"))
        self.capture_emoji_label.image = icon
        self.capture_emotion_label.configure(text=emotion, fg="#%02x%02x%02x" % tuple(reversed(EMOTION_COLORS[emotion])))

    def _set_recognition_emotion(self, emotion: str):
        if not hasattr(self, "recognition_emoji_label") or not self.recognition_emoji_label.winfo_exists():
            return
        icon = self.emotion_icons.get(emotion)
        self.recognition_emoji_label.configure(image=icon, text="" if icon else EMOTION_EMOJIS.get(emotion, "❔"))
        self.recognition_emoji_label.image = icon
        self.recognition_emotion_label.configure(text=emotion)

    def begin_capture(self):
        if self.model_training:
            messagebox.showinfo("Entrenamiento en curso", "Espera a que termine el entrenamiento.", parent=self)
            return
        emotion = self.emotion_var.get()
        counts = emotion_counts()
        remaining = MAX_SAVED_SAMPLES_PER_EMOTION - counts[emotion]
        if remaining <= 0:
            messagebox.showinfo("Límite de muestras", f"{emotion} ya tiene {MAX_SAVED_SAMPLES_PER_EMOTION} imágenes guardadas. No se borrará ninguna.", parent=self)
            return
        self.session_count = 0
        self.session_target = min(SAMPLES_PER_SESSION, remaining)
        self.session_label.configure(text=f"0 / {self.session_target}")
        self.capture_progress.configure(maximum=self.session_target, value=0)
        self.next_file_number = counts[emotion] + 1
        self.capture_active = True
        self.last_capture_time = 0.0
        self.start_capture_button.configure(state="disabled")
        self.finish_capture_button.configure(state="normal")
        self.stop_capture_button.configure(state="normal")
        self.emotion_selector.configure(state="disabled")
        self.status_var.set(f"Capturando: {emotion}")
        self.start_camera("capture")

    def finish_capture(self):
        self.capture_active = False
        self.stop_camera()
        self.start_capture_button.configure(state="normal")
        self.finish_capture_button.configure(state="disabled")
        self.stop_capture_button.configure(state="disabled")
        self.emotion_selector.configure(state="readonly")
        saved_count = emotion_counts()[self.emotion_var.get()]
        self.emotion_count_label.configure(text=f"{saved_count} muestras guardadas. Las capturas nuevas se añaden a {self.emotion_var.get()}.")
        if self.session_count == 0:
            self.status_var.set("No se capturaron muestras")
            messagebox.showinfo("Sin muestras", "No se detectó un rostro válido. Acércate a la cámara y vuelve a intentar.", parent=self)
            return
        counts = emotion_counts()
        missing = [name for name in EMOTIONS if counts[name] < MIN_TRAIN_SAMPLES_PER_EMOTION]
        if missing:
            detail = ", ".join(f"{name} ({counts[name]}/{MIN_TRAIN_SAMPLES_PER_EMOTION})" for name in missing)
            self.status_var.set("Captura guardada; faltan emociones para entrenar")
            messagebox.showinfo("Datos guardados", f"Se guardaron {self.session_count} muestras de {self.emotion_var.get()}.\n\nPara entrenar faltan al menos {MIN_TRAIN_SAMPLES_PER_EMOTION} muestras en: {detail}.", parent=self)
            return
        self._train_async(f"Se guardaron {self.session_count} muestras nuevas de {self.emotion_var.get()}.")

    def cancel_capture(self):
        self.capture_active = False
        self.stop_camera()
        self.start_capture_button.configure(state="normal")
        self.finish_capture_button.configure(state="disabled")
        self.stop_capture_button.configure(state="disabled")
        self.emotion_selector.configure(state="readonly")
        self.status_var.set("Captura detenida; las muestras guardadas se conservaron")
        self._emotion_changed()

    def _training_page(self):
        root = tk.Frame(self.content, bg=COLORS["bg"])
        root.grid(sticky="nsew")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        summary = self._card(root)
        summary.grid(row=0, column=0, sticky="ew")
        self._label(summary, "Entrenamiento LBPH", size=15, bold=True).pack(anchor="w", padx=22, pady=(18, 6))
        self._label(summary, f"Se necesitan al menos {MIN_TRAIN_SAMPLES_PER_EMOTION} muestras de cada emoción. Para cuidar memoria se usan hasta {MAX_TRAIN_SAMPLES_PER_EMOTION} por categoría.", color=COLORS["muted"], wraplength=820, justify="left").pack(anchor="w", padx=22, pady=(0, 13))
        self.train_button = self._button(summary, "Entrenar modelo", self._train_async, tone="primary")
        self.train_button.configure(command=lambda: self._train_async("Entrenamiento manual completado."))
        self.train_button.pack(anchor="w", padx=22, pady=(0, 18))
        self.training_status = self._card(root)
        self.training_status.grid(row=1, column=0, sticky="nsew", pady=(16, 0))
        self._refresh_training_status()

    def _refresh_training_status(self):
        if not hasattr(self, "training_status") or not self.training_status.winfo_exists():
            return
        for child in self.training_status.winfo_children():
            child.destroy()
        counts = emotion_counts()
        ready = all(counts[name] >= MIN_TRAIN_SAMPLES_PER_EMOTION for name in EMOTIONS)
        self._label(self.training_status, "Estado del conjunto de datos", size=12, bold=True).pack(anchor="w", padx=18, pady=(15, 10))
        for emotion in EMOTIONS:
            row = tk.Frame(self.training_status, bg=COLORS["panel"])
            row.pack(fill="x", padx=18, pady=5)
            color = "#%02x%02x%02x" % tuple(reversed(EMOTION_COLORS[emotion]))
            self._label(row, emotion, color=color, bold=True).pack(side="left")
            self._label(row, f"{counts[emotion]} muestras", color=COLORS["muted"]).pack(side="right")
        note = "Listo para entrenar las cuatro emociones." if ready else f"Completa al menos {MIN_TRAIN_SAMPLES_PER_EMOTION} muestras por emoción."
        self._label(self.training_status, note, color=COLORS["green"] if ready else COLORS["muted"]).pack(anchor="w", padx=18, pady=(14, 16))
        if hasattr(self, "train_button") and self.train_button.winfo_exists():
            self.train_button.configure(state="normal" if ready and not self.model_training else "disabled")

    def _train_async(self, message=""):
        if self.model_training or self.capture_active:
            return
        self.model_training = True
        self.model = None
        self.labels = {}
        self.status_var.set("Ordenando datos y entrenando…")
        if hasattr(self, "start_capture_button") and self.start_capture_button.winfo_exists():
            self.start_capture_button.configure(state="disabled")
        if hasattr(self, "emotion_selector") and self.emotion_selector.winfo_exists():
            self.emotion_selector.configure(state="disabled")
        if hasattr(self, "train_button") and self.train_button.winfo_exists():
            self.train_button.configure(state="disabled")

        def worker():
            try:
                model, labels, counts = train_emotion_model()
                self.after(0, lambda: self._training_done(model, labels, counts, message))
            except Exception as exc:
                self.after(0, lambda error=str(exc): self._training_failed(error))

        threading.Thread(target=worker, daemon=True).start()

    def _training_done(self, model, labels, counts, message):
        self.model_training = False
        self.model, self.labels = model, labels
        self.status_var.set("Modelo de emociones actualizado")
        self._restore_capture_controls()
        if self.current_page == "Entrenamiento":
            self._refresh_training_status()
        details = "\n".join(f"• {emotion}: {count} muestras" for emotion, count in counts.items())
        self._refresh_capture_counts()
        messagebox.showinfo("Entrenamiento completado", f"{message}\n\nMuestras usadas: {sum(counts.values())}\n\n{details}", parent=self)

    def _training_failed(self, error: str):
        self.model_training = False
        self.status_var.set("No se pudo completar el entrenamiento")
        self._restore_capture_controls()
        if self.current_page == "Entrenamiento":
            self._refresh_training_status()
        messagebox.showerror("Error de entrenamiento", error, parent=self)

    def _restore_capture_controls(self):
        if hasattr(self, "start_capture_button") and self.start_capture_button.winfo_exists() and not self.capture_active:
            self.start_capture_button.configure(state="normal")
        if hasattr(self, "emotion_selector") and self.emotion_selector.winfo_exists() and not self.capture_active:
            self.emotion_selector.configure(state="readonly")

    def _refresh_capture_counts(self):
        if hasattr(self, "emotion_count_label") and self.emotion_count_label.winfo_exists():
            self._emotion_changed()

    def open_photo(self):
        path = filedialog.askopenfilename(parent=self, title="Seleccionar fotografía", filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.bmp"), ("Todos los archivos", "*.*")])
        if not path:
            return
        try:
            self.model, self.labels = load_emotion_model()
        except Exception as exc:
            messagebox.showerror("Modelo no disponible", str(exc), parent=self)
            return
        try:
            if Path(path).stat().st_size > 25_000_000:
                messagebox.showerror("Imagen demasiado grande", "Selecciona una imagen de menos de 25 MB.", parent=self)
                return
        except OSError:
            messagebox.showerror("Imagen no disponible", "Verifica que el archivo siga en esa ubicación.", parent=self)
            return
        image = read_image_unicode(Path(path), cv2.IMREAD_REDUCED_COLOR_4)
        if image is None:
            messagebox.showerror("Imagen no válida", "No se pudo abrir la fotografía seleccionada.", parent=self)
            return
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(65, 65))
        results = []
        for rect in faces:
            face = normalize_face(gray, tuple(map(int, rect)))
            if face is None:
                continue
            label, distance = self.model.predict(face)
            emotion = self.labels.get(label, "No identificada")
            known = emotion in EMOTIONS and distance <= self.threshold_var.get()
            name = emotion if known else "No identificada"
            color = EMOTION_COLORS[name]
            x, y, w, h = map(int, rect)
            cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
            cv2.putText(image, f"{name}  {distance:.0f}", (x, max(24, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
            results.append(name)
        self.status_var.set("No se detectaron rostros en la fotografía" if not results else "Resultado: " + ", ".join(results))
        self._set_recognition_emotion(results[0] if results else "No identificada")
        self._show_frame(self.recognition_display, image)

    def start_camera(self, mode: str):
        self.stop_camera()
        if mode == "recognition":
            try:
                self.model, self.labels = load_emotion_model()
            except Exception as exc:
                messagebox.showerror("Modelo no disponible", str(exc), parent=self)
                return
        try:
            camera_index = int(self.camera_index_var.get())
        except ValueError:
            camera_index = 0
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            cap.release()
            if mode == "capture":
                self._capture_camera_failed()
            messagebox.showerror("Cámara no disponible", f"No se pudo abrir la cámara {camera_index}. Comprueba el dispositivo y cierra otras aplicaciones que puedan estar usándola.", parent=self)
            return
        requested_width, requested_height = CAMERA_RESOLUTIONS[self.camera_resolution_var.get()]
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, requested_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, requested_height)
        self.camera = cap
        self.camera_mode = mode
        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.status_var.set(f"Cámara activa · {actual_width} × {actual_height}" if mode == "recognition" else f"Capturando {self.emotion_var.get()} · {actual_width} × {actual_height}")
        self._camera_tick()

    def _capture_camera_failed(self):
        self.capture_active = False
        self.start_capture_button.configure(state="normal")
        self.finish_capture_button.configure(state="disabled")
        self.stop_capture_button.configure(state="disabled")
        self.emotion_selector.configure(state="readonly")

    def stop_camera(self):
        if self.camera_after is not None:
            try:
                self.after_cancel(self.camera_after)
            except tk.TclError:
                pass
            self.camera_after = None
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        self.camera_mode = None

    def _camera_tick(self):
        if self.camera is None or self.camera_mode is None:
            return
        ok, frame = self.camera.read()
        if not ok:
            self.stop_camera()
            if self.capture_active:
                self._capture_camera_failed()
            self.status_var.set("No se recibió imagen de la cámara")
            return
        frame = cv2.convertScaleAbs(frame, alpha=1.0, beta=int(round(self.brightness_var.get())))
        if self.mirror_var.get():
            frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(65, 65))
        mode = self.camera_mode
        if mode == "recognition":
            self._recognize_frame(frame, gray, faces)
        else:
            self._capture_frame(frame, gray, faces)
        if self.camera is not None and self.camera_mode is not None:
            self.camera_after = self.after(FRAME_INTERVAL_MS, self._camera_tick)

    def _recognize_frame(self, frame, gray, faces):
        predictions = []
        for rect in faces:
            face = normalize_face(gray, tuple(map(int, rect)))
            if face is None or self.model is None:
                continue
            label, distance = self.model.predict(face)
            emotion = self.labels.get(label, "No identificada")
            name = emotion if emotion in EMOTIONS and distance <= self.threshold_var.get() else "No identificada"
            self.stable_emotions.append(name)
            self.stable_emotions = self.stable_emotions[-7:]
            stable = max(set(self.stable_emotions), key=self.stable_emotions.count)
            color = EMOTION_COLORS[stable]
            x, y, w, h = map(int, rect)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{stable}  {distance:.0f}", (x, max(24, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
            predictions.append(stable)
        self.status_var.set("Cámara activa" if not predictions else "Emoción: " + ", ".join(predictions))
        self._set_recognition_emotion(predictions[0] if predictions else "No identificada")
        self._show_frame(self.recognition_display, frame)

    def _capture_frame(self, frame, gray, faces):
        if len(faces) == 1:
            rect = max(faces, key=lambda item: int(item[2]) * int(item[3]))
            x, y, w, h = map(int, rect)
            ready = w * h >= 6_000
            color = EMOTION_COLORS[self.emotion_var.get()] if ready else (0, 190, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{self.emotion_var.get()}  {self.session_count}/{self.session_target}", (x, max(24, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
            if ready and time.monotonic() - self.last_capture_time >= CAPTURE_INTERVAL:
                face = normalize_face(gray, (x, y, w, h))
                if face is not None:
                    folder = DATA_DIR / self.emotion_var.get()
                    folder.mkdir(parents=True, exist_ok=True)
                    path = folder / f"muestra_{self.next_file_number:05d}.jpg"
                    while path.exists():
                        self.next_file_number += 1
                        if self.next_file_number > MAX_SAVED_SAMPLES_PER_EMOTION:
                            self.finish_capture()
                            return
                        path = folder / f"muestra_{self.next_file_number:05d}.jpg"
                    if write_jpeg(path, face):
                        self.next_file_number += 1
                        self.session_count += 1
                        self.last_capture_time = time.monotonic()
                        self.session_label.configure(text=f"{self.session_count} / {self.session_target}")
                        self.capture_progress.configure(value=self.session_count)
                        self.status_var.set(f"{self.emotion_var.get()}: {self.session_count}/{self.session_target} muestras")
                        if self.session_count >= self.session_target:
                            self.after(0, self.finish_capture)
                    else:
                        self.status_var.set("No se pudo guardar la muestra; revisa permisos y espacio en disco")
            elif not ready:
                self.status_var.set("Rostro detectado: acércate un poco a la cámara")
        elif len(faces) == 0:
            cv2.putText(frame, "Ubica tu rostro frente a la cámara", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 230, 245), 2, cv2.LINE_AA)
            self.status_var.set("No se detecta un rostro; mejora la luz y mira a la cámara")
        else:
            self.status_var.set("Deja solo un rostro frente a la cámara para capturar")
            for x, y, w, h in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 80, 240), 2)
        self._show_frame(self.capture_display, frame)

    def _show_frame(self, label, frame):
        width, height = max(label.winfo_width(), 320), max(label.winfo_height(), 240)
        h, w = frame.shape[:2]
        scale = min((width - 10) / w, (height - 10) / h)
        resized = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".png", resized)
        if not ok:
            return
        image = tk.PhotoImage(data=base64.b64encode(encoded.tobytes()).decode("ascii"))
        label.configure(image=image, text="", compound="center")
        label.image = image
        self.preview_image = image

    def close_app(self):
        self.capture_active = False
        self.stop_camera()
        self.model = None
        self.labels.clear()
        self.preview_image = None
        self.destroy()


if __name__ == "__main__":
    try:
        app = EmotionApp()
        app.mainloop()
    except Exception as error:
        try:
            messagebox.showerror("No se pudo iniciar", str(error))
        except tk.TclError:
            print(error)
