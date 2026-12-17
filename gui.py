"""
gui.py
======
Tkinter graphical user interface of the mini project
"Cataract Detection from Eye Images Using Digital Image Processing".

Features
    * upload an eye image from the computer
    * show the original image and the processed image side by side
    * "Enhance Image" applies the noise removal + CLAHE enhancement
    * "Detect Cataract" runs the complete pipeline and the trained classifier
    * shows the predicted class (NORMAL EYE / CATARACT DETECTED) and, when the
      model supports it, the confidence score
    * clear the screen and exit
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import cv2
from PIL import Image, ImageTk

import config
import model as model_lib
from preprocessing import ImageValidationError, run_pipeline

# --------------------------------------------------------------------------- #
# Theme
# --------------------------------------------------------------------------- #
BG_COLOR = "#e9eef5"
CARD_COLOR = "#ffffff"
BORDER_COLOR = "#c3d0e0"
HEADER_COLOR = "#17324d"
HEADER_TEXT = "#ffffff"
HEADER_SUBTITLE = "#a9c4dd"
TEXT_COLOR = "#1f2d3d"
MUTED_COLOR = "#63768a"
PANEL_COLOR = "#132b3f"
NORMAL_COLOR = "#1b7f4b"
CATARACT_COLOR = "#c0392b"
IDLE_COLOR = "#63768a"

TITLE_FONT = ("Segoe UI", 21, "bold")
SUBTITLE_FONT = ("Segoe UI", 10)
CARD_TITLE_FONT = ("Segoe UI", 11, "bold")
BUTTON_FONT = ("Segoe UI", 10, "bold")
RESULT_FONT = ("Segoe UI", 20, "bold")
INFO_FONT = ("Segoe UI", 9)
MONO_FONT = ("Consolas", 9)

PANEL_SIZE = (300, 300)


class CataractApp:
    """Main window of the application."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Cataract Detection from Eye Images")
        self.root.configure(bg=BG_COLOR)
        self.root.geometry("1120x760")
        self.root.minsize(1000, 660)

        # ---------------------------------------------------------- state
        self.processed = None          # ProcessedImage of the loaded image
        self.image_path: Path | None = None
        self.bundle: dict | None = None
        self._photos: dict[str, ImageTk.PhotoImage] = {}

        self.status_var = tk.StringVar(value="Ready. Click 'Upload Image' to select an eye photograph.")
        self.result_var = tk.StringVar(value="NOT ANALYSED YET")
        self.confidence_var = tk.StringVar(value="Confidence: -")
        self.info_var = tk.StringVar(value="Steps 1-6 (pre-processing) run as soon as an image is loaded.")
        self.model_var = tk.StringVar(value=model_lib.model_status()[1])

        # ---------------------------------------------------------- layout
        # The status bar is packed before the body so that it always keeps
        # its space, even on small screens.
        self._build_header()
        self._build_status_bar()
        self._build_body()

    # ------------------------------------------------------------------ #
    # Widget builders
    # ------------------------------------------------------------------ #
    def _build_header(self) -> None:
        header = tk.Frame(self.root, bg=HEADER_COLOR)
        header.pack(fill="x")

        inner = tk.Frame(header, bg=HEADER_COLOR)
        inner.pack(fill="x", padx=22, pady=12)

        tk.Label(inner, text="Cataract Detection from Eye Images",
                 font=TITLE_FONT, bg=HEADER_COLOR, fg=HEADER_TEXT).pack(anchor="w")
        tk.Label(inner,
                 text="Digital Image Processing mini project  |  "
                      "Normal Eye  vs  Cataract Detected  |  educational prototype only",
                 font=SUBTITLE_FONT, bg=HEADER_COLOR, fg=HEADER_SUBTITLE).pack(anchor="w")

    def _build_body(self) -> None:
        body = tk.Frame(self.root, bg=BG_COLOR)
        body.pack(fill="both", expand=True, padx=16, pady=14)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        left = tk.Frame(body, bg=BG_COLOR)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))

        right = tk.Frame(body, bg=BG_COLOR)
        right.grid(row=0, column=1, sticky="nsew")

        self._build_image_area(left)
        self._build_control_area(right)

    def _make_card(self, parent: tk.Frame, title: str) -> tuple[tk.Frame, tk.Frame]:
        """A white card with a title bar; returns (card frame, inner frame)."""
        card = tk.Frame(parent, bg=CARD_COLOR, highlightbackground=BORDER_COLOR,
                        highlightthickness=1, bd=0)
        tk.Label(card, text=title, font=CARD_TITLE_FONT, bg=CARD_COLOR,
                 fg=TEXT_COLOR).pack(anchor="w", padx=12, pady=(9, 4))
        inner = tk.Frame(card, bg=CARD_COLOR)
        inner.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        return card, inner

    def _build_image_area(self, parent: tk.Frame) -> None:
        parent.columnconfigure(0, weight=1, uniform="img")
        parent.columnconfigure(1, weight=1, uniform="img")

        # --- original image ------------------------------------------------
        original_card, original_inner = self._make_card(parent, "Original Image")
        original_card.grid(row=0, column=0, sticky="n", padx=(0, 7))
        original_holder, self.original_panel = self._make_image_panel(original_inner, "No image loaded")
        original_holder.pack()

        # --- processed image ----------------------------------------------
        processed_card, processed_inner = self._make_card(parent, "Processed Image")
        processed_card.grid(row=0, column=1, sticky="n", padx=(7, 0))
        processed_holder, self.processed_panel = self._make_image_panel(processed_inner, "No image loaded")
        processed_holder.pack()

        # --- pipeline explanation -----------------------------------------
        steps_card, steps_inner = self._make_card(parent, "Digital Image Processing steps used")
        steps_card.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(14, 0))
        steps_text = (
            "1. Image acquisition   2. Resizing (256 x 256, aspect ratio kept)   "
            "3. Grayscale conversion   4. Noise removal (Gaussian + Median)\n"
            "5. Enhancement (CLAHE)   6. Segmentation (Hough / Otsu / centre crop)   "
            "7. Feature extraction (intensity, GLCM texture, colour)   8. Classification (Random Forest)"
        )
        tk.Label(steps_inner, text=steps_text, font=INFO_FONT, bg=CARD_COLOR,
                 fg=MUTED_COLOR, justify="left", wraplength=620).pack(anchor="w")

    def _make_image_panel(self, parent: tk.Frame, placeholder: str) -> tuple[tk.Frame, tk.Label]:
        """Fixed size container (keeps the layout stable) + the label that
        receives the picture."""
        holder = tk.Frame(parent, width=PANEL_SIZE[0], height=PANEL_SIZE[1], bg=PANEL_COLOR)
        holder.pack_propagate(False)
        label = tk.Label(holder, text=placeholder, bg=PANEL_COLOR, fg="#7d94a8",
                         font=INFO_FONT)
        label.pack(fill="both", expand=True)
        return holder, label

    def _make_button(self, parent: tk.Frame, text: str, command, colour: str,
                     hover: str) -> tk.Button:
        return tk.Button(parent, text=text, command=command, font=BUTTON_FONT,
                         bg=colour, fg="#ffffff", activebackground=hover,
                         activeforeground="#ffffff", relief="flat", bd=0,
                         cursor="hand2", padx=14, pady=10)

    def _build_control_area(self, parent: tk.Frame) -> None:
        # --- control card --------------------------------------------------
        control_card, control_inner = self._make_card(parent, "Controls")
        control_card.pack(fill="x")
        control_inner.columnconfigure(0, weight=1)
        control_inner.columnconfigure(1, weight=1)

        self.upload_button = self._make_button(
            control_inner, "Upload Image", self.choose_image, "#2f6f9f", "#3d84ba")
        self.upload_button.grid(row=0, column=0, sticky="ew", padx=(0, 6), pady=4)

        self.enhance_button = self._make_button(
            control_inner, "Enhance Image", self.enhance_image, "#12806f", "#17a08a")
        self.enhance_button.grid(row=0, column=1, sticky="ew", padx=(6, 0), pady=4)

        self.detect_button = self._make_button(
            control_inner, "Detect Cataract", self.detect_cataract, "#8e44ad", "#a55fc4")
        self.detect_button.grid(row=1, column=0, columnspan=2, sticky="ew", pady=4)

        self.clear_button = self._make_button(
            control_inner, "Clear Image", self.clear_image, "#5b6b7c", "#74869a")
        self.clear_button.grid(row=2, column=0, sticky="ew", padx=(0, 6), pady=4)

        self.exit_button = self._make_button(
            control_inner, "Exit", self.exit_application, "#a93226", "#c0453a")
        self.exit_button.grid(row=2, column=1, sticky="ew", padx=(6, 0), pady=4)

        for button in (self.enhance_button, self.detect_button, self.clear_button):
            button.configure(state="disabled", bg="#9aa8b6", activebackground="#9aa8b6",
                             cursor="arrow")

        # --- model status --------------------------------------------------
        tk.Label(control_inner, textvariable=self.model_var, font=INFO_FONT,
                 bg=CARD_COLOR, fg=MUTED_COLOR, wraplength=330, justify="left").grid(
            row=3, column=0, columnspan=2, sticky="w", pady=(8, 0))

        # --- result card ---------------------------------------------------
        result_card, result_inner = self._make_card(parent, "Prediction Result")
        result_card.pack(fill="both", expand=True, pady=(14, 0))

        self.result_label = tk.Label(result_inner, textvariable=self.result_var,
                                     font=RESULT_FONT, bg=CARD_COLOR, fg=IDLE_COLOR,
                                     wraplength=330, justify="center")
        self.result_label.pack(fill="x", pady=(6, 2))

        tk.Label(result_inner, textvariable=self.confidence_var, font=("Segoe UI", 12, "bold"),
                 bg=CARD_COLOR, fg=TEXT_COLOR).pack()

        tk.Label(result_inner, textvariable=self.info_var, font=INFO_FONT, bg=CARD_COLOR,
                 fg=MUTED_COLOR, wraplength=330, justify="left").pack(anchor="w", pady=(8, 6))

        tk.Label(result_inner, text="Extracted feature values (step 7)",
                 font=CARD_TITLE_FONT, bg=CARD_COLOR, fg=TEXT_COLOR).pack(anchor="w")

        feature_frame = tk.Frame(result_inner, bg=CARD_COLOR)
        feature_frame.pack(fill="both", expand=True, pady=(4, 0))

        self.feature_text = tk.Text(feature_frame, height=7, width=34, font=MONO_FONT,
                                    bg="#f6f8fb", fg=TEXT_COLOR, relief="flat",
                                    highlightbackground=BORDER_COLOR, highlightthickness=1,
                                    wrap="none", state="disabled")
        scrollbar = tk.Scrollbar(feature_frame, command=self.feature_text.yview)
        self.feature_text.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.feature_text.pack(side="left", fill="both", expand=True)

    def _build_status_bar(self) -> None:
        bar = tk.Frame(self.root, bg="#d7e0ec")
        bar.pack(fill="x", side="bottom")
        tk.Label(bar, textvariable=self.status_var, font=INFO_FONT, bg="#d7e0ec",
                 fg="#33475b", anchor="w").pack(fill="x", padx=16, pady=5)

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _to_photo(self, image, size: tuple[int, int]) -> ImageTk.PhotoImage:
        """Convert an OpenCV image into a Tk photo, centred on a dark canvas."""
        if image.ndim == 2:
            rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        pil_image = Image.fromarray(rgb)
        width, height = pil_image.size
        scale = min(size[0] / width, size[1] / height)
        new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
        pil_image = pil_image.resize(new_size, Image.LANCZOS)

        canvas = Image.new("RGB", size, PANEL_COLOR)
        canvas.paste(pil_image, ((size[0] - new_size[0]) // 2,
                                 (size[1] - new_size[1]) // 2))
        return ImageTk.PhotoImage(canvas)

    def _show_on_panel(self, panel: tk.Label, key: str, image) -> None:
        photo = self._to_photo(image, PANEL_SIZE)
        self._photos[key] = photo                  # keep a reference (Tk requirement)
        panel.configure(image=photo, text="")

    def _clear_panel(self, panel: tk.Label, key: str, placeholder: str) -> None:
        self._photos.pop(key, None)
        panel.configure(image="", text=placeholder)

    def _set_buttons_enabled(self, enabled: bool) -> None:
        for button in (self.enhance_button, self.detect_button, self.clear_button):
            if enabled:
                colours = {
                    self.enhance_button: ("#12806f", "#17a08a"),
                    self.detect_button: ("#8e44ad", "#a55fc4"),
                    self.clear_button: ("#5b6b7c", "#74869a"),
                }
                bg, hover = colours[button]
                button.configure(state="normal", bg=bg, activebackground=hover, cursor="hand2")
            else:
                button.configure(state="disabled", bg="#9aa8b6",
                                 activebackground="#9aa8b6", cursor="arrow")

    def _set_result(self, text: str, colour: str, confidence: float | None = None,
                    probabilities: dict | None = None) -> None:
        self.result_var.set(text)
        self.result_label.configure(fg=colour)

        if confidence is None:
            self.confidence_var.set("Confidence: not available for this model")
            return

        detail = f"Confidence: {confidence * 100:.1f} %"
        if probabilities:
            names = config.CLASS_LABELS
            breakdown = "  |  ".join(
                f"{names.get(label, label).split()[0]} {value * 100:.1f} %"
                for label, value in sorted(probabilities.items())
            )
            detail += f"\n{breakdown}"
        self.confidence_var.set(detail)

    def _show_features(self, features: dict[str, float]) -> None:
        lines = [f"{name:<24} {value:>10.4f}" for name, value in features.items()]
        self.feature_text.configure(state="normal")
        self.feature_text.delete("1.0", "end")
        self.feature_text.insert("1.0", "\n".join(lines))
        self.feature_text.configure(state="disabled")

    def _clear_features(self) -> None:
        self.feature_text.configure(state="normal")
        self.feature_text.delete("1.0", "end")
        self.feature_text.configure(state="disabled")

    # ------------------------------------------------------------------ #
    # Actions
    # ------------------------------------------------------------------ #
    def choose_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Select an eye image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        self.load_image(path)

    def load_image(self, path: str | Path) -> None:
        """Run steps 1-6 of the pipeline and display the results."""
        self.status_var.set("Processing image ...")
        self.root.update_idletasks()

        try:
            processed = run_pipeline(path)
        except ImageValidationError as error:
            messagebox.showerror("Invalid image", str(error))
            self._reset_result_only()
            self.status_var.set("The selected file is not a suitable eye image.")
            return
        except Exception as error:                          # noqa: BLE001
            messagebox.showerror("Unexpected error",
                                 f"The image could not be processed.\n\n"
                                 f"{type(error).__name__}: {error}")
            self._reset_result_only()
            self.status_var.set("Processing failed.")
            return

        self.processed = processed
        self.image_path = Path(path)

        self._show_on_panel(self.original_panel, "original", processed.original)
        self._show_on_panel(self.processed_panel, "processed", processed.steps["denoised"])
        self._set_buttons_enabled(True)
        self._clear_features()
        self._reset_result_only()

        self.info_var.set(
            f"File: {self.image_path.name}\n"
            f"Segmentation: {processed.segmentation.method}\n"
            f"Region of interest: centre {processed.segmentation.center}, "
            f"radius {processed.segmentation.radius} px "
            f"({processed.roi_pixels.size} pixels)\n"
            "Processed panel currently shows step 4 (noise removal)."
        )
        self.status_var.set(
            "Image loaded (acquisition, resizing, grayscale, noise removal, enhancement, "
            "segmentation). Use 'Enhance Image' or 'Detect Cataract'."
        )

    def enhance_image(self) -> None:
        if self.processed is None:
            messagebox.showwarning("No image", "Please upload an eye image first.")
            return

        self._show_on_panel(self.processed_panel, "processed", self.processed.steps["enhanced"])
        self.info_var.set(
            f"Enhancement: CLAHE (clip limit {config.CLAHE_CLIP_LIMIT}, "
            f"tile grid {config.CLAHE_TILE_GRID[0]} x {config.CLAHE_TILE_GRID[1]}).\n"
            f"Segmentation: {self.processed.segmentation.method}\n"
            "Processed panel shows step 5 (enhanced grayscale)."
        )
        self.status_var.set(
            "Histogram based enhancement applied: the cloudy lens area and its edge "
            "information are now easier to see."
        )

    def detect_cataract(self) -> None:
        if self.processed is None:
            messagebox.showwarning("No image", "Please upload an eye image first.")
            return

        # --- load the trained model only once ---------------------------
        if self.bundle is None:
            self.status_var.set("Loading the trained model ...")
            self.root.update_idletasks()
            try:
                self.bundle = model_lib.load_bundle()
            except model_lib.ModelNotFoundError as error:
                messagebox.showerror("Trained model not found", str(error))
                self.model_var.set(model_lib.model_status()[1])
                self.status_var.set("No trained model available - train the model first.")
                return

        self.status_var.set("Extracting features and classifying ...")
        self.root.update_idletasks()

        try:
            prediction = model_lib.predict(self.bundle, self.processed)
        except Exception as error:                          # noqa: BLE001
            messagebox.showerror("Prediction failed",
                                 f"{type(error).__name__}: {error}")
            self.status_var.set("Prediction failed.")
            return

        # --- display -----------------------------------------------------
        self._show_on_panel(self.processed_panel, "processed",
                            self.processed.steps["segmented"])

        colour = NORMAL_COLOR if prediction["class_id"] == config.CLASS_NORMAL else CATARACT_COLOR
        self._set_result(prediction["label"], colour, prediction["confidence"],
                         prediction["probabilities"])
        self._show_features(prediction["features"])

        probabilities = prediction["probabilities"]
        probability_text = ", ".join(
            f"{config.CLASS_LABELS.get(label, label)} {value * 100:.1f} %"
            for label, value in sorted(probabilities.items())
        ) or "not available"

        metrics = self.bundle.get("metrics", {})
        self.info_var.set(
            f"Class probabilities: {probability_text}\n"
            f"Feature vector: {len(prediction['features'])} features from step 7\n"
            f"Segmentation: {self.processed.segmentation.method}\n"
            f"Model: Random Forest, test accuracy "
            f"{metrics.get('accuracy', 0) * 100:.1f} % "
            f"(trained with {metrics.get('n_samples', '?')} images)\n"
            "Processed panel shows step 6 (segmented region of interest).\n\n"
            "Reminder: educational prototype only - not a medical diagnosis."
        )
        self.status_var.set(
            f"Result: {prediction['label']}  |  "
            + (f"confidence {prediction['confidence'] * 100:.1f} %"
               if prediction["confidence"] is not None else "confidence not available")
        )

    def clear_image(self) -> None:
        self.processed = None
        self.image_path = None
        self._clear_panel(self.original_panel, "original", "No image loaded")
        self._clear_panel(self.processed_panel, "processed", "No image loaded")
        self._set_buttons_enabled(False)
        self._clear_features()
        self._reset_result_only()
        self.info_var.set("Steps 1-6 (pre-processing) run as soon as an image is loaded.")
        self.status_var.set("Ready. Click 'Upload Image' to select an eye photograph.")

    def _reset_result_only(self) -> None:
        self.result_var.set("NOT ANALYSED YET")
        self.result_label.configure(fg=IDLE_COLOR)
        self.confidence_var.set("Confidence: -")

    def exit_application(self) -> None:
        if messagebox.askyesno("Exit", "Close the Cataract Detection application?"):
            self.root.destroy()


def main() -> None:
    root = tk.Tk()
    CataractApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
