"""Fruit Spoilage Detection: Tkinter desktop app.

Shows a live webcam feed (or a loaded image), then runs two Keras models:
1. a gate model that rejects images that are not fruit (people, drawings),
2. a classifier that predicts one of 8 fresh/rotten fruit classes.

Usage:
    python app.py                       # default camera 0, models in ./models
    python app.py --camera 1            # use an external webcam
    python app.py --gate-model PATH --fruit-model PATH
"""

import argparse
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

IMG_SIZE = 224
PREVIEW_SIZE = 280
FRAME_DELAY_MS = 15

# Gate model: these output indexes mean "not a fruit".
NOT_FRUIT_INDEXES = {0, 5}

FRUIT_CLASSES = [
    "Fresh apple", "Fresh banana", "Fresh grape", "Fresh orange",
    "Rotten apple", "Rotten banana", "Rotten grape", "Rotten orange",
]


def preprocess(bgr_image):
    """Resize to the model input size and scale pixels to [0, 1]."""
    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE))
    return np.expand_dims(resized.astype("float32") / 255.0, axis=0)


def to_tk_image(bgr_image):
    rgb = cv2.cvtColor(cv2.resize(bgr_image, (PREVIEW_SIZE, PREVIEW_SIZE)), cv2.COLOR_BGR2RGB)
    return ImageTk.PhotoImage(Image.fromarray(rgb))


class FruitSpoilageApp:
    def __init__(self, root, gate_model, fruit_model, camera_index):
        self.root = root
        self.gate_model = gate_model
        self.fruit_model = fruit_model
        self.camera_index = camera_index
        self.cap = None
        self.current_frame = None
        self.selected_image = None

        root.title("Fruit Spoilage Detection")
        root.geometry("640x720")

        tk.Label(root, text="Fruit Spoilage Detection", font=("Helvetica", 22, "bold")).pack(pady=16)

        self.preview = tk.Label(root, bd=2, relief="solid", width=PREVIEW_SIZE, height=PREVIEW_SIZE)
        self.preview.pack()

        self.result = tk.Label(root, text="", font=("Helvetica", 16))
        self.result.pack(pady=12)

        buttons = ttk.Frame(root)
        buttons.pack(pady=8)
        self.capture_btn = ttk.Button(buttons, text="Capture", command=self.capture)
        self.retake_btn = ttk.Button(buttons, text="Retake", command=self.start_camera, state=tk.DISABLED)
        self.load_btn = ttk.Button(buttons, text="Load image", command=self.load_image)
        self.process_btn = ttk.Button(buttons, text="Process", command=self.process, state=tk.DISABLED)
        for btn in (self.capture_btn, self.retake_btn, self.load_btn, self.process_btn):
            btn.pack(side=tk.LEFT, padx=6, ipadx=8, ipady=4)

        root.protocol("WM_DELETE_WINDOW", self.close)
        self.start_camera()

    # Camera -------------------------------------------------------------
    def start_camera(self):
        self.stop_camera()
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            self.cap = None
            self.capture_btn.config(state=tk.DISABLED)
            self.result.config(text=f"No camera at index {self.camera_index}. Use 'Load image'.", fg="gray")
            return
        self.capture_btn.config(state=tk.NORMAL)
        self.retake_btn.config(state=tk.DISABLED)
        self.process_btn.config(state=tk.DISABLED)
        self.result.config(text="")
        self.update_feed()

    def stop_camera(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def update_feed(self):
        if self.cap is None:
            return
        ok, frame = self.cap.read()
        if ok:
            self.current_frame = frame
            self.show(frame)
        self.root.after(FRAME_DELAY_MS, self.update_feed)

    def capture(self):
        if self.current_frame is None:
            return
        self.selected_image = self.current_frame.copy()
        self.stop_camera()
        self.show(self.selected_image)
        self.retake_btn.config(state=tk.NORMAL)
        self.process_btn.config(state=tk.NORMAL)

    # Images -------------------------------------------------------------
    def load_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg")])
        if not path:
            return
        image = cv2.imread(path)
        if image is None:
            messagebox.showerror("Error", "Could not read that image.")
            return
        self.stop_camera()
        self.selected_image = image
        self.show(image)
        self.result.config(text="")
        self.retake_btn.config(state=tk.NORMAL if self.camera_available() else tk.DISABLED)
        self.process_btn.config(state=tk.NORMAL)

    def camera_available(self):
        cap = cv2.VideoCapture(self.camera_index)
        available = cap.isOpened()
        cap.release()
        return available

    def show(self, bgr_image):
        img = to_tk_image(bgr_image)
        self.preview.config(image=img, width=PREVIEW_SIZE, height=PREVIEW_SIZE)
        self.preview.image = img  # keep a reference so Tk does not discard it

    # Prediction ---------------------------------------------------------
    def process(self):
        if self.selected_image is None:
            return
        batch = preprocess(self.selected_image)
        gate = self.gate_model.predict(batch, verbose=0)[0]
        if int(np.argmax(gate)) in NOT_FRUIT_INDEXES:
            self.result.config(text="Not a fruit", fg="gray")
            return
        probs = self.fruit_model.predict(batch, verbose=0)[0]
        idx = int(np.argmax(probs))
        label = FRUIT_CLASSES[idx]
        colour = "red" if label.startswith("Rotten") else "green"
        self.result.config(text=f"{label} ({probs[idx] * 100:.1f}%)", fg=colour)

    def close(self):
        self.stop_camera()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="Fruit spoilage detection desktop app")
    parser.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    parser.add_argument("--gate-model", type=Path, default=Path("models/gate_model.keras"))
    parser.add_argument("--fruit-model", type=Path, default=Path("models/fruit_model.keras"))
    args = parser.parse_args()

    for path in (args.gate_model, args.fruit_model):
        if not path.exists():
            raise SystemExit(f"Model file not found: {path}\nSee 'Running the app' in README.md.")

    from keras.models import load_model  # imported late so --help is fast

    root = tk.Tk()
    FruitSpoilageApp(root, load_model(args.gate_model), load_model(args.fruit_model), args.camera)
    root.mainloop()


if __name__ == "__main__":
    main()
