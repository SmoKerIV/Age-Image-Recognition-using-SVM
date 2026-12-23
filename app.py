"""Pick a photo and see the predicted age of each face."""
import tkinter as tk
from tkinter import filedialog

import cv2
from PIL import Image, ImageTk

from drawing import draw_ages
from faces import read_image
from predictor import AgePredictor


class App:
    def __init__(self, root):
        self.predictor = AgePredictor()
        root.title("Age Prediction App")
        root.geometry("600x600")
        tk.Button(root, text="Browse", command=self.browse, width=20, height=2).pack(pady=10)
        self.message = tk.Label(root, text="Choose a photo")
        self.message.pack()
        self.panel = tk.Label(root)
        self.panel.pack(pady=10)

    def browse(self):
        path = filedialog.askopenfilename()
        if path:
            self.show(path)

    def show(self, path):
        image = read_image(path)
        if image is None:
            self.panel.configure(image="")
            self.message.config(text="This file is not an image.")
            return
        results = self.predictor.predict(image)
        draw_ages(image, results)
        picture = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        picture.thumbnail((560, 480))
        self.photo = ImageTk.PhotoImage(picture)  # Tk needs us to keep a reference
        self.panel.configure(image=self.photo)
        ages = ", ".join(str(age) for _, age in results)
        self.message.config(text=f"Predicted age: {ages}" if results else "No face detected.")


if __name__ == "__main__":
    window = tk.Tk()
    App(window)
    window.mainloop()
