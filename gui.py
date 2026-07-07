import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2

from animegan import AnimeGANV2


class CartoonizerApp:

    def __init__(self, root):

        self.root = root
        self.root.title("AI Image Cartoonizer - AnimeGANV2")
        self.root.geometry("1100x700")
        self.root.resizable(False, False)

        # Load AI model
        self.model = AnimeGANV2("models/Shinkai_53.onnx")

        self.original_image = None
        self.cartoon_image = None

        self.create_widgets()

    def create_widgets(self):

        title = tk.Label(
            self.root,
            text="AI IMAGE CARTOONIZER",
            font=("Arial", 24, "bold")
        )
        title.pack(pady=10)

        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=10)

        tk.Button(
            btn_frame,
            text="Upload Image",
            width=20,
            font=("Arial", 12),
            command=self.upload_image
        ).grid(row=0, column=0, padx=10)

        tk.Button(
            btn_frame,
            text="Convert To Cartoon",
            width=20,
            font=("Arial", 12),
            command=self.convert_image
        ).grid(row=0, column=1, padx=10)

        tk.Button(
            btn_frame,
            text="Save Cartoon",
            width=20,
            font=("Arial", 12),
            command=self.save_image
        ).grid(row=0, column=2, padx=10)

        image_frame = tk.Frame(self.root)
        image_frame.pack(pady=20)

        self.left_panel = tk.Label(image_frame)
        self.left_panel.grid(row=0, column=0, padx=20)

        self.right_panel = tk.Label(image_frame)
        self.right_panel.grid(row=0, column=1, padx=20)

        tk.Label(
            image_frame,
            text="Original",
            font=("Arial", 14)
        ).grid(row=1, column=0)

        tk.Label(
            image_frame,
            text="Cartoon",
            font=("Arial", 14)
        ).grid(row=1, column=1)

    def upload_image(self):

        path = filedialog.askopenfilename(
            filetypes=[("Image Files", "*.jpg *.png *.jpeg")]
        )

        if path == "":
            return

        self.original_image = cv2.imread(path)

        self.show_image(
            self.original_image,
            self.left_panel
        )

    def convert_image(self):

        if self.original_image is None:
            messagebox.showerror(
                "Error",
                "Upload an image first."
            )
            return

        self.cartoon_image = self.model.infer(
            self.original_image
        )

        self.show_image(
            self.cartoon_image,
            self.right_panel
        )

    def save_image(self):

        if self.cartoon_image is None:
            messagebox.showerror(
                "Error",
                "No cartoon image to save."
            )
            return

        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[
                ("PNG", "*.png"),
                ("JPEG", "*.jpg")
            ]
        )

        if path:
            cv2.imwrite(path, self.cartoon_image)
            messagebox.showinfo(
                "Saved",
                "Image saved successfully."
            )

    def show_image(self, img, panel):

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        image = Image.fromarray(rgb)

        image.thumbnail((450, 450))

        photo = ImageTk.PhotoImage(image)

        panel.configure(image=photo)

        panel.image = photo
