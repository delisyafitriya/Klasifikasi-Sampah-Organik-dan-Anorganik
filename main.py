import tensorflow as tf
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# LOAD MODEL
model = tf.keras.models.load_model("model.h5")

image_height = model.input_shape[1]
image_width  = model.input_shape[2]
print(">> MODEL INPUT SIZE:", image_height, "x", image_width)

# AMBIL NAMA KELAS
train_data_dir = "DATASET/train"

temp_gen = ImageDataGenerator(rescale=1./255)
temp_flow = temp_gen.flow_from_directory(
    train_data_dir,
    target_size=(image_height, image_width),
    class_mode='categorical',
    batch_size=1
)

class_indices = temp_flow.class_indices
classes = list(class_indices.keys())
print(">> CLASS FOUND:", classes)

label_mapping = {
    "A": "Anorganik",
    "O": "Organik"
}

# FUNGSI KLASIFIKASI
def load_and_classify_image():
    file_path = filedialog.askopenfilename()
    if not file_path:
        return

    try:
        img = Image.open(file_path).convert("RGB")

        # tampilkan gambar
        img_display = img.resize((150, 150))
        img_tk = ImageTk.PhotoImage(img_display)
        panel_image.config(image=img_tk)
        panel_image.image = img_tk

        # preprocessing
        img = img.resize((image_height, image_width))
        img = np.array(img) / 255.0
        img = np.expand_dims(img, axis=0)

        # prediksi
        prediction = model.predict(img)[0]
        predicted_index = np.argmax(prediction)
        predicted_class = classes[predicted_index]

        hasil = label_mapping.get(predicted_class, predicted_class)
        confidence = prediction[predicted_index]

        label_result.config(text=f"Prediksi: {hasil}")
        label_prob.config(text=f"Probabilitas: {confidence:.4f}")

    except Exception as e:
        messagebox.showerror("Error", str(e))

# GUI
window = tk.Tk()
window.title("Waste Classification")
window.geometry("300x440")

label_title = tk.Label(window, text="Klasifikasi Sampah CNN", font=("Arial", 14))
label_title.pack(pady=10)

btn_upload = tk.Button(window, text="Unggah Gambar", command=load_and_classify_image)
btn_upload.pack(pady=10)

panel_image = tk.Label(window)
panel_image.pack()

label_result = tk.Label(window, text="Prediksi: -", font=("Arial", 12))
label_result.pack(pady=10)

label_prob = tk.Label(window, text="Probabilitas: -", font=("Arial", 11))
label_prob.pack(pady=5)

window.mainloop()
