import os
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import pandas as pd
from model import predict

# Constants
TEMP_FOLDER = 'temp/Unknown'  # Folder where images will be saved

# Create the temp folder if it doesn't exist
if not os.path.exists(TEMP_FOLDER):
    os.makedirs(TEMP_FOLDER)

# Load remedies from CSV
remedies_df = pd.read_csv("remedies.csv")

def get_remedy(predicted_class):
    """Retrieve the remedy for the given predicted class from the CSV file."""
    remedy = remedies_df.loc[remedies_df['Disease'] == predicted_class, 'Remedy']
    return remedy.values[0] if not remedy.empty else "No remedy found."

def upload_image():
    """Handle uploading an image through file dialog."""
    file_path = filedialog.askopenfilename(title="Select an Image", filetypes=[("Image files", "*.jpg;*.jpeg;*.png")])
    
    if file_path:
        try:
            # Save a temporary copy for processing
            temp_file_path = os.path.join(TEMP_FOLDER, 'temp_image.jpg')
            img = Image.open(file_path)
            img.convert('RGB').save(temp_file_path, 'JPEG')

            # Display the uploaded image
            display_image(temp_file_path)

            # Get the predicted class
            predicted_class = predict()

            # Fetch remedy
            remedy = get_remedy(predicted_class)

            # Show result in label
            result_label.config(text=f"Disease: {predicted_class}\nRemedy: {remedy}")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to upload image: {e}")

def capture_image():
    """Capture an image from the webcam."""
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    
    if ret:
        try:
            file_path = os.path.join(TEMP_FOLDER, 'temp_image.jpg')
            cv2.imwrite(file_path, frame)
            cap.release()

            # Display the captured image
            display_image(file_path)

            # Get the predicted class
            predicted_class = predict()

            # Fetch remedy
            remedy = get_remedy(predicted_class)

            # Show result in label
            result_label.config(text=f"Disease: {predicted_class}\nRemedy: {remedy}")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to capture image: {e}")
    else:
        messagebox.showerror("Error", "Failed to capture image from webcam.")

def display_image(file_path):
    """Display the image in the Tkinter window."""
    img = Image.open(file_path)
    img = img.resize((250, 250))  # Resize for display
    img_tk = ImageTk.PhotoImage(img)

    image_label.config(image=img_tk)
    image_label.image = img_tk

# Tkinter GUI setup
root = tk.Tk()
root.title("Leaf Disease Classification")
root.geometry("350x500")

upload_button = tk.Button(root, text="Upload Image", command=upload_image)
upload_button.pack(pady=20)

capture_button = tk.Button(root, text="Capture Image", command=capture_image)
capture_button.pack(pady=10)

image_label = tk.Label(root)
image_label.pack(pady=10)

result_label = tk.Label(root, text="", font=("Arial", 12), justify="center", wraplength=300)
result_label.pack(pady=10)

root.mainloop()