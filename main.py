import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk, ImageDraw, ImageOps
import numpy as np
import tensorflow as tf
import pyttsx3


mnist_data = tf.keras.datasets.mnist
(train_images, train_labels), (test_images, test_labels) = mnist_data.load_data()


train_images = train_images.astype('float32') / 255.0
test_images = test_images.astype('float32') / 255.0


train_images = np.expand_dims(train_images, axis=-1)
test_images = np.expand_dims(test_images, axis=-1)


model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),
    tf.keras.layers.Conv2D(32, kernel_size=(3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
    tf.keras.layers.Conv2D(64, kernel_size=(3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(10, activation='softmax')
])
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])


model.fit(train_images, train_labels, epochs=5, validation_data=(test_images, test_labels))


tts_engine = pyttsx3.init()

def prepare_image(img):
    img = img.resize((28, 28)).convert('L')
    img = ImageOps.invert(img)
    img = np.array(img).reshape(1, 28, 28, 1) / 255.0
    return img

def predict_digit():
    processed_image = prepare_image(drawing_image)
    prediction = model.predict(processed_image)
    predicted_number = np.argmax(prediction)
    display_prediction(predicted_number)

def draw_on_canvas(event):
    x1, y1 = (event.x - brush_width), (event.y - brush_width)
    x2, y2 = (event.x + brush_width), (event.y + brush_width)
    drawing_area.create_oval(x1, y1, x2, y2, fill="black", width=brush_width*2)
    drawing_tool.line([x1, y1, x2, y2], fill="black", width=brush_width*2)

def reset_canvas():
    drawing_area.delete("all")
    drawing_tool.rectangle((0, 0, 200, 200), fill=(255))

def display_prediction(digit):
    messagebox.showinfo("Prediction", f"Predicted Digit: {digit}")
    vocalize_prediction(digit)

def vocalize_prediction(digit):
    tts_engine.say(f"The predicted digit is {digit}")
    tts_engine.runAndWait()


def launch_main_interface():
    global drawing_area, drawing_image, drawing_tool, brush_width
    welcome_screen.destroy()


    app = tk.Tk()
    app.title("Handwritten Digit Recognition")
    app.geometry("500x450")


    background_image = Image.open("C:/Users/HP 15s/Desktop/AI Project(HDR)/AI Project(HDR)/Digits/Digits/num1img.jpg")
    background_photo = ImageTk.PhotoImage(background_image.resize((500, 450)))


    background_label = tk.Label(app, image=background_photo)
    background_label.place(relwidth=1, relheight=1)


    header_label = tk.Label(app, text="WELCOME USER\nDRAW A NUMBER", font=("Helvetica", 18, "bold"), bg='lightblue', fg='darkblue')
    header_label.pack(pady=20)


    drawing_area = tk.Canvas(app, width=200, height=200, bg='white', relief='ridge', bd=5)
    drawing_area.pack(pady=10)
    drawing_area.bind("<B1-Motion>", draw_on_canvas)

    drawing_image = Image.new("L", (200, 200), 255)
    drawing_tool = ImageDraw.Draw(drawing_image)
    brush_width = 5

    btn_predict = tk.Button(app, text="Predict Drawing", command=predict_digit, bg='white', fg='black', font=("Helvetica", 12, "bold"))
    btn_predict.pack(pady=10)

    btn_clear = tk.Button(app, text="Clear", command=reset_canvas, bg='white', fg='black', font=("Helvetica", 12, "bold"))
    btn_clear.pack(pady=10)


    app.after(1000, lambda: tts_engine.say("Welcome user. Draw a number."))
    app.after(1000, tts_engine.runAndWait)


    app.mainloop()


welcome_screen = tk.Tk()
welcome_screen.title("Welcome")
welcome_screen.geometry("700x500")


welcome_bg_image = Image.open("C:/Users/HP 15s/Desktop/AI Project(HDR)/AI Project(HDR)/Digits/Digits/welcome.jpg")
welcome_bg_photo = ImageTk.PhotoImage(welcome_bg_image.resize((700, 500)))

welcome_bg_label = tk.Label(welcome_screen, image=welcome_bg_photo)
welcome_bg_label.place(relwidth=1, relheight=1)

welcome_label = tk.Label(welcome_screen, text="Welcome to Handwritten Digit Recognition!", font=("Helvetica", 24, "bold"), fg="blue", bg="white")
welcome_label.pack(expand=True)


welcome_screen.after(4000, lambda: tts_engine.say("Welcome to Handwritten Digit Recognition!"))
welcome_screen.after(4000, lambda: tts_engine.runAndWait())


welcome_screen.after(10000, launch_main_interface)


welcome_screen.mainloop()
