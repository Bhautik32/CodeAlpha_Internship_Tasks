#TASK 3: Handwritten Character Recognition

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report
import gradio as gr
from PIL import Image

# 1. Load MNIST Dataset Automatically (No manual download needed)
print("Loading MNIST dataset...")
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize pixel values (0-255 -> 0-1) and reshape for CNN (28, 28, 1)
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0
X_train = np.expand_dims(X_train, -1)
X_test = np.expand_dims(X_test, -1)

# 2. Build Convolutional Neural Network (CNN)
model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Flatten(),
    layers.Dropout(0.3),
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 3. Train the CNN Model
print("Training CNN model...")
model.fit(X_train, y_train, epochs=5, batch_size=128, validation_split=0.1, verbose=1)

# 4. Evaluate on Test Data
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

print(f"\n=== Test Accuracy: {test_acc * 100:.2f}% ===")
print(classification_report(y_test, y_pred))

# 5. Prediction Function for Gradio Sketchpad
def predict_digit(sketch_data):
    if sketch_data is None:
        return {str(i): 0.0 for i in range(10)}

    # Extract composite image from Gradio Sketchpad dictionary
    img = sketch_data["composite"] if isinstance(sketch_data, dict) else sketch_data

    # Convert to grayscale, resize to 28x28, and invert colors (white digit on black background)
    pil_img = Image.fromarray(img).convert("L").resize((28, 28))
    img_array = np.array(pil_img).astype("float32")

    # Invert if background is white
    if np.mean(img_array) > 127:
        img_array = 255.0 - img_array

    img_array = img_array / 255.0
    img_array = img_array.reshape(1, 28, 28, 1)

    probs = model.predict(img_array, verbose=0)[0]
    return {str(i): float(probs[i]) for i in range(10)}

# 6. Build Gradio Interactive Drawing UI
demo = gr.Interface(
    fn=predict_digit,
    inputs=gr.Sketchpad(label="Draw a Digit (0-9) Here"),
    outputs=gr.Label(num_top_classes=3, label="Predicted Digit & Confidence"),
    title="Handwritten Digit Recognition (CNN)",
    description="Draw any digit from 0 to 9 on the canvas to test the Convolutional Neural Network."
)

if __name__ == "__main__":
    demo.launch(share=True, quiet=True)