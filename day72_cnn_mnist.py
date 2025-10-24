# day72_cnn_mnist.py

import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import streamlit as st

# Streamlit title
st.title("🧠 Day 72: CNN – Classify Handwritten Digits (MNIST Dataset)")

# Load dataset
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize and reshape data
X_train = X_train.reshape(-1, 28, 28, 1).astype("float32") / 255
X_test = X_test.reshape(-1, 28, 28, 1).astype("float32") / 255

# Model architecture
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax")
])

# Compile model
model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

# Train model
with st.spinner("⏳ Training CNN Model..."):
    history = model.fit(X_train, y_train, epochs=5, validation_split=0.1, verbose=1)

# Evaluate model
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)

st.success(f"✅ Test Accuracy: {test_acc:.4f}")

# Plot training history
fig, ax = plt.subplots()
ax.plot(history.history["accuracy"], label="Train Accuracy")
ax.plot(history.history["val_accuracy"], label="Validation Accuracy")
ax.set_title("CNN Training Progress")
ax.set_xlabel("Epochs")
ax.set_ylabel("Accuracy")
ax.legend()
st.pyplot(fig)

# Predict on sample images
st.write("### 🔍 Sample Predictions")
predictions = model.predict(X_test[:10])
predicted_labels = tf.argmax(predictions, axis=1)

fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for i, ax in enumerate(axes.flat):
    ax.imshow(X_test[i].reshape(28, 28), cmap="gray")
    ax.set_title(f"Pred: {predicted_labels[i].numpy()}")
    ax.axis("off")
st.pyplot(fig)
