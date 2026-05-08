import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras

#load dataset

(X_train, y_train), (X_test, y_test) = keras.datasets.cifar10.load_data()

#classes in cifar10 dataset
classes = [
    'airplane',
    'automobile',
    'bird',
    'cat',
    'deer',
    'dog',
    'frog',
    'horse',
    'ship',
    'truck'
]

# normalize pixel values to be between 0 and 1
X_train = X_train / 255.0
X_test = X_test / 255.0

#CNN model architecture

model = keras.Sequential([

    # First Convolution Block
    keras.layers.Conv2D(
        filters=32,
        kernel_size=(3,3),
        activation='relu',
        input_shape=(32,32,3)
    ),

    keras.layers.MaxPooling2D((2,2)),

    # Second Convolution Block
    keras.layers.Conv2D(
        filters=64,
        kernel_size=(3,3),
        activation='relu'
    ),

    keras.layers.MaxPooling2D((2,2)),

    # Third Convolution Block
    keras.layers.Conv2D(
        filters=64,
        kernel_size=(3,3),
        activation='relu'
    ),

    # Flatten
    keras.layers.Flatten(),

    # Dense Layers
    keras.layers.Dense(
        64,
        activation='relu'
    ),

    keras.layers.Dense(
        10,
        activation='softmax'
    )
])

#model compilation

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

#model training
history = model.fit(
    X_train,
    y_train,
    epochs=10,
    validation_data=(X_test, y_test)
)

#model evaluation
test_loss, test_accuracy = model.evaluate(X_test, y_test)

print("\nTest Accuracy:", test_accuracy)

#model prediction
prediction = model.predict(X_test)

print("\nPredicted Class:")
print(classes[np.argmax(prediction[0])])

print("\nActual Class:")
print(classes[y_test[0][0]])

#image visualization with prediction

plt.figure(figsize=(4,4))

plt.imshow(X_test[0])

plt.title(
    f"Predicted: {classes[np.argmax(prediction[0])]}"
)

plt.axis('off')

plt.show()

#graphs for accuracy

plt.figure(figsize=(10,5))

plt.plot(
    history.history['accuracy'],
    label='Training Accuracy'
)

plt.plot(
    history.history['val_accuracy'],
    label='Validation Accuracy'
)

plt.title('CNN Accuracy Curve')

plt.xlabel('Epochs')
plt.ylabel('Accuracy')

plt.legend()

plt.show()

#graphs for loss

plt.figure(figsize=(10,5))

plt.plot(
    history.history['loss'],
    label='Training Loss'
)

plt.plot(
    history.history['val_loss'],
    label='Validation Loss'
)

plt.title('CNN Loss Curve')

plt.xlabel('Epochs')
plt.ylabel('Loss')

plt.legend()

plt.show()