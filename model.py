import tensorflow as tf
from tensorflow import keras
from PIL import Image
from skimage.io import imread,imshow
from skimage.transform import resize
import matplotlib.pyplot as plt
import cv2
import numpy as np
import os

# Path to your .keras model file
model_path = 'Unet.keras' 

mask_shape = (128,128)

#Change this
image_path = "images.jpeg"


try:
    # Use tf.keras.models.load_model
    model = tf.keras.models.load_model(model_path)
    print("Model loaded successfully!")
    model.summary()
except Exception as e:
    print(f"Error loading model: {e}")



def prep_image(image, crop_size, size_y, size_x):
    prepd_image = cv2.resize(image,(size_y, size_x))
    prepd_image = prepd_image[crop_size:-crop_size, crop_size:-crop_size]
    return prepd_image

size_x=148
size_y=148
crop_size=10


def predict(img_path):
    """
    Takes an image path and return the predicted mask from the Unet model

    :param img_path: path to the image

    :return: predicted mask
    """

    img=cv2.imread(img_path,cv2.IMREAD_COLOR)
    img=prep_image(img,crop_size,size_y,size_x)
    img = np.array(img)
    img = img/255

    plt.imshow(img)
    plt.title("Provided Image")
    plt.show()

    # Adds an extra dimension as the model expects multiple images
    # ex- from (256, 256, 3) to (1, 256, 256, 3)
    img = np.expand_dims(img, axis=0)

    predicted_mask = model.predict(img)
    predicted_mask = predicted_mask.reshape(mask_shape)
    print(f"Type of predicted_mask after model.predict: {type(predicted_mask)}")
    print(f"Shape of predicted_mask after model.predict: {predicted_mask.shape}")
    print(f"Dtype of predicted_mask after model.predict: {predicted_mask.dtype}")

    plt.imshow(predicted_mask, cmap='gray')
    plt.title("Predicted Mask")
    plt.show()

    return predicted_mask



predicted_mask = predict(image_path)



def create_binarymask(predicted_mask, threshold=0.9):
  """
  Takes a predicted mask from the unet model and converts to binary mask

  arguements: predicted_mask, threshold value (above which will be converted to 255)
  """


  binary_mask = (predicted_mask >= threshold).astype(np.uint8) * 255

  plt.imshow(binary_mask, cmap='gray')
  plt.title("Binary Mask (Thresholded)")
  plt.axis('off')
  plt.show()

  return binary_mask


binary_mask = create_binarymask(predicted_mask, threshold=0.9)

plt.imsave("binary_mask_output.png", binary_mask, cmap='gray', format='png')