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
    original_height, original_width = img.shape[:2]
    print(f"Original Height: {original_height}")
    print(f"Original Width: {original_width}")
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

    return predicted_mask, original_height, original_width



predicted_mask, original_height, original_width = predict(image_path)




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

binary_mask_resized = cv2.resize(binary_mask, (original_width, original_height), interpolation=cv2.INTER_NEAREST)
water_pixel_count = np.sum(binary_mask_resized == 255)
total_pixel_count = binary_mask_resized.size

plt.imshow(binary_mask_resized, cmap='gray')
plt.title("Resized Binary Mask (Thresholded)")

plt.show()


# Example: If each pixel = 1m x 1m
meters_per_pixel = 1  # Modify accordingly
area_sqm = water_pixel_count * (meters_per_pixel ** 2)

print(f"Estimated Water Area: {area_sqm} square meters")


water_fraction = water_pixel_count / total_pixel_count
print(f"Water covers {water_fraction*100:.2f}% of the image")