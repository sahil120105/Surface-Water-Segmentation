import albumentations as A
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Define the filenames for your image and mask.
# Make sure these files are in the same directory as your script.
image_filename = 'water_body_100.jpg'
mask_filename = 'water_body_mask_100 (1).jpg'

# Load the original image and mask using OpenCV.
# For the image, cv2.imread() loads it in BGR format by default.
# For the mask, we load it in grayscale to ensure it's a single channel.
try:
    original_image = cv2.imread(image_filename)
    original_mask = cv2.imread(mask_filename, cv2.IMREAD_GRAYSCALE)
    
    # Check if the images were loaded successfully
    if original_image is None or original_mask is None:
        raise FileNotFoundError(f"One of the files '{image_filename}' or '{mask_filename}' could not be found or loaded.")

except FileNotFoundError as e:
    print(e)
    print("Please make sure the image and mask files are in your current working directory.")
    exit()

# Define the augmentation pipeline.
transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=15, p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.HueSaturationValue(p=0.3),
    A.CoarseDropout(max_holes=8, max_height=64, max_width=64, fill_value=0, p=0.2),
])

# Apply the transformations to the loaded images.
transformed = transform(image=original_image, mask=original_mask)
augmented_image = transformed['image']
augmented_mask = transformed['mask']

# Plotting the images and masks
fig, ax = plt.subplots(2, 2, figsize=(10, 10))

# Display the original image and mask
ax[0, 0].imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
ax[0, 0].set_title('Original Image')
ax[0, 0].axis('off')

ax[1, 0].imshow(original_mask, cmap='gray')
ax[1, 0].set_title('Original Mask')
ax[1, 0].axis('off')

# Display the augmented image and mask
ax[0, 1].imshow(cv2.cvtColor(augmented_image, cv2.COLOR_BGR2RGB))
ax[0, 1].set_title('Augmented Image')
ax[0, 1].axis('off')

ax[1, 1].imshow(augmented_mask, cmap='gray')
ax[1, 1].set_title('Augmented Mask')
ax[1, 1].axis('off')

plt.tight_layout()
plt.show()