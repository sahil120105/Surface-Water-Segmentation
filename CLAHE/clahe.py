import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def process_image_with_clahe(image_path):
    """
    Applies CLAHE to an input image and displays the original, enhanced image,
    and their histograms with CDF curves. It handles both grayscale and color (RGB) images.

    Args:
        image_path (str): The path to the image file.
    """
    # Create input and output directories if they don't exist
    input_dir = 'input'
    output_dir = 'output'
    if not os.path.exists(input_dir):
        os.makedirs(input_dir)
        print(f"Created directory: '{input_dir}'. Please place your images here.")
        return
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Load the image
    img = cv2.imread(os.path.join(input_dir, image_path), cv2.IMREAD_UNCHANGED)

    if img is None:
        print(f"Error: Could not read the image from '{os.path.join(input_dir, image_path)}'")
        return

    # Create a CLAHE object
    # clipLimit: A higher value results in more contrast.
    # tileGridSize: Defines the size of the local grid.
    clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8, 8))

    enhanced_img = None
    original_histograms = []
    enhanced_histograms = []
    
    # Check if the image is grayscale or color
    if len(img.shape) == 2:  # Grayscale image
        print(f"Processing grayscale image: {image_path}")
        
        # Apply CLAHE directly to the grayscale image
        enhanced_img = clahe.apply(img)
        
        # Calculate histograms for the original and enhanced images
        original_histograms = [cv2.calcHist([img], [0], None, [256], [0, 256])]
        enhanced_histograms = [cv2.calcHist([enhanced_img], [0], None, [256], [0, 256])]
        
        channel_names = ["Grayscale"]

    else:  # Color image (assuming BGR format from OpenCV)
        print(f"Processing color image: {image_path}")
        
        # Convert the BGR image to the LAB color space
        # This is the recommended way to apply CLAHE to color images
        lab_img = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        
        # Split the LAB image into L, A, and B channels
        l_channel, a_channel, b_channel = cv2.split(lab_img)
        
        # Apply CLAHE to the L-channel (luminance) only
        clahe_l_channel = clahe.apply(l_channel)
        
        # Merge the enhanced L-channel back with the original A and B channels
        lab_enhanced = cv2.merge([clahe_l_channel, a_channel, b_channel])
        
        # Convert the image back to BGR color space
        enhanced_img = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

        # Calculate histograms for each channel of the original and enhanced images
        original_histograms = [
            cv2.calcHist([img], [0], None, [256], [0, 256]),  # Blue
            cv2.calcHist([img], [1], None, [256], [0, 256]),  # Green
            cv2.calcHist([img], [2], None, [256], [0, 256])   # Red
        ]
        enhanced_histograms = [
            cv2.calcHist([enhanced_img], [0], None, [256], [0, 256]), # Blue
            cv2.calcHist([enhanced_img], [1], None, [256], [0, 256]), # Green
            cv2.calcHist([enhanced_img], [2], None, [256], [0, 256])  # Red
        ]
        channel_names = ["Blue", "Green", "Red"]

    # Save the enhanced image
    output_path = os.path.join(output_dir, f"enhanced_{image_path}")
    cv2.imwrite(output_path, enhanced_img)
    print(f"Saved enhanced image to '{output_path}'")

    # Display the results
    fig, axes = plt.subplots(2, len(channel_names) + 1, figsize=(18, 10))
    fig.suptitle(f"CLAHE Enhancement for '{image_path}'", fontsize=16)

    # Plot images
    axes[0, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if len(img.shape) == 3 else img, cmap='gray')
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')

    axes[1, 0].imshow(cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2RGB) if len(enhanced_img.shape) == 3 else enhanced_img, cmap='gray')
    axes[1, 0].set_title('Enhanced Image')
    axes[1, 0].axis('off')

    # Plot histograms and CDFs
    colors = ['blue', 'green', 'red'] if len(img.shape) == 3 else ['black']
    
    for i, hist in enumerate(original_histograms):
        # Calculate the normalized CDF
        hist_norm = hist / hist.sum()
        cdf = hist_norm.cumsum()
        
        # Plot the histogram
        axes[0, i + 1].plot(hist, color=colors[i % len(colors)], label='Histogram')
        axes[0, i + 1].set_title(f"Original {channel_names[i]} Hist./CDF")
        axes[0, i + 1].set_xlim([0, 256])
        axes[0, i + 1].set_ylim([0, max(hist) * 1.1])
        axes[0, i + 1].legend(loc='upper right')

        # Create a second y-axis for the CDF plot
        ax_cdf_orig = axes[0, i + 1].twinx()
        ax_cdf_orig.plot(cdf, color='cyan', label='CDF')
        ax_cdf_orig.set_ylim([0, 1.1])
        ax_cdf_orig.legend(loc='lower right')

    for i, hist in enumerate(enhanced_histograms):
        # Calculate the normalized CDF
        hist_norm = hist / hist.sum()
        cdf = hist_norm.cumsum()

        # Plot the histogram
        axes[1, i + 1].plot(hist, color=colors[i % len(colors)], label='Histogram')
        axes[1, i + 1].set_title(f"Enhanced {channel_names[i]} Hist./CDF")
        axes[1, i + 1].set_xlim([0, 256])
        axes[1, i + 1].set_ylim([0, max(hist) * 1.1])
        axes[1, i + 1].legend(loc='upper right')
        
        # Create a second y-axis for the CDF plot
        ax_cdf_enh = axes[1, i + 1].twinx()
        ax_cdf_enh.plot(cdf, color='yellow', label='CDF')
        ax_cdf_enh.set_ylim([0, 1.1])
        ax_cdf_enh.legend(loc='lower right')

    # Hide unused subplots if grayscale
    if len(img.shape) == 2:
        for i in range(1, 4):
            if i > 1:
                axes[0, i].axis('off')
                axes[1, i].axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

if __name__ == "__main__":
    # --- Instructions for use ---
    # 1. Create a folder named 'input' in the same directory as this script.
    # 2. Place your image files in the 'input' folder.
    # 3. Modify the list below with the filenames of your images.
    # 4. Run the script. The enhanced images will be saved in a new 'output' folder.
    
    # Example usage:
    # process_image_with_clahe("your_grayscale_image.jpg")
    # process_image_with_clahe("your_color_image.png")
    
    # NOTE: The following lines are just examples. Replace with your actual filenames.
    # You can comment out one of the lines if you only want to process one image type.

    # Example for a grayscale image (if you have one)
    # process_image_with_clahe("grayscale_example.jpg")

    # Example for a color image (if you have one)
    # process_image_with_clahe("color_example.jpg")
    
    # A single, complete example assuming images exist:
    process_image_with_clahe("images.jpeg")
    