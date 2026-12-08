import os
import cv2
from tqdm import tqdm
import albumentations as A

def augment_images(input_folder, output_folder, num_augmentations=5):
    # Ensure the output folder exists
    os.makedirs(output_folder, exist_ok=True)

    # Define the augmentation pipeline
    augmentor = A.Compose([
        A.HorizontalFlip(p=0.5),  # Horizontal flip
        A.Rotate(limit=30, p=0.5),  # Rotate the image within +/- 30 degrees
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),  # Shift, scale, and rotate
        A.RandomBrightnessContrast(p=0.5)  # Adjust brightness and contrast
    ])

    for defect_type in os.listdir(input_folder):
        defect_folder = os.path.join(input_folder, defect_type)
        if not os.path.isdir(defect_folder):
            continue
        output_defect_folder = os.path.join(output_folder, defect_type)
        os.makedirs(output_defect_folder, exist_ok=True)

        for img_file in tqdm(os.listdir(defect_folder), desc=f"Augmenting {defect_type}"):
            img_path = os.path.join(defect_folder, img_file)
            img = cv2.imread(img_path)
            if img is not None:
                for i in range(num_augmentations):
                    # Apply augmentations
                    augmented = augmentor(image=img)['image']
                    # Save the augmented image
                    new_filename = f"{os.path.splitext(img_file)[0]}_aug{i}.jpg"
                    cv2.imwrite(os.path.join(output_defect_folder, new_filename), augmented)

# Define input and output folders
input_folder = "C:/Users/Hp/Desktop/AI_projct/pcb_db/PCB_DATASET/resized_images"
output_folder = "C:/Users/Hp/Desktop/AI_projct/pcb_db/PCB_DATASET/augmented_images"

# Execute augmentation
augment_images(input_folder, output_folder)
print(f"Augmented images saved to {output_folder}")