import cv2
import os

images_dir = r"C:\Users\Hp\Desktop\AI_projct\YOLO_code\pcb_db\PCB_DATASET\images"
output_images_dir = r"C:\Users\Hp\Desktop\AI_projct\YOLO_code\pcb_db\PCB_DATASET\YOLO_Images"

os.makedirs(output_images_dir, exist_ok=True)

# Classes (lowercase for normalization)
classes = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]

input_size = (640, 640)

for defect in classes:
    defect_images = os.path.join(images_dir, defect)
    output_defect_images = os.path.join(output_images_dir, defect)
    os.makedirs(output_defect_images, exist_ok=True)
    
    for img_file in os.listdir(defect_images):
        if not img_file.endswith(('.jpg', '.png')):
            continue
        
        img_path = os.path.join(defect_images, img_file)
        img = cv2.imread(img_path)
        resized_img = cv2.resize(img, input_size)
        
        output_img_path = os.path.join(output_defect_images, img_file)
        cv2.imwrite(output_img_path, resized_img)