import os
import xml.etree.ElementTree as ET
from PIL import Image

# Paths
annotations_dir = "C:/Users/Hp/Desktop/AI_projct/YOLO_code/pcb_db/PCB_DATASET/Annotations"
images_dir = r"C:\Users\Hp\Desktop\AI_projct\YOLO_code\pcb_db\PCB_DATASET\images"
output_dir = r"C:\Users\Hp\Desktop\AI_projct\YOLO_code\pcb_db\PCB_DATASET\YOLO_Annotations"

# Classes (lowercase for normalization)
classes = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

def convert_to_yolo_format(size, box):
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    return x * dw, y * dh, w * dw, h * dh

for defect in os.listdir(annotations_dir):
    defect_annotations = os.path.join(annotations_dir, defect)
    defect_images = os.path.join(images_dir, defect)
    
    if not os.path.exists(defect_annotations) or not os.path.exists(defect_images):
        print(f"Directory missing: {defect_annotations} or {defect_images}")
        continue
    
    for xml_file in os.listdir(defect_annotations):
        if not xml_file.endswith('.xml'):
            continue
        
        xml_path = os.path.join(defect_annotations, xml_file)
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
        except ET.ParseError as e:
            print(f"Error parsing {xml_path}: {e}")
            continue
        
        image_file = root.find('filename').text
        img_path = os.path.join(defect_images, image_file)
        
        if not os.path.exists(img_path):
            print(f"Image file {img_path} not found, skipping.")
            continue
        
        try:
            img = Image.open(img_path)
            img_width, img_height = img.size
        except Exception as e:
            print(f"Error opening image {img_path}: {e}")
            continue

        yolo_file = os.path.join(output_dir, os.path.splitext(image_file)[0] + ".txt")
        
        with open(yolo_file, "w") as f:
            for obj in root.iter('object'):
                class_name = obj.find('name').text.strip().lower()  # Normalize to lowercase
                if class_name not in classes:
                    print(f"Unknown class {class_name} in {xml_path}, skipping.")
                    continue
                
                class_id = classes.index(class_name)
                bndbox = obj.find('bndbox')
                try:
                    b = (
                        float(bndbox.find('xmin').text),
                        float(bndbox.find('xmax').text),
                        float(bndbox.find('ymin').text),
                        float(bndbox.find('ymax').text),
                    )
                except Exception as e:
                    print(f"Error reading bounding box in {xml_path}: {e}")
                    continue
                
                yolo_box = convert_to_yolo_format((img_width, img_height), b)
                f.write(f"{class_id} {' '.join(map(str, yolo_box))}\n")
                print(f"Processed {xml_path}: {class_id} {' '.join(map(str, yolo_box))}")