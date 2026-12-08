import cv2
import matplotlib.pyplot as plt
import os

# Paths
images_path = r"C:\Users\Hp\Desktop\AI_projct\YOLO_code\pcb_db\PCB_DATASET\TEEEEST"  # Path to test images
labels_path = r"C:\Users\Hp\Desktop\AI_projct\YOLO_code\pcb_db\PCB_DATASET\PCB_USED_output\inference_results4\labels"  # Path to YOLO labels folder
classes = ["Missing_hole", "Mouse_bite", "Open_circuit", "Short", "Spur", "Spurious_copper"]  # Class names

# Function to display an image with bounding boxes
def display_image_with_boxes(image_path, label_path, classes):
    # Load the image
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB for matplotlib
    h, w, _ = img.shape

    # Check if the label file exists
    if os.path.exists(label_path):
        with open(label_path, "r") as f:
            for line in f.readlines():
                class_id, x_center, y_center, box_width, box_height = map(float, line.strip().split())
                class_name = classes[int(class_id)]

                # Convert YOLO normalized coordinates to absolute pixel values
                x1 = int((x_center - box_width / 2) * w)
                y1 = int((y_center - box_height / 2) * h)
                x2 = int((x_center + box_width / 2) * w)
                y2 = int((y_center + box_height / 2) * h)

                # Draw the bounding box
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)  # Blue box
                cv2.putText(img, class_name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    # Display the image
    plt.imshow(img)
    plt.axis("off")
    plt.show()

# Process each image
for image_file in os.listdir(images_path):
    if image_file.endswith(('.jpg', '.png')):
        image_path = os.path.join(images_path, image_file)
        label_path = os.path.join(labels_path, os.path.splitext(image_file)[0] + ".txt")
        print(f"Displaying: {image_file}")
        display_image_with_boxes(image_path, label_path, classes)