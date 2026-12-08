import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import os
import shutil
import glob

# Load the YOLO model
model_path_inspection = r"C:\Users\Hp\runs\detect\train\weights\best.pt"  # Adjust this to the path of your trained YOLO model
model_inspection = YOLO(model_path_inspection)

def extract_classes_from_labels(labels_dir):
    """
    Extract unique class IDs from YOLO label files.

    Args:
        labels_dir (str): Path to the labels directory (e.g., train or val).

    Returns:
        list: Sorted list of unique class IDs as integers.
    """
    class_ids = set()
    for root, _, files in os.walk(labels_dir):
        for file in files:
            if file.endswith(".txt"):  # Only process label files
                label_path = os.path.join(root, file)
                with open(label_path, "r") as f:
                    for line in f.readlines():
                        class_id = int(line.split()[0])  # Extract class ID
                        class_ids.add(class_id)
    return sorted(class_ids)

def create_data_yaml(dataset_dir):
    """
    Generate the data.yaml file based on the uploaded dataset structure.

    Args:
        dataset_dir (str): Path to the extracted dataset directory.

    Returns:
        str: Path to the created data.yaml file.
    """
    data_yaml_path = os.path.join(dataset_dir, "data.yaml")
    images_train_dir = os.path.abspath(os.path.join(dataset_dir, "images", "train")).replace("\\", "/")
    images_val_dir = os.path.abspath(os.path.join(dataset_dir, "images", "val")).replace("\\", "/")

    # Log the paths for debugging
    st.write(f"Images Train Directory (Absolute): {images_train_dir}")
    st.write(f"Images Val Directory (Absolute): {images_val_dir}")

    # Check if required directories exist
    if not os.path.exists(images_train_dir):
        raise FileNotFoundError(f"Missing directory: {images_train_dir}")
    if not os.path.exists(images_val_dir):
        raise FileNotFoundError(f"Missing directory: {images_val_dir}")

    # Extract class IDs from label files
    labels_train_dir = os.path.join(dataset_dir, "labels", "train")
    labels_val_dir = os.path.join(dataset_dir, "labels", "val")
    class_ids = extract_classes_from_labels(labels_train_dir) + extract_classes_from_labels(labels_val_dir)
    unique_classes = sorted(set(class_ids))
    class_names = [f"class_{i}" for i in unique_classes]  # Generate placeholder class names

    st.write(f"Detected Classes: {class_names}")

    # Create data.yaml content
    data_yaml_content = f"""
train: {images_train_dir}
val: {images_val_dir}
nc: {len(class_names)}
names: {class_names}
    """
    # Save the data.yaml file
    with open(data_yaml_path, "w") as yaml_file:
        yaml_file.write(data_yaml_content.strip())

    return data_yaml_path

def log_dataset_structure(dataset_dir):
    """
    Log the structure of the extracted dataset for debugging.
    """
    st.write("Dataset structure after extraction:")
    for root, dirs, files in os.walk(dataset_dir):
        st.write(f"{root}: {dirs}, {files}")

def get_latest_model_path():
    """
    Get the path to the most recently trained YOLO model's best.pt file.

    Returns:
        str: Path to the latest best.pt file.
    """
    weights_paths = glob.glob("runs/*/weights/best.pt")  # Search for best.pt files in all runs
    if not weights_paths:
        st.warning("No trained model found. Using the default pre-trained model.")
        return "path/to/default/model.pt"  # Replace with your default model path
    latest_model_path = max(weights_paths, key=os.path.getctime)  # Get the newest file
    return latest_model_path

# Dynamically set the model path
model_path = get_latest_model_path()
model = YOLO(model_path)

st.sidebar.write(f"Loaded Model: {model_path}")

# Sidebar menu for navigation
st.sidebar.title("Navigation")
page_option = st.sidebar.radio(
    "Select a page:",
    ["Home", "PCB Analysis", "Train New Model", "Analyze with Trained Model"],
    index=0
)

# Home Page
if page_option == "Home":
    st.title("Welcome to PCB Defect Analysis App")

    st.write("### About this Application")
    st.markdown("""
    This web application is designed to analyze Printed Circuit Boards (PCBs) for defects using a pre-trained YOLO model. 

    - **Good PCBs**: No defects detected.
    - **Defective PCBs**: Highlighted with bounding boxes around defects.

    ### Features:
    - Analyze PCBs using a pre-trained YOLO model.
    - Upload another dataset to train a new model.
    - Download the trained model and reuse it for testing new datasets.

    ### How to Use:
    1. Navigate to the **PCB Analysis** page from the sidebar.
    2. Upload PCB images to analyze.
    3. View the results for each image:
       - If the PCB is **Good**, you'll see a message confirming it.
       - If it's **Defective**, bounding boxes will be drawn around the detected defects.
    4. To train a custom model:
       - Go to the **Train New Model** page.
       - Upload a new dataset.
       - Train the model and download it for future use.
       - Test the trained model with new datasets to validate its performance.
    """)


# PCB Analysis Page
elif page_option == "PCB Analysis":
    st.title("PCB Defect Analysis")
    st.write("### Upload PCB Images for Analysis")

    # Allow multiple images to be uploaded
    uploaded_files = st.file_uploader("Upload PCB images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    
    if uploaded_files:
        st.write(f"### Uploaded {len(uploaded_files)} images")
        
        # Analyze each uploaded image
        for uploaded_file in uploaded_files:
            st.write(f"Analyzing: {uploaded_file.name}")

            # Load and display the image
            image = Image.open(uploaded_file)
            st.image(image, caption=f"Uploaded Image: {uploaded_file.name}", use_container_width=True)

            # Analyze the image using the YOLO model
            results = model_inspection.predict(source=np.array(image), imgsz=640, conf=0.5)

            # Check if any defects were detected
            is_defective = any(len(result.boxes) > 0 for result in results)

            if is_defective:
                st.write(f"*Defective PCB detected in {uploaded_file.name}!*")
                st.write("Showing detected defects:")

                # Draw bounding boxes
                def draw_boxes(image, results, classes):
                    img = np.array(image)
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)  # Convert to BGR for OpenCV
                    h, w, _ = img.shape

                    for result in results:
                        boxes = result.boxes
                        for box in boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])  # Bounding box coordinates
                            cls_id = int(box.cls[0])  # Class ID
                            confidence = box.conf[0]  # Confidence score
                            label = f"{classes[cls_id]} {confidence:.2f}"

                            # Draw the bounding box
                            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)  # Blue box
                            cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

                    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert back to RGB

                classes = ["Missing_hole", "Mouse_bite", "Open_circuit", "Short", "Spur", "Spurious_copper"]
                boxed_image = draw_boxes(image, results, classes)
                st.image(boxed_image, caption=f"Defective PCB with Bounding Boxes: {uploaded_file.name}", use_container_width=True)
            else:
                st.write(f"*Good PCB detected in {uploaded_file.name}! No defects found.*")

# Train New Model Page
elif page_option == "Train New Model":
    st.title("Train Your Custom YOLO Model")
    st.write("### Upload Dataset in YOLO Format (Images + Labels in a ZIP File)")

    uploaded_dataset = st.file_uploader("Upload your dataset (ZIP file)", type=["zip"])
    if uploaded_dataset:
        dataset_dir = "uploaded_dataset"

        if os.path.exists(dataset_dir):
            shutil.rmtree(dataset_dir)
        os.makedirs(dataset_dir, exist_ok=True)

        with open("dataset.zip", "wb") as f:
            f.write(uploaded_dataset.getbuffer())

        shutil.unpack_archive("dataset.zip", dataset_dir)
        "log_dataset_structure(dataset_dir)"

        # Check for nested directories
        nested_dir = os.path.join(dataset_dir, os.listdir(dataset_dir)[0])
        if os.path.isdir(nested_dir):
            dataset_dir = nested_dir  # Update the base directory if a nested folder is found

        st.success("Dataset uploaded and extracted successfully!")

        if st.button("Start Training"):
            st.write("### Training in Progress...")

            try:
                # Generate the data.yaml file dynamically
                data_yaml_path = create_data_yaml(dataset_dir)
                st.success(f"'data.yaml' file created successfully at {data_yaml_path}")

                # Train the model
                model = YOLO("yolov8n.pt")
                results = model.train(
                    data=data_yaml_path,
                    epochs=20 ,
                    project="runs",
                    name="custom_model",
                    verbose=False
                )
                st.success("Training completed successfully!")

                # Get the output directory from the save_dir attribute
                output_dir = str(results.save_dir / "weights")
                st.write(f"Model weights directory: {output_dir}")

                # Check for the trained model
                trained_model_path = os.path.join(output_dir, "best.pt")
                if os.path.exists(trained_model_path):
                    with open(trained_model_path, "rb") as f:
                        st.download_button(
                            "Download Trained Model",
                            data=f,
                            file_name="custom_yolo_model.pt",
                            mime="application/octet-stream"
                        )
                else:
                    st.error(f"Trained model not found in {output_dir}!")

            except Exception as e:
                st.error(f"Training failed: {str(e)}")
                
# Analyze with Trained Model Page
elif page_option == "Analyze with Trained Model":
    st.title("Analyze with Your Custom YOLO Model")
    st.write("### Upload an Image for Analysis")

    # File uploader for single image
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        st.write(f"Analyzing: {uploaded_file.name}")

        # Load and display the image
        image = Image.open(uploaded_file)
        st.image(image, caption=f"Uploaded Image: {uploaded_file.name}", use_container_width=True)

        # Analyze the image using the custom YOLO model
        results = model.predict(source=np.array(image), imgsz=640, conf=0.5)

        if results and len(results[0].boxes) > 0:
            st.write("Detected objects:")

            def draw_boxes(image, results):
                img = np.array(image)
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                for result in results:
                    boxes = result.boxes
                    for box in boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cls_id = int(box.cls[0])
                        confidence = box.conf[0]
                        label = f"Class {cls_id}: {confidence:.2f}"

                        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
                        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

                return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            boxed_image = draw_boxes(image, results)
            st.image(boxed_image, caption="Detected Objects", use_container_width=True)
        else:
            st.write("No objects detected in the image.")

        