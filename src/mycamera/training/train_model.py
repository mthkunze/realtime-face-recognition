import sys
from pathlib import Path
import warnings

# Silence the specific pkg_resources deprecation warning from face_recognition_models
# and setuptools which is triggered by the face_recognition library
warnings.filterwarnings("ignore", category=UserWarning, module="face_recognition_models")
warnings.filterwarnings("ignore", message=".*pkg_resources is deprecated.*")

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from mycamera.logging_config import setup_logging, get_logger

import face_recognition
import pickle
import cv2
import os

# Try to import Picamera2 (only available on Raspberry Pi)
try:
    from picamera2 import Picamera2
    PICAMERA_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    PICAMERA_AVAILABLE = False

# Initialize module logger
logger = get_logger(__name__)

# Directory where images are located - use absolute path
script_dir = Path(__file__).parent
dataset_dir = script_dir.parent / "training/dataset"  # Use images directory instead
validation_dir = script_dir.parent / "validation"
output_dir = script_dir.parent / "output"

logger.info(
    "Training configuration",
    extra={
        "dataset_dir": str(dataset_dir),
        "validation_dir": str(validation_dir),
        "output_dir": str(output_dir),
    },
)

# Initialize Picamera2 only if available (Raspberry Pi)
if PICAMERA_AVAILABLE:
    logger.info("Picamera2 available - camera mode enabled")
    picam2 = Picamera2()
    picam2.configure(picam2.create_preview_configuration(main={"format": 'XRGB8888', "size": (640, 480)}))
    picam2.start()
    
    # Create a window for capturing images
    cv2.namedWindow("Capturing Image", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Capturing Image", 500, 300)
else:
    logger.warning("Picamera2 not available - using existing images from dataset directory")
    logger.info("To use camera capture, run this script on a Raspberry Pi with picamera2 installed")
    picam2 = None

# Initialize lists to store known encodings and names
knownEncodings = []
knownNames = []

# Start processing faces
logger.info("Starting face encoding process from camera" if PICAMERA_AVAILABLE else "Starting face encoding process from dataset")

# Check if dataset directory exists
if not dataset_dir.exists():
    logger.error(
        "Dataset directory not found",
        extra={"path": str(dataset_dir)},
    )
    sys.exit(1)

# Loop over the folders in the dataset directory (each folder represents a person)
for person_dir in dataset_dir.iterdir():
    if not person_dir.is_dir():
        continue
    
    name = person_dir.name
    
    logger.info("Processing person", extra={"person_name": name})

    # Loop over the images for each person
    for image_file in person_dir.iterdir():
        if not image_file.is_file() or image_file.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
            continue
            
        image_path = str(image_file)
        logger.debug(
            "Processing image",
            extra={"path": image_path, "person": name},
        )

        # Load the input image using OpenCV
        image = cv2.imread(image_path)
        if image is None:
            logger.warning(
                "Failed to load image",
                extra={"path": image_path},
            )
            continue

        # Convert the image from BGR to RGB
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Detect the face locations
        boxes = face_recognition.face_locations(rgb, model="hog")

        # Compute the facial encodings
        encodings = face_recognition.face_encodings(rgb, boxes)
        
        if not encodings:
            logger.warning(
                f"No faces detected in image {image_path}",
                extra={"path": image_path},
            )

        # Add each encoding and name to the known lists
        for encoding in encodings:
            knownEncodings.append(encoding)
            knownNames.append(name)

# Serialize the facial encodings and names to disk
logger.info(
    "Saving face encodings",
    extra={
        "total_encodings": len(knownEncodings),
        "unique_people": len(set(knownNames)),
    },
)

# Ensure output directory exists
output_dir.mkdir(exist_ok=True)
encoding_file = output_dir / "encodings.pkl"

data = {"encodings": knownEncodings, "names": knownNames}
with open(encoding_file, "wb") as f:
    pickle.dump(data, f)

logger.info("Face encodings saved successfully", extra={"file": str(encoding_file)})

# Cleanup resources
if PICAMERA_AVAILABLE and picam2:
    picam2.stop()
    cv2.destroyAllWindows()
logger.info("Cleanup complete")

def evaluate_directory(image_dir, set_name, known_encodings, known_names, person_names):
    """Evaluates the model on a directory of images and returns detailed results."""
    results = {
        "overall": {"correct": 0, "incorrect": 0, "unknown": 0, "total": 0, "accuracy": 0.0},
        "per_person": {},
        "confusion_matrix": {},
        "image_details": []
    }
    
    all_labels = sorted(list(set(person_names)) + ["unknown"])
    for label in all_labels:
        results["confusion_matrix"][label] = {other: 0 for other in all_labels}

    # Collect Images
    images_info = []
    if image_dir.exists():
        # rglob to catch nested training folders or flat validation folders
        for img_file in image_dir.rglob('*'):
            if img_file.is_file() and img_file.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                # Label is parent folder name for training, or filename prefix for validation
                if set_name == "training":
                    expected_name = img_file.parent.name
                else:
                    expected_name = img_file.stem.split('_')[0]
                images_info.append((img_file, expected_name))

    if not images_info:
        logger.warning(f"No images found in {image_dir}")
        return results

    print(f"📊 Evaluating {set_name} set ({len(images_info)} images)...")
    for img_path, expected_name in images_info:
        try:
            image = face_recognition.load_image_file(str(img_path))
            boxes = face_recognition.face_locations(image, model="hog")
            encodings = face_recognition.face_encodings(image, boxes)
        except Exception as e:
            logger.error(f"Error processing {img_path.name}: {e}")
            continue
            
        recognized_name = "unknown"
        confidence = 0.0
        status = "predicted"
        box_data = None
        
        if encodings:
            encoding = encodings[0]
            # Use distance to find best match and calculate confidence
            distances = face_recognition.face_distance(known_encodings, encoding)
            if len(distances) > 0:
                min_idx = distances.argmin()
                min_dist = distances[min_idx]
                confidence = round(max(0, 1.0 - min_dist), 4)
                
                # Check match against threshold (default 0.6)
                if min_dist <= 0.6:
                    recognized_name = known_names[min_idx]
            
            box_data = [int(v) for v in boxes[0]]
            
            # Record in per-source metrics
            if expected_name not in results["per_person"]:
                results["per_person"][expected_name] = {"correct": 0, "total": 0, "accuracy": 0.0}
            results["per_person"][expected_name]["total"] += 1

            # Accuracy Check (only for known benchmark names)
            is_labeled = expected_name in person_names
            if is_labeled:
                results["overall"]["total"] += 1
                if recognized_name == expected_name:
                    status = "correct"
                    results["overall"]["correct"] += 1
                    results["per_person"][expected_name]["correct"] += 1
                else:
                    status = "incorrect"
                    results["overall"]["incorrect"] += 1
            else:
                status = "predicted"
        else:
            # No face detected
            if expected_name not in results["per_person"]:
                results["per_person"][expected_name] = {"correct": 0, "total": 0, "accuracy": 0.0}
            results["per_person"][expected_name]["total"] += 1
            
            if expected_name in person_names:
                results["overall"]["total"] += 1
                results["overall"]["unknown"] += 1
            status = "no_face"
        
        # Update Confusion Matrix
        if expected_name not in results["confusion_matrix"]:
            results["confusion_matrix"][expected_name] = {other: 0 for other in all_labels}
        if recognized_name not in results["confusion_matrix"][expected_name]:
            results["confusion_matrix"][expected_name][recognized_name] = 0
        results["confusion_matrix"][expected_name][recognized_name] += 1
        
        results["image_details"].append({
            "filepath": str(img_path.absolute()),
            "expected": expected_name,
            "predicted": recognized_name,
            "confidence": confidence,
            "status": status,
            "box": box_data,
            "image_shape": image.shape[:2]
        })

    # Finalize Accuracy
    total_labeled = results["overall"]["total"]
    if total_labeled > 0:
        results["overall"]["accuracy"] = round((results["overall"]["correct"] / total_labeled) * 100, 2)
    
    for _, stats in results["per_person"].items():
        if stats["total"] > 0:
            stats["accuracy"] = round((stats["correct"] / stats["total"]) * 100, 2)
            
    return results

def print_performance_report(results, set_name, person_names):
    """Prints a detailed performance summary for a dataset."""
    print(f"\n" + "="*70)
    print(f"            {set_name.upper()} SET PERFORMANCE")
    print(f"="*70)
    
    labeled_total = results["overall"]["total"]
    if labeled_total > 0:
        print(f"LABELED ACCURACY:          {results['overall']['accuracy']:.2f}%")
        print(f"Total Labeled Images:      {labeled_total}")
        print(f"Correct Matches:           {results['overall']['correct']}")
    else:
        print(f"LABELED ACCURACY:          N/A (No benchmark labels found)")
    
    print(f"Unknown (No Face):         {results['overall']['unknown']}")
    
    if results["per_person"]:
        print(f"\n--- 1. Per-Source Summary ---")
        print(f"{'Source (Prefix)':15} | {'Acc':8} | {'Count':8} | {'Top Prediction'}")
        print(f"-"*70)
        for src in sorted(results["per_person"].keys()):
            s = results["per_person"][src]
            acc_str = f"{s['accuracy']:.1f}%" if s['accuracy'] is not None else "N/A"
            cnt_str = f"{s['correct']}/{s['total']}" if src in person_names else f"-/{s['total']}"
            
            # Simple top prediction retrieval for display
            row = results["confusion_matrix"].get(src, {})
            top_pred = max(row, key=row.get) if row else "N/A"
            top_count = row[top_pred] if row else 0
            print(f"{src:15} | {acc_str:8} | {cnt_str:8} | {top_pred} ({top_count})")

    print(f"="*70)

if __name__ == "__main__":
    setup_logging(log_level="INFO")
    
    # We need the known list of people from the training directory
    person_benchmark_names = sorted([d.name for d in dataset_dir.iterdir() if d.is_dir()])
    
    if len(knownEncodings) > 0:
        # Evaluate both sets
        training_results = evaluate_directory(dataset_dir, "training", knownEncodings, knownNames, person_benchmark_names)
        validation_results = evaluate_directory(validation_dir, "validation", knownEncodings, knownNames, person_benchmark_names)
        
        # Display summary reports
        print_performance_report(training_results, "training", person_benchmark_names)
        print_performance_report(validation_results, "validation", person_benchmark_names)
        
        # Consolidate results for persistence
        consolidated_results = {
            "training": training_results,
            "validation": validation_results,
            "image_details": training_results["image_details"] + validation_results["image_details"]
        }
        
        # Save to disk
        results_file = output_dir / "validation_results.json"
        try:
            import json
            with open(results_file, "w") as f:
                json.dump(consolidated_results, f, indent=4)
            logger.info("Detailed results saved to file", extra={"path": str(results_file)})
        except Exception as e:
            logger.error("Failed to save results", extra={"error": str(e)})

        print(f"\nFull results saved to: {results_file}")
    else:
        logger.warning("No encodings generated - skipping evaluation phase")