import fiftyone as fo
from pathlib import Path
import json

def create_training_dataset(training_dir, predictions_map, name):
    print(f"🔍 Creating training dataset: {name}")
    dataset = fo.Dataset(name)
    samples = []
    
    if training_dir.exists():
        for person_dir in training_dir.iterdir():
            if person_dir.is_dir():
                label = person_dir.name
                for filepath in person_dir.rglob("*"):
                    if filepath.is_file() and filepath.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                        abs_path = str(filepath.absolute())
                        sample = fo.Sample(filepath=abs_path)
                        sample["ground_truth"] = fo.Classification(label=label)
                        
                        # Attach prediction if available
                        if abs_path in predictions_map:
                            attach_prediction(sample, predictions_map[abs_path])
                            
                        samples.append(sample)
    
    if samples:
        dataset.add_samples(samples)
        print(f"✅ Training set: {len(samples)} images loaded.")
    return dataset

def create_validation_dataset(validation_dir, predictions_map, name):
    print(f"🔍 Creating validation dataset: {name}")
    dataset = fo.Dataset(name)
    samples = []
    
    if validation_dir.exists():
        for filepath in validation_dir.iterdir():
            if filepath.is_file() and filepath.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                # Label is filename prefix
                label = filepath.stem.split("_")[0]
                    
                abs_path = str(filepath.absolute())
                sample = fo.Sample(filepath=abs_path)
                sample["ground_truth"] = fo.Classification(label=label)
                
                # Attach prediction if available
                if abs_path in predictions_map:
                    attach_prediction(sample, predictions_map[abs_path])
                
                samples.append(sample)

    if samples:
        dataset.add_samples(samples)
        print(f"✅ Validation set: {len(samples)} images loaded.")
    return dataset

def attach_prediction(sample, pred):
    """Helper to attach prediction data to a FiftyOne sample."""
    if pred.get("box") and pred.get("image_shape"):
        t, r, b, l = pred["box"]
        h, w = pred["image_shape"]
        bbox = [l/w, t/h, (r-l)/w, (b-t)/h]
    else:
        bbox = [0, 0, 1, 1]
        
    sample["prediction"] = fo.Detections(
        detections=[
            fo.Detection(
                label=pred["predicted"],
                bounding_box=bbox,
                confidence=pred.get("confidence", 0.0),
                status=pred["status"]
            )
        ]
    )
    sample["prediction_status"] = pred["status"]
    # Only tag as error if it was actually labeled and wrong
    if pred["status"] == "incorrect":
        sample.tags.append("error")

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Visualize MyCamera datasets in FiftyOne")
    parser.add_argument("--delete-all", action="store_true", help="Delete project datasets and exit")
    args = parser.parse_args()

    # Paths
    script_dir = Path(__file__).parent
    training_dir = script_dir / "dataset"
    validation_dir = script_dir.parent / "validation"
    results_file = script_dir.parent / "output" / "validation_results.json"
    
    project_datasets = [n for n in fo.list_datasets() if n.startswith("mycamera")]
    
    if args.delete_all:
        for name in project_datasets:
            print(f"Deleting existing dataset: {name}")
            fo.delete_dataset(name)
        print("✨ FiftyOne cleanup complete.")
        return

    # Ensure fresh datasets
    for name in project_datasets:
        fo.delete_dataset(name)
        
    # Load predictions
    predictions_map = {}
    if results_file.exists():
        try:
            with open(results_file, "r") as f:
                res = json.load(f)
                # Handle consolidated or split structure
                details = res.get("image_details", [])
                for detail in details:
                    predictions_map[detail["filepath"]] = detail
            print(f"✅ Loaded predictions for {len(predictions_map)} images.")
        except Exception as e:
            print(f"⚠️ Could not load results: {e}")

    train_ds = create_training_dataset(training_dir, predictions_map, "mycamera_training")
    val_ds = create_validation_dataset(validation_dir, predictions_map, "mycamera_validation")

    print("\n🚀 Launching FiftyOne App...")
    session = fo.launch_app(val_ds)
    session.wait()

if __name__ == "__main__":
    main()
