from pathlib import Path

import face_recognition
import pickle
import dlib
import os
from collections import Counter

from .logging_config import setup_logging, get_logger

os.environ['HSA_OVERRIDE_GFX_VERSION'] = "10.3.0"

# Initialize module logger
logger = get_logger(__name__)

# Use absolute path based on this file's location
DEFAULT_ENCODINGS_PATH = Path(__file__).parent / "output" / "encodings.pkl"

# Create directories if they don't exist
Path(__file__).parent.joinpath("training").mkdir(exist_ok=True)
Path(__file__).parent.joinpath("output").mkdir(exist_ok=True)
Path(__file__).parent.joinpath("validation").mkdir(exist_ok=True)

def encode_known_faces(
        model: str = "cnn", encodings_location: Path = DEFAULT_ENCODINGS_PATH
) -> None:
    """Encode faces from training directory and save to encodings file."""
    logger.info("Starting face encoding process", extra={"model": model})
    names = []
    encodings = []
    training_dir = Path(__file__).parent / "training"
    
    image_files = list(training_dir.glob("*/*"))
    logger.info("Found training images", extra={"count": len(image_files)})
    
    for filepath in image_files:
        name = filepath.parent.name
        logger.debug(
            "Processing image",
            extra={"path": str(filepath), "person": name},
        )
        
        try:
            image = face_recognition.load_image_file(filepath)
            
            face_locations = face_recognition.face_locations(image, model=model)
            face_encodings = face_recognition.face_encodings(image, face_locations)
            
            if not face_encodings:
                logger.warning(
                    "No faces detected in image",
                    extra={"path": str(filepath)},
                )
                continue
            
            for encoding in face_encodings:
                names.append(name)
                encodings.append(encoding)
        except Exception as e:
            logger.error(
                "Failed to process image",
                extra={"path": str(filepath), "error": str(e)},
                exc_info=True,
            )
    
    logger.info(
        "Saving face encodings",
        extra={
            "total_encodings": len(encodings),
            "unique_people": len(set(names)),
            "output_path": str(encodings_location),
        },
    )
    
    name_encodings = {"names": names, "encodings": encodings}
    with encodings_location.open(mode="wb") as f:
        pickle.dump(name_encodings, f)
    
    logger.info("Face encodings saved successfully")


def recognize_faces(
        image_location: str,
        model: str = "cnn",
        encodings_location: Path = DEFAULT_ENCODINGS_PATH,
) -> None:
    """Recognize faces in an image using pre-computed encodings."""
    logger.info(
        "Starting face recognition",
        extra={"image": image_location, "model": model},
    )
    
    with encodings_location.open(mode="rb") as f:
        loaded_encodings = pickle.load(f)
    
    input_image = face_recognition.load_image_file(image_location)
    
    input_face_locations = face_recognition.face_locations(
        input_image, model=model
    )
    input_face_encodings = face_recognition.face_encodings(
        input_image, input_face_locations
    )
    
    logger.info(
        "Faces detected in image",
        extra={"count": len(input_face_locations)},
    )
    
    for bounding_box, unknown_encoding in zip(
            input_face_locations, input_face_encodings
    ):
        name = _recognize_face(unknown_encoding, loaded_encodings)
        if not name:
            name = "unknown"
        
        logger.info(
            "Face recognized",
            extra={"person_name": name, "bounding_box": bounding_box},
        )


def _recognize_face(unknown_encoding, loaded_encodings):
    """Match an unknown face encoding against known encodings."""
    boolean_matches = face_recognition.compare_faces(
        loaded_encodings["encodings"], unknown_encoding
    )
    votes = Counter(
        name
        for match, name in zip(boolean_matches, loaded_encodings["names"])
        if match
    )
    if votes:
        return votes.most_common(1)[0][0]


if __name__ == "__main__":
    # Initialize logging
    setup_logging(log_level="INFO")
    
    # Log CUDA information when running as main script
    cuda_devices = dlib.cuda.get_num_devices()
    cuda_enabled = dlib.DLIB_USE_CUDA
    
    logger.info(
        "CUDA information",
        extra={
            "cuda_devices": cuda_devices,
            "cuda_enabled": cuda_enabled,
        },
    )
    
    # Run face recognition on unknown.jpg
    unknown_image = Path(__file__).parent / "unknown.jpg"
    if unknown_image.exists():
        recognize_faces(str(unknown_image))
    else:
        logger.error(
            "Test image not found",
            extra={"path": str(unknown_image)},
        )
