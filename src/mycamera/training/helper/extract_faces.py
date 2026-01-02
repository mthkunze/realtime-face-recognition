import argparse
import cv2
import logging
import sys
import urllib.request
from pathlib import Path
from datetime import datetime

def setup_logging(log_file=None, verbose=False):
    """Setup logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=handlers,
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    return logging.getLogger(__name__)

def download_cascade_if_missing(cascade_path: Path, logger):
    """Download Haar cascade if not present."""
    if cascade_path.exists():
        logger.info(f"Using existing cascade: {cascade_path}")
        return cascade_path
    
    logger.info(f"Downloading Haar cascade to: {cascade_path}")
    try:
        cascade_url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
        cascade_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(cascade_url, cascade_path)
        logger.info("✅ Cascade downloaded successfully!")
    except Exception as e:
        logger.error(f"❌ Failed to download cascade: {e}")
        return None
    return cascade_path

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Extract faces from images and save them.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
OPTIMAL FACE RECOGNITION SIZES:
  224x224 ✓ Universal Standard (DeepFace, VGGFace2, ResNet)
  160x160  dlib/face_recognition Best  
  112x112  ArcFace/InsightFace Native

Examples:
  %(prog)s ./photos                    # Saves to ./photos/results/
  %(prog)s ./images --prefix person_   
  %(prog)s ./pics --width 160 --height 160 -v
        """
    )
    parser.add_argument(
        "image_dir",
        type=Path,
        nargs="?",
        default=Path("."),
        help="Path to folder with images (default: current directory)"
    )
    parser.add_argument(
        "--prefix",
        "-p",
        default="face_",
        help="Name prefix for face images (default: 'face_')"
    )
    parser.add_argument(
        "--width",
        "-w",
        type=int,
        default=224,
        help="Target width in pixels (default: 224)"
    )
    parser.add_argument(
        "--height",
        type=int,
        default=224,
        help="Target height in pixels (default: 224)"
    )
    parser.add_argument(
        "--cascade",
        "-c",
        type=Path,
        default=Path("haarcascade_frontalface_default.xml"),
        help="Path to Haar cascade file (auto-downloads if missing)"
    )
    parser.add_argument(
        "--padding",
        type=float,
        default=0.1,
        help="Padding around face as fraction (default: 0.1)"
    )
    parser.add_argument(
        "--log-file",
        "-l",
        help="Save log to file (default: stdout only)"
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Verbose logging (DEBUG level)"
    )
    return parser.parse_args()

def extract_faces(
    img_dir: Path,
    cascade_path: Path,
    prefix: str,
    target_size: tuple,
    padding: float,
    logger,
):
    logger.info(f"Starting face extraction in: {img_dir}")
    logger.info(f"Target size: {target_size}, Padding: {padding*100:.0f}%")
    
    # Download cascade if missing
    cascade_path = download_cascade_if_missing(cascade_path, logger)
    if not cascade_path or not cascade_path.exists():
        logger.error("Cannot proceed without cascade file!")
        return 0

    cascade = cv2.CascadeClassifier(str(cascade_path))
    if cascade.empty():
        logger.error(f"Cannot load cascade file: {cascade_path}")
        return 0

    # Create results folder
    results_dir = img_dir / "results"
    results_dir.mkdir(exist_ok=True)
    logger.info(f"Saving extracted faces to: {results_dir}")

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
    processed = 0
    skipped = 0
    no_faces = 0

    for img_path in img_dir.iterdir():
        if not img_path.is_file() or img_path.suffix.lower() not in exts:
            continue

        logger.debug(f"Processing: {img_path.name}")
        img = cv2.imread(str(img_path))
        if img is None:
            logger.warning(f"Unreadable image: {img_path.name}")
            skipped += 1
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(64, 64),
        )

        if len(faces) == 0:
            logger.debug(f"No faces in: {img_path.name}")
            no_faces += 1
            continue

        logger.info(f"Found {len(faces)} faces in: {img_path.name}")
        base_name = img_path.stem
        h_img, w_img = img.shape[:2]

        for i, (x, y, face_w, face_h) in enumerate(faces, 1):
            pad_w, pad_h = int(face_w * padding), int(face_h * padding)
            
            x1, y1 = max(0, x - pad_w), max(0, y - pad_h)
            x2, y2 = min(w_img, x + face_w + pad_w), min(h_img, y + face_h + pad_h)

            face = img[y1:y2, x1:x2]
            if face.size == 0:
                logger.debug(f"Empty face crop skipped: {img_path.name}")
                continue

            resized = cv2.resize(face, target_size, interpolation=cv2.INTER_AREA)

            out_name = f"{prefix}{base_name}_{i}{img_path.suffix}"
            out_path = results_dir / out_name  # ← Changed to results folder!
            success = cv2.imwrite(str(out_path), resized)
            
            if success:
                logger.info(f"Saved: {out_path.name}")
                processed += 1
            else:
                logger.error(f"Failed to save: {out_path}")

    logger.info(f"Summary: {processed} faces extracted, {skipped} skipped, {no_faces} no faces")
    return processed

if __name__ == "__main__":
    args = parse_arguments()
    logger = setup_logging(args.log_file, args.verbose)
    
    try:
        faces_count = extract_faces(
            args.image_dir,
            args.cascade,
            args.prefix,
            (args.width, args.height),
            args.padding,
            logger
        )
        logger.info(f"🎉 Successfully extracted {faces_count} faces!")
    except Exception as e:
        logger.error(f"❌ Fatal error: {e}")
        sys.exit(1)
