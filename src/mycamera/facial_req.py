import pickle
import time
from pathlib import Path
import sys
import warnings

# Silence the specific pkg_resources deprecation warning from face_recognition_models
# and setuptools which is triggered by the face_recognition library
warnings.filterwarnings("ignore", category=UserWarning, module="face_recognition_models")
warnings.filterwarnings("ignore", message=".*pkg_resources is deprecated.*")

from . import audio
from .logging_config import setup_logging, get_logger

import cv2
import face_recognition
import imutils
from imutils.video import FPS
from imutils.video import VideoStream

# Initialize module logger
logger = get_logger(__name__)


def main():
    """Main face recognition loop using webcam feed."""
    # Initialize 'currentname' to trigger only when a new person is identified.
    currentname = "unknown"
    
    # Determine faces from encodings.pickle file model created from train_model.py
    # Use absolute path based on this file's location
    encodings_path = Path(__file__).parent / "output" / "encodings.pkl"
    
    # load the known faces and embeddings along with OpenCV's Haar
    # cascade for face detection
    logger.info("Loading face encodings", extra={"path": str(encodings_path)})
    
    try:
        with open(encodings_path, "rb") as f:
            data = pickle.loads(f.read())
        logger.info(
            "Face encodings loaded successfully",
            extra={
                "num_encodings": len(data["encodings"]),
                "num_people": len(set(data["names"])),
            },
        )
    except FileNotFoundError:
        logger.error(
            "Encodings file not found",
            extra={"path": str(encodings_path)},
        )
        logger.error("Please run train_model.py first to create the encodings file")
        sys.exit(1)
    except Exception as e:
        logger.critical(
            "Failed to load encodings",
            extra={"path": str(encodings_path), "error": str(e)},
            exc_info=True,
        )
        sys.exit(1)
    
    # initialize the video stream and allow the camera sensor to warm up
    # Set the ser to the followng
    # src = 0 : for the build in single web cam, could be your laptop webcam
    # src = 2 : I had to set it to 2 inorder to use the USB webcam attached to my laptop
    logger.info("Initializing video stream", extra={"camera_source": 0})
    vs = VideoStream(src=0, framerate=10).start()
    # vs = VideoStream(usePiCamera=True).start()
    time.sleep(2.0)
    logger.info("Video stream initialized")
    
    # start the FPS counter
    fps = FPS().start()
    logger.info("Starting face recognition loop")
    
    # loop over frames from the video file stream
    while True:
        # grab the frame from the threaded video stream and resize it
        # to 500px (to speedup processing)
        frame = vs.read()
        frame = imutils.resize(frame, width=500)
        
        # Detect the fce boxes
        boxes = face_recognition.face_locations(frame)
        # compute the facial embeddings for each face bounding box
        encodings = face_recognition.face_encodings(frame, boxes)
        names = []
        
        logger.debug(
            "Frame processed",
            extra={"faces_detected": len(boxes)},
        )
        
        # loop over the facial embeddings
        for encoding in encodings:
            # attempt to match each face in the input image to our known
            # encodings
            matches = face_recognition.compare_faces(data["encodings"],
                                                     encoding)
            
            name = "unknown"  # if face is not recognized, then print Unknown
            
            # check to see if we have found a match
            if True in matches:
                # find the indexes of all matched faces then initialize a
                # dictionary to count the total number of times each face
                # was matched
                matchedIdxs = [i for (i, b) in enumerate(matches) if b]
                counts = {}
                
                # loop over the matched indexes and maintain a count for
                # each recognized face
                for i in matchedIdxs:
                    name = data["names"][i]
                    counts[name] = counts.get(name, 0) + 1
                
                # determine the recognized face with the largest number
                # of votes (note: in the event of an unlikely tie Python
                # will select first entry in the dictionary)
                name = max(counts, key=counts.get)
                
                # If someone in your dataset is identified, print their name on the screen
                if currentname != name:
                    currentname = name
                    logger.info(
                        "Face recognized",
                        extra={"person_name": name, "confidence_votes": counts},
                    )
                    audio.speak(currentname + "ich habe dich erkannt")
            
            # update the list of names
            names.append(name)
        
        # loop over the recognized faces
        for ((top, right, bottom, left), name) in zip(boxes, names):
            # draw the predicted face name on the image - color is in BGR
            cv2.rectangle(frame, (left, top), (right, bottom),
                          (0, 255, 225), 2)
            y = top - 15 if top - 15 > 15 else top + 15
            cv2.putText(frame, name, (left, y), cv2.FONT_HERSHEY_SIMPLEX,
                        .8, (0, 255, 255), 2)
        
        # display the image to our screen
        cv2.imshow("Facial Recognition is Running", frame)
        key = cv2.waitKey(1) & 0xFF
        
        # quit when 'q' key is pressed
        if key == ord("q"):
            logger.info("User requested quit")
            break
        
        # update the FPS counter
        fps.update()
    
    # stop the timer and display FPS information
    fps.stop()
    logger.info(
        "Face recognition session complete",
        extra={
            "elapsed_time": round(fps.elapsed(), 2),
            "approx_fps": round(fps.fps(), 2),
        },
    )
    
    # do a bit of cleanup
    cv2.destroyAllWindows()
    vs.stop()
    logger.info("Cleanup complete")


if __name__ == "__main__":
    # Initialize logging before running main
    setup_logging(log_level="INFO")
    main()
