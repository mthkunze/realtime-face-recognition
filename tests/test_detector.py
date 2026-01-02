import pytest
from unittest.mock import MagicMock, patch
from mycamera.detector import _recognize_face, recognize_faces
import numpy as np
from pathlib import Path

def test_recognize_face_voting_logic(mock_encodings):
    """Test the voting logic of _recognize_face helper."""
    # Pattern that should match Person1
    match_encoding = np.zeros(128)
    
    # Mocking face_recognition.compare_faces
    with patch('face_recognition.compare_faces') as mock_compare:
        # First two match (Person1), third doesn't (Person2)
        mock_compare.return_value = [True, True, False]
        
        result = _recognize_face(match_encoding, mock_encodings)
        assert result == "Person1"

def test_recognize_face_no_match(mock_encodings):
    """Test _recognize_face when no matches are found."""
    match_encoding = np.zeros(128)
    
    with patch('face_recognition.compare_faces') as mock_compare:
        mock_compare.return_value = [False, False, False]
        
        result = _recognize_face(match_encoding, mock_encodings)
        assert result is None

@patch('face_recognition.load_image_file')
@patch('face_recognition.face_locations')
@patch('face_recognition.face_encodings')
@patch('pickle.load')
@patch('pathlib.Path.open')
def test_recognize_faces_integration(mock_open, mock_pickle, mock_enc, mock_loc, mock_load, mock_encodings):
    """Integration test for recognize_faces module (mocked)."""
    mock_pickle.return_value = mock_encodings
    mock_load.return_value = MagicMock()
    mock_loc.return_value = [(0, 10, 10, 0)]
    mock_enc.return_value = [np.zeros(128)]
    
    # We shouldn't actually need to call it if we mock deep enough, 
    # but let's verify it runs without error with mocks
    with patch('face_recognition.compare_faces', return_value=[True, True, False]):
        recognize_faces("fake_path.jpg", model="hog")
        # If it reaches here without crash, basic flow is OK
