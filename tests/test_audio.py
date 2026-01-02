import pytest
from unittest.mock import MagicMock, patch
from mycamera.audio import speak, initialize_audio

@patch('pyttsx3.init')
def test_speak_calls_engine(mock_init):
    """Verify speak() initializes and uses pyttsx3 engine."""
    mock_engine = MagicMock()
    mock_init.return_value = mock_engine
    
    speak("Hello test")
    
    mock_engine.say.assert_called_with("Hello test")
    mock_engine.runAndWait.assert_called()

@patch('pulsectl.Pulse')
def test_initialize_audio(mock_pulse_class):
    """Verify initialize_audio attempts to talk to PulseAudio."""
    mock_pulse = MagicMock()
    mock_pulse_class.return_value.__enter__.return_value = mock_pulse
    
    mock_sink = MagicMock()
    mock_pulse.sink_list.return_value = [mock_sink]
    
    initialize_audio()
    
    mock_pulse.volume_change_all_chans.assert_called()
