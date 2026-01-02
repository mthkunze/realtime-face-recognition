import pyttsx3
import pulsectl

# Voice rate configuration
newVoiceRate = 150


def initialize_audio():
    """Initialize audio system by adjusting volume."""
    with pulsectl.Pulse('volume-increaser') as pulse:
        for sink in pulse.sink_list():
            # Volume is usually in 0-1.0 range, with >1.0 being soft-boosted
            pulse.volume_change_all_chans(sink, 0.1)


def speak(text):
    """Speak the given text using text-to-speech."""
    engine = pyttsx3.init()
    # for voice in engine.getProperty('voices'):
    #     print(voice)
    engine.setProperty('voice', "de")
    engine.setProperty('rate', newVoiceRate)
    engine.say(text)
    engine.runAndWait()


# Example usage (commented out)
# if __name__ == "__main__":
#     initialize_audio()
#     text = 'Ach Martin du bist es'
#     speak(text)

