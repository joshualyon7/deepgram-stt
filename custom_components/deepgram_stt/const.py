"""Constants for Deepgram STT integration."""

DOMAIN = "deepgram_stt"

# API Configuration
DEFAULT_MODEL = "nova-3"
DEFAULT_LANGUAGE = "en"
DEFAULT_ENCODING = "linear16"
DEFAULT_SAMPLE_RATE = 16000

# Streaming Configuration
AUDIO_IDLE_TIMEOUT = 10.0
TRANSCRIPT_TIMEOUT = 5

# Config Keys
CONF_API_KEY = "api_key"
CONF_MODEL = "model"
CONF_LANGUAGE = "language"
