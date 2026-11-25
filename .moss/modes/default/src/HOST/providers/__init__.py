# Mode Provider manifest — mode-specific IoC provider declarations.
#
# Define Provider instances here to extend or override global providers.
# Matrix scans both global (MOSS.manifests.providers) and mode (HOST.providers),
# combining them at runtime.
#
# --
# Mode Provider manifest — mode-specific IoC declarations.
# Define Provider instances here to extend or override the global providers.
#
# Baseline audio/speech capabilities (tts/speech/player/capture) have moved to the
# project-level MOSS.manifests.providers — modes no longer need to redeclare them, just inherit.
# If a mode-specific override is needed, define a provider instance with the same name here
# (the later registration overrides the baseline).

from .default import audio_capture_provider

__all__ = ["audio_capture_provider"]
