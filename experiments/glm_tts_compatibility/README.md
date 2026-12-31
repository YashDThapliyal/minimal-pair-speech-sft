# GLM-TTS Compatibility Experiment

This folder contains the GLM-TTS phoneme compatibility notebook.

## Purpose

The goal was to evaluate whether GLM-TTS could support the same larger pipeline goal as Piper:

```text
text or phoneme input -> phoneme-aware synthesis -> audio output
```

The current conclusion is that GLM-TTS is less suitable as the immediate English-first backend for this repository because the Piper path exposes a clearer eSpeak-based phoneme frontend and internal phoneme ID sequence.

## How To Run

Open the notebook:

```text
experiments/glm_tts_compatibility/GLM_TTS_Phoneme_Compatibility_Study.ipynb
```

Run it in a notebook environment with the dependencies described inside the notebook.

## Relationship To The Main Pipeline

This experiment is supporting research. The main batch data generator now lives at the repository root and runs with:

```bash
python -m synthetic_phoneme_pipeline generate ...
```

Use this notebook only when revisiting alternate TTS backends.
