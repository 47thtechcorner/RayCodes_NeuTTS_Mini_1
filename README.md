# NeuTTS Mini 1 — Local AI Voice Workstation

![License](https://img.shields.io/badge/License-NeuTTS_Open_1.1-00E5C3?style=flat-square)
![Backbone](https://img.shields.io/badge/Backbone-37M_Params-FF9F1C?style=flat-square)
![Footprint](https://img.shields.io/badge/Footprint-81_MB_Q8__0_GGUF-8B5CF6?style=flat-square)
![Device](https://img.shields.io/badge/Inference-CPU_First_No_GPU-22C55E?style=flat-square)

> Ultra-compact 37M-parameter local text-to-speech workstation powered by [neuphonic/neutts](https://github.com/neuphonic/neutts). Generates 24 kHz mono speech across 9 languages, clones voices from short recordings, and exports word-level subtitle timings directly on CPU without PyTorch or a dedicated GPU.

## 📊 Production Test Workflows

| Workflow | Capability Tested | Input Artifact | Expected Deliverable |
| --- | --- | --- | --- |
| Personal Voice Cloner | Copies a voice locally and saves it for reuse | Short clean voice clip with matching spoken words | Reusable voice profile and spoken channel intro |
| Space Mission Narrator | Reads dates, launch clocks, and rocket acronyms clearly | Real mission countdown timeline with flight milestones | Natural narrated mission briefing audio |
| Auto Subtitle Storyteller | Creates spoken narration and exact word start times together | Classic book opening passage full of punctuation | Narrated audio paired with synced caption timeline |

## Quick Start (Windows PowerShell)

Accept the license terms on [neuphonic/neutts-mini-1](https://huggingface.co/neuphonic/neutts-mini-1) before downloading weights.

### Step 1: Set Up Environment & Download Weights

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install neutts soundfile psutil huggingface_hub

hf auth login
hf download neuphonic/neutts-mini-1 neutts-backbone-q8_0.gguf neutts-decoder-q8_0.gguf neutts-voice-encoder-q8_0.gguf config.json SHA256SUMS --local-dir models
```

### Step 2: Run Production Pipeline

```powershell
python main.py
```

All generated audio clips, reusable voice profiles, caption files, and benchmark reports are saved inside `outputs/`.

## Practical Use Cases

- 🎙️ **Offline Tutorial Voiceovers:** Narrate screen recordings and walkthroughs locally with zero monthly cloud credits.
- 🌍 **Multilingual Announcements:** Generate short spoken prompts across 9 supported languages from one compact model.
- 🎬 **Auto-Synced Captions:** Produce narration and word-level subtitle timings in a single pass without running a separate transcription tool.
- 🔊 **Reusable Creator Voices:** Clone a permitted short voice sample once into a compact profile and reuse it across batches.
- ♿ **Accessibility Audio Guides:** Turn written manuals, schedules, and instructions into clear spoken guidance offline.

## Future Feature Roadmap

- ⚡ **Live Streaming Playback:** Add real-time audio playback using chunked streaming as soon as the first syllable arrives.
- 📄 **Document Ingestion:** Support direct extraction from PDF, DOCX, and CSV files before automatic sentence chunking.
- 🎛️ **Acronym Expansion Rules:** Add customizable pronunciation dictionaries for aerospace, medical, and technical abbreviations.
- 🗣️ **Multilingual Batch Runner:** Switch automatically between language codes and matching preset voices in one pass.
