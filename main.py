"""NeuTTS Mini 1 local voice workstation — loads downloaded weights from models/."""

import os
import re
import time
from pathlib import Path

import numpy as np  # pyright: ignore
import psutil  # pyright: ignore
import soundfile as sf  # pyright: ignore
from neutts import NeuTTSMini  # pyright: ignore

BASE_DIR = Path(__file__).parent.resolve()
MODELS_DIR = BASE_DIR / "models"
INPUTS_DIR = BASE_DIR / "inputs"
OUTPUTS_DIR = BASE_DIR / "outputs"


def verify_runtime() -> None:
    """Fail fast if downloaded local GGUF weights are missing."""
    required = ["neutts-backbone-q8_0.gguf", "neutts-decoder-q8_0.gguf", "config.json"]
    missing = [name for name in required if not (MODELS_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing local model files in {MODELS_DIR}: {', '.join(missing)}. "
            "Run: hf download neuphonic/neutts-mini-1 neutts-backbone-q8_0.gguf neutts-decoder-q8_0.gguf neutts-voice-encoder-q8_0.gguf config.json SHA256SUMS --local-dir models"
        )


def split_chunks(text: str, max_chars: int = 260) -> list[str]:
    """Split long passages into sentence-sized chunks suitable for <=30s calls."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    chunks, buf = [], ""
    for sent in sentences:
        if buf and len(buf) + len(sent) + 1 > max_chars:
            chunks.append(buf)
            buf = sent
        else:
            buf = f"{buf} {sent}".strip()
    if buf:
        chunks.append(buf)
    return chunks


def format_srt_time(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_srt(words: list[dict], words_per_cue: int = 6) -> str:
    lines = []
    for cue_idx, i in enumerate(range(0, len(words), words_per_cue), start=1):
        group = words[i : i + words_per_cue]
        start = format_srt_time(group[0]["start"])
        end = format_srt_time(group[-1]["end"])
        text = " ".join(w["text"] for w in group)
        lines.append(f"{cue_idx}\n{start} --> {end}\n{text}\n")
    return "\n".join(lines)


def save_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    """Save clean mono 16-bit PCM WAV compatible with all desktop players."""
    pcm = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    sf.write(str(path), pcm, sr, subtype="PCM_16", format="WAV")


def measure_stats(proc: psutil.Process, start_t: float, audio_len: int, sr: int) -> dict:
    elapsed = time.perf_counter() - start_t
    dur = audio_len / sr if sr else 0.0
    mem_mb = proc.memory_info().rss / (1024 * 1024)
    return {
        "generation_s": round(elapsed, 2),
        "audio_duration_s": round(dur, 2),
        "speed_x": round(dur / elapsed, 2) if elapsed > 0 else 0.0,
        "ram_peak_mb": round(mem_mb, 1),
    }


def task_1_creator_voice(tts: NeuTTSMini, proc: psutil.Process) -> dict:
    """Clone creator voice and speak an intro with readable SRT word timings."""
    ref_wav = INPUTS_DIR / "1_creator_voice.wav"
    ref_txt = (INPUTS_DIR / "1_creator_transcript.txt").read_text(encoding="utf-8").strip()
    mtv_path = MODELS_DIR / "creator_voice.mtv"
    out_wav = OUTPUTS_DIR / "1_creator_intro.wav"
    out_srt = OUTPUTS_DIR / "1_creator_intro.srt"

    intro = (
        "Welcome back to Ray Codes. "
        "This intro was cloned locally from six seconds of audio and generated without a GPU."
    )
    t0 = time.perf_counter()
    tts.add_voice(name="creator", audio=str(ref_wav), transcript=ref_txt, language="en", save_as=str(mtv_path))
    wav, words = tts.infer_with_words(intro, speaker="creator", language="en")
    save_wav(out_wav, wav, tts.sample_rate)
    word_list = [{"text": w.text, "start": float(w.start), "end": float(w.end)} for w in words]
    out_srt.write_text(build_srt(word_list), encoding="utf-8")

    return {
        "task": "1. Creator Voice Cloning",
        "deliverable": "1_creator_intro.wav + 1_creator_intro.srt",
        **measure_stats(proc, t0, len(wav), tts.sample_rate),
    }


def task_2_artemis_countdown(tts: NeuTTSMini, proc: psutil.Process) -> dict:
    """Narrate key NASA Artemis I mission milestones from the press-kit timeline."""
    src_text = (INPUTS_DIR / "2_artemis_timeline.txt").read_text(encoding="utf-8").strip()
    lines = [ln for ln in src_text.splitlines()[2:] if ln.strip()]
    out_wav = OUTPUTS_DIR / "2_artemis_countdown.wav"

    t0 = time.perf_counter()
    audio_parts = [tts.infer(chunk, speaker="oscar", language="en") for chunk in split_chunks(" ".join(lines))]
    full_wav = np.concatenate(audio_parts)
    save_wav(out_wav, full_wav, tts.sample_rate)

    return {
        "task": "2. Artemis Mission Countdown",
        "deliverable": "2_artemis_countdown.wav",
        **measure_stats(proc, t0, len(full_wav), tts.sample_rate),
    }


def task_3_marley_subtitles(tts: NeuTTSMini, proc: psutil.Process) -> dict:
    """Narrate opening Marley passage with word-level SRT timestamps."""
    src_text = (INPUTS_DIR / "3_marley_passage.txt").read_text(encoding="utf-8").strip()
    out_wav = OUTPUTS_DIR / "3_marley_narration.wav"
    out_srt = OUTPUTS_DIR / "3_marley_subtitles.srt"

    t0 = time.perf_counter()
    audio_parts, all_words, offset = [], [], 0.0
    for chunk in split_chunks(src_text):
        wav, words = tts.infer_with_words(chunk, speaker="oscar", language="en")
        audio_parts.append(wav)
        for w in words:
            all_words.append(
                {
                    "text": w.text,
                    "start": round(offset + float(w.start), 3),
                    "end": round(offset + float(w.end), 3),
                }
            )
        offset += len(wav) / tts.sample_rate

    full_wav = np.concatenate(audio_parts)
    save_wav(out_wav, full_wav, tts.sample_rate)
    out_srt.write_text(build_srt(all_words), encoding="utf-8")

    return {
        "task": "3. Word-Synchronised Subtitles",
        "deliverable": "3_marley_narration.wav + 3_marley_subtitles.srt",
        **measure_stats(proc, t0, len(full_wav), tts.sample_rate),
    }


def write_report(results: list[dict]) -> None:
    rows = [
        "# Generation Benchmark Report — NeuTTS Mini 1",
        "",
        "| Task | Deliverable | Audio Duration (sec) | Generation Time (sec) | Playback Speed | Model Memory Footprint |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        rows.append(
            f"| {r['task']} | {r['deliverable']} | {r['audio_duration_s']:.2f} | "
            f"{r['generation_s']:.2f} | {r['speed_x']:.2f}x real-time | {r['ram_peak_mb']:.1f} MB RAM |"
        )
    (OUTPUTS_DIR / "generation_benchmark_report.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


TASKS = [task_1_creator_voice, task_2_artemis_countdown, task_3_marley_subtitles]


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    verify_runtime()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    proc = psutil.Process(os.getpid())
    tts = NeuTTSMini(str(MODELS_DIR))
    results = [fn(tts, proc) for fn in TASKS]
    write_report(results)
    print(f"Completed {len(results)} tasks. Outputs saved in {OUTPUTS_DIR}.")


if __name__ == "__main__":
    main()
