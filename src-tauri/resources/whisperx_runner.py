"""WhisperX runner used by Simple AI WhisperX GUI.

Runs the same pipeline as the `whisperx` CLI (transcribe -> align -> diarize -> write all
output formats) but exposes decoding options the CLI does not, most importantly
`repetition_penalty`, which stops Whisper from looping ("nie, nie, nie, ...") when hotwords
are used.

The Hugging Face token is read from the HF_TOKEN environment variable (or the token saved by
`hf auth login`) so it never appears on the command line.
"""

import argparse
import gc
import logging
import os
import sys


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio")
    p.add_argument("--model", default="large-v3")
    p.add_argument("--language", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--compute_type", default="float16")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--vad_method", default="pyannote", choices=["pyannote", "silero"])
    p.add_argument("--repetition_penalty", type=float, default=1.0)
    p.add_argument("--hotwords", default=None)
    p.add_argument("--diarize", action="store_true")
    p.add_argument("--min_speakers", type=int, default=None)
    p.add_argument("--max_speakers", type=int, default=None)
    return p.parse_args()


def free_gpu():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    log = logging.getLogger("whisperx.runner")

    import whisperx
    from whisperx.diarize import DiarizationPipeline
    from whisperx.utils import get_writer

    asr_options = {"repetition_penalty": args.repetition_penalty, "hotwords": args.hotwords}
    model = whisperx.load_model(
        args.model,
        args.device,
        compute_type=args.compute_type,
        language=args.language,
        asr_options=asr_options,
        vad_method=args.vad_method,
    )

    audio = whisperx.load_audio(args.audio)
    log.info("Performing transcription...")
    result = model.transcribe(audio, batch_size=args.batch_size, verbose=True)
    language = result["language"]
    del model
    free_gpu()

    if result["segments"]:
        log.info("Performing alignment...")
        align_model, metadata = whisperx.load_align_model(language_code=language, device=args.device)
        result = whisperx.align(result["segments"], align_model, metadata, audio, args.device)
        del align_model
        free_gpu()

    if args.diarize:
        log.info("Performing diarization...")
        pipeline = DiarizationPipeline(token=os.environ.get("HF_TOKEN") or None, device=args.device)
        last_pct = [-1]

        def report(pct):
            if int(pct) > last_pct[0]:
                last_pct[0] = int(pct)
                print(f"Diarization progress: {int(pct)}%", flush=True)

        diarize_segments = pipeline(
            audio,
            min_speakers=args.min_speakers,
            max_speakers=args.max_speakers,
            progress_callback=report,
        )
        result = whisperx.assign_word_speakers(diarize_segments, result)
        del pipeline
        free_gpu()

    result["language"] = language
    os.makedirs(args.output_dir, exist_ok=True)
    writer = get_writer("all", args.output_dir)
    writer(result, args.audio, {"highlight_words": False, "max_line_count": None, "max_line_width": None})
    log.info("Done.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
