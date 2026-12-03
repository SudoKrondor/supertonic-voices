"""Pack fitted voices into a voice.bin for sherpa-onnx's Supertonic 3 engine.

Ids 0-9 are the 10 upstream presets (F1-F5, M1-M5), unchanged, so anything that already uses them keeps
working. The voices you name follow as ids 10, 11, ... in the order given.

    .venv/bin/python scripts/pack_voices.py OUT.bin VOICE [VOICE ...]
    .venv/bin/python scripts/pack_voices.py OUT.bin --no-presets VOICE [VOICE ...]     # your voices from id 0

A VOICE is a name fitted by step5_fit_kokoro.py (out/step5/<VOICE>/<VOICE>.json) or a path to any voice
JSON in Supertonic's format, such as model/voice_styles/F1.json. The presets come from the upstream
voice.bin (config.UPSTREAM_VOICE_BIN, or UPSTREAM_VOICE_BIN).

Pacing (style_dp) sets only how long each sentence takes. By default every voice you name gets the average
pacing of the presets of its gender (F1-F5 or M1-M5), not its fitted pacing: the fit copies the source
speaker's rate, and Kokoro's ~12% faster pace made Elite Intel's voices sound like salesmen rather than a
ship AI, with pauses cut short. Timbre and intonation (style_ttl) are unchanged. Gender comes from the
voice's clips (gender.txt) or the Kokoro cast. Pass --pacing fitted to keep each voice's own pacing.

To use it, put OUT.bin in the int8 model folder as voice.bin and pick the voice with its speaker id (sid).
"""

import argparse
from pathlib import Path

import numpy as np

import voicebin
from cast import gender
from config import OUT, UPSTREAM_VOICE_BIN


def voice_json(voice: str) -> Path:
    path = Path(voice)
    if path.suffix == ".json":
        if not path.exists():
            raise SystemExit(f"{path} not found")
        return path
    path = OUT / "step5" / voice / f"{voice}.json"
    if not path.exists():
        raise SystemExit(f"{voice} is not fitted yet ({path} not found)")
    return path


def preset_pacing(preset_dp: np.ndarray) -> dict[str, np.ndarray]:
    """The mean pacing of F1-F5 and of M1-M5 [1,8,16], rows back on unit length like every preset's."""
    def unit_mean(d):
        m = d.mean(0, keepdims=True)
        return m / np.linalg.norm(m, axis=-1, keepdims=True)
    return {"f": unit_mean(preset_dp[0:5]), "m": unit_mean(preset_dp[5:10])}


def pacing_for(voice: str, fitted: np.ndarray, by_gender: dict[str, np.ndarray]) -> np.ndarray:
    name = Path(voice).stem
    if name in voicebin.PRESETS:
        return fitted                       # a preset JSON already has preset pacing
    g = gender(name)
    if g is None:
        raise SystemExit(f"{voice}: gender unknown, so its preset pacing can't be chosen. Put m or f in "
                         f"its clips' gender.txt, or pass --pacing fitted")
    return by_gender[g]


def pack(out: Path, voices: list[str], presets: bool = True, pacing: str = "preset") -> list[tuple[int, str]]:
    """Write out; return (speaker id, voice) for every speaker in it."""
    ttl, dp, ids = [], [], []
    preset_ttl, preset_dp = voicebin.upstream_presets(UPSTREAM_VOICE_BIN)
    by_gender = preset_pacing(preset_dp)
    if presets:
        ttl.append(preset_ttl)
        dp.append(preset_dp)
        ids += list(enumerate(voicebin.PRESETS))
    for v in voices:
        t, d = voicebin.load_voice_json(voice_json(v))
        ttl.append(t)
        dp.append(d if pacing == "fitted" else pacing_for(v, d, by_gender))
        ids.append((len(ids), Path(v).stem))
    out.parent.mkdir(parents=True, exist_ok=True)
    voicebin.write(out, np.concatenate(ttl), np.concatenate(dp))
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack fitted voices into a Supertonic voice.bin.")
    ap.add_argument("out", type=Path, help="the voice.bin to write")
    ap.add_argument("voices", nargs="+", help="fitted voice names or voice JSON paths, in speaker-id order")
    ap.add_argument("--no-presets", action="store_true", help="leave out the 10 upstream presets")
    ap.add_argument("--pacing", choices=["preset", "fitted"], default="preset",
                    help="preset (default): the mean pacing of the voice's gender's presets; "
                         "fitted: the voice's own fitted pacing")
    a = ap.parse_args()
    ids = pack(a.out, a.voices, presets=not a.no_presets, pacing=a.pacing)
    print(f"wrote {a.out}: {len(ids)} speakers, {a.pacing} pacing")
    for sid, name in ids:
        print(f"  sid {sid:>3}  {name}")


if __name__ == "__main__":
    main()
