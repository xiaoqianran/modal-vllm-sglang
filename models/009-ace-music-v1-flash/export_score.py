# /// script
# requires-python = ">=3.11"
# dependencies = ["music21>=9.7,<11", "mido>=1.3"]
# ///
"""Convert one saved ACE session offline; never submit a second GPU job."""

import argparse
import base64
import json
import re
from pathlib import Path

import mido
from music21 import chord, clef, converter, harmony, instrument, metadata, stream, tempo


def piano_score(source, title, seconds):
    # ACE alternates named V: blocks. music21 expects a contiguous part.
    header, voices = [], {}
    current = header
    for line in source.splitlines():
        voice = re.match(r"^V:\s*(\S+)", line)
        if voice:
            current = voices.setdefault(voice[1], [])
        elif line.startswith("K:"):
            header.append(line)
        elif line.strip() and not line.startswith("%"):
            current.append(line)
    if not voices:
        return converter.parseData(source, format="abc")
    result = stream.Score()
    result.metadata = metadata.Metadata()
    result.metadata.title = title
    for lines in voices.values():
        if not lines:
            continue
        part = converter.parseData(
            "\n".join(header + lines) + "\n", format="abc"
        ).parts[0]
        for mark in list(part.recurse().getElementsByClass(tempo.MetronomeMark)):
            mark.activeSite.remove(mark)
        symbols = list(part.recurse().getElementsByClass(harmony.ChordSymbol))
        if symbols and not any(n.isNote for n in part.recurse().notes):
            # Realize the harmony-only staff as quiet left-hand chords.
            for symbol in symbols:
                measure = symbol.activeSite
                rest = next(
                    (
                        r
                        for r in measure.notesAndRests
                        if r.isRest and r.offset == symbol.offset
                    ),
                    None,
                )
                if rest is None:
                    continue
                block = chord.Chord([p.transpose(-12) for p in symbol.pitches])
                block.quarterLength = rest.quarterLength
                block.volume.velocity = 42
                measure.replace(rest, block)
                measure.remove(symbol)
            for c in list(part.recurse().getElementsByClass(clef.Clef)):
                c.activeSite.replace(c, clef.BassClef())
        from music21 import meter

        for m in part.getElementsByClass(stream.Measure):
            if m.timeSignature:
                m.timeSignature = meter.TimeSignature(m.timeSignature.ratioString)
        part.insert(0, instrument.Piano())
        result.insert(0, part)
    # Fit the notated span to the requested recording length.
    print("parts", [(p.highestTime, len(p.recurse().notes)) for p in result.parts])
    for part in result.parts:
        part.getElementsByClass(stream.Measure).first().insert(
            0,
            tempo.MetronomeMark(
                number=round(60 * float(result.highestTime) / seconds, 4)
            ),
        )
    return result


def export(folder, grand=None):
    data = json.loads((folder / "session.json").read_text(encoding="utf8"))
    source = data["job"].get("score")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("ACE returned no ABC score. FLAC and session retained.")
    title = folder.name
    stem = folder / title
    stem.with_suffix(".abc").write_text(source, encoding="utf8")
    score = piano_score(source, title, data["payload"]["duration"])
    mid = stem.with_suffix(".mid")
    score.write("midi", fp=str(mid))
    score.write("musicxml", fp=str(stem.with_suffix(".musicxml")))
    midi = mido.MidiFile(mid)
    for track in midi.tracks:
        if track and track[-1].type == "end_of_track":
            track[-1].time = 0
    midi.save(mid)
    notes = [m.note for m in midi if m.type == "note_on" and m.velocity]
    if not 0 < len(notes) <= 4096 or min(notes) < 21 or max(notes) > 108:
        raise ValueError("Score outside Open Grand limits")
    print(f"{title}: {len(notes)} notes, {midi.length:.2f} seconds")
    if grand:
        if not (grand / "apps/life/index.html").is_file():
            raise ValueError("Expected AgentScape repository root")
        dest = grand / "public/ace-piano"
        dest.mkdir(exist_ok=True)
        packet = {"title": title, "midi": base64.b64encode(mid.read_bytes()).decode()}
        temp = dest / (title + ".tmp")
        temp.write_text(json.dumps(packet), encoding="utf8")
        temp.replace(dest / "latest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--grand", type=Path)
    args = parser.parse_args()
    export(args.folder, args.grand)
