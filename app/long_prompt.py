"""A long video's prompts: each clip is told only its own part of the story.

The model makes at most 15 seconds at a time, so a longer job is a chain of clips (server.long_take). When the
beats box is empty, “Segment N” / “SEGMENT N (m:ss–m:ss)” headings in the prompt are read as those beats, and each
part is given the shared header plus only its own section. Absolute timestamps and title lines are taken out of
each part. A part that opens on the last frame of the one before is told it continues from the previous shot, not
that it starts at 0.00 seconds. “Mouths stay closed.” is placed before a title card so it is not written on the card.
"""

from __future__ import annotations

import re

# Same words as server.LEAD: a first frame at the start of a clip. A chained part uses CONTINUE instead.
LEAD = "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
CONTINUE = ("For the target video, continuing from the previous shot, <Picture 1> (from [Shot 1]) "
            "is fully referenced.")
QUIET = "Mouths stay closed."

SEGMENT_HEAD = re.compile(
    r"(?im)(?:(?<=^)|(?<=\n)|(?<=[|]))[ \t]*(?:[•\-\*][ \t]*)?(?:Segment|SEGMENT)[ \t]+(?P<n>\d+)"
    r"(?:[ \t]*\((?P<t>\d{1,2}:\d{2}\s*[-–—]\s*\d{1,2}:\d{2})\))?[ \t]*:?[ \t]*(?P<rest>[^\n]*)"
)
TIMESTAMP_LINE = re.compile(r"(?m)^[ \t]*\d{1,2}:\d{2}(?:\s*[-–—]\s*\d{1,2}:\d{2})?[ \t]*$")
TIMESTAMP = re.compile(r"\(\s*\d{1,2}:\d{2}\s*[-–—]\s*\d{1,2}:\d{2}\s*\)|\b\d{1,2}:\d{2}(?:\s*[-–—]\s*\d{1,2}:\d{2})?\b")
FOOTER_HEAD = re.compile(r"(?im)^(overall_soundscape|non_diegetic_music)\s*:")
# Directions to the app (how to split or join), not to the model
INSTRUCTION = re.compile(
    r"(?im)^[ \t]*(?:[•\-\*][ \t]*)?(?:"
    r"generate as (?:two|2|\d+) separate clips\b.*|"
    r"keep the two segments as separate(?: generations)?\b.*|"
    r".*\b(?:then stitch|stitch(?:ed)? together)\b.*|"
    r"the hard cut and silence between them\b.*"
    r")\s*$"
)
# A line that is only a run-time or format label, often pipe-separated
META_BIT = re.compile(
    r"(?i)^(?:\d+\s*[-–—]?\s*)?(?:\d+\s*)?second(?:s)?\s+trailer$"
    r"|^(?:two|2|\d+)\s+\d+\s*[-–—]?\s*second(?:s)?\s+segments?$"
    r"|^written for minimax(?:\s+h3)?$"
    r"|^\d+\s*[-–—]\s*second(?:s)?\s+segments?$"
)
KEEP_HEADING = re.compile(
    r"(?i)^(tone|style|soundtrack|figure|segment|overall_|non_diegetic|detailed_|prompt|camera|action)\b"
)
TITLE_CARD = re.compile(r"(?i)(?<![A-Za-z])Title card\b")
# A short ALL-CAPS title, allowing a leading MiniMax shot prefix
SHOT_PREFIX = re.compile(
    r"^((?:integrated_multimodal_description:\s*)?(?:\[Shot 1\]\s*)?)", re.IGNORECASE
)


def _blank(text: str) -> str:
    """Collapse runs of blank lines and trim."""

    return re.sub(r"\n{3,}", "\n\n", (text or "").strip())


def strip_timestamps(text: str) -> str:
    """Take absolute m:ss markers (and m:ss–m:ss ranges) out of a part's prompt, leaving the words."""

    text = TIMESTAMP_LINE.sub("", text or "")
    text = TIMESTAMP.sub("", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return _blank(text)


def _meta_line(line: str) -> bool:
    bits = [part.strip() for part in line.strip().strip("|").split("|") if part.strip()]
    return bool(bits) and all(META_BIT.match(part) for part in bits)


def _title_line(line: str) -> str | None:
    """None to drop the line, or the line with a trailing ALL-CAPS title taken off (prefix kept)."""

    stripped = line.strip()
    if not stripped or _meta_line(stripped):
        return None
    prefix = SHOT_PREFIX.match(stripped)
    rest = stripped[prefix.end():].strip() if prefix else stripped
    head = prefix.group(1) if prefix else ""
    if not rest:
        return head.rstrip() or None
    if KEEP_HEADING.match(rest):
        return line
    # a short title in all caps (optional “the”), not a sentence
    letters = re.sub(r"[^A-Za-z]", "", rest)
    if (len(rest) <= 48 and letters and rest == rest.upper() and not re.search(r"[.!?]", rest)
            and len(rest.split()) <= 8):
        return head.rstrip() or None
    return line


def strip_title_lines(text: str) -> str:
    """Drop format/title headings (a name in all caps, “30-second trailer”) that the model typesets as a card.

    An explicit “Title card:” block in a part is kept: that is a direction for the end of the clip.
    """

    kept = []
    for line in (text or "").splitlines():
        if TITLE_CARD.search("\n" + line):
            kept.append(line)
            continue
        revised = _title_line(line)
        if revised is None:
            continue
        kept.append(revised)
    return _blank("\n".join(kept))


def _drop_instructions(text: str) -> str:
    return _blank("\n".join(line for line in (text or "").splitlines() if not INSTRUCTION.match(line)))


def place_quiet(shot: str, sentence: str = QUIET) -> str:
    """Put the closed-mouths line in the shot where it will not be read as on-screen text.

    Appended at the end, unless a title card is already in the shot: then it stands just before that card.
    """

    sentence = (sentence or "").strip()
    if not sentence:
        return shot
    if sentence[-1] not in ".!?":
        sentence += "."
    found = TITLE_CARD.search(shot or "")
    if found:
        at = found.start()
        before = (shot or "")[:at].rstrip()
        after = (shot or "")[at:].lstrip()
        return _blank(f"{before} {sentence}\n{after}")
    return _blank(((shot or "").rstrip() + " " + sentence).strip())


def rescue_quiet(text: str, sentence: str = QUIET) -> str:
    """If the closed-mouths line was already joined to a title card, move it to just before the card."""

    if not text or sentence not in text:
        return text or ""
    pattern = re.compile(
        r"(?is)(?P<pre>^|\n)(?P<card>[ \t]*Title card\b[^\n]*\n)(?P<body>.*?)(?P<quiet>\s*" + re.escape(sentence) + r")"
    )

    def moved(match: re.Match) -> str:
        body = match.group("body")
        if "overall_soundscape" in body or "non_diegetic_music" in body or body.count("\n") > 6:
            return match.group(0)
        cleaned = body.replace(sentence, "")
        cleaned = "\n".join(line.rstrip() for line in cleaned.splitlines())
        return f"{match.group('pre')}{sentence}\n{match.group('card')}{_blank(cleaned)}"

    return pattern.sub(moved, text, count=1)


def _footer_at(text: str) -> int:
    """The start of a trailing soundscape/music block, or -1."""

    for match in FOOTER_HEAD.finditer(text or ""):
        rest = (text or "")[match.start():]
        if SEGMENT_HEAD.search(rest):
            continue
        if re.search(r"(?im)^(integrated_multimodal_description|detailed_description)\s*:", rest):
            continue
        return match.start()  # the first trailing field (soundscape, then music)
    return -1


def parse(prompt: str) -> tuple[str, list[str], str]:
    """The shared header, one body per segment number, and a trailing soundscape/music footer.

    An empty segment list means the prompt had fewer than two Segment / SEGMENT headings.
    """

    text = prompt or ""
    hits = list(SEGMENT_HEAD.finditer(text))
    numbers = {int(hit.group("n")) for hit in hits}
    if len(numbers) < 2:
        return text, [], ""
    first = hits[0].start()
    # if the match ate a leading “|”, leave it out of the header
    header = text[:first].rstrip(" \t|")
    tail = text[hits[-1].end():]
    footer = ""
    cut = _footer_at(tail)
    # a footer may begin after the last body, which itself ends at the footer
    end = len(text)
    if cut >= 0:
        footer = tail[cut:]
        end = hits[-1].end() + cut

    groups: dict[int, list[str]] = {}
    for index, hit in enumerate(hits):
        stop = hits[index + 1].start() if index + 1 < len(hits) else end
        body = " ".join(part for part in ((hit.group("rest") or "").strip().strip("“”\"'"), text[hit.end():stop]) if part)
        body = _drop_instructions(body)
        body = strip_timestamps(body)
        if body:
            groups.setdefault(int(hit.group("n")), []).append(body)
    segments = []
    for number in sorted(groups):
        pieces, seen = [], []
        for piece in groups[number]:
            compact = re.sub(r"\s+", " ", piece).strip()
            if compact and compact not in seen:
                pieces.append(piece)
                seen.append(compact)
        # drop a short teaser already contained in a longer block (compare compacted text, not the raw lines)
        kept = []
        for piece, compact in zip(pieces, seen):
            if any(compact != other and compact in other for other in seen):
                continue
            kept.append(piece)
        if kept:
            segments.append(_blank("\n\n".join(kept)))
    header = _drop_instructions(strip_title_lines(strip_timestamps(header)))
    footer = _blank(footer)
    if len(segments) < 2:
        return text, [], ""
    return header, segments, footer


def segment_beats(prompt: str) -> list[str]:
    """The body of each Segment / SEGMENT block, or an empty list when there are fewer than two."""

    return parse(prompt)[1]


def adopt_beats(params: dict) -> list[str]:
    """The beats a long job will use: the box if it has lines, otherwise Segment blocks in the prompt.

    ``params['beats']`` is updated in place, so the queued job records what will be used.
    """

    beats = [line.strip() for line in (params.get("beats") or []) if str(line).strip()]
    if not beats:
        beats = segment_beats(params.get("prompt") or "")
    params["beats"] = beats
    return beats


def _join(header: str, body: str, footer: str) -> str:
    header, body, footer = (header or "").strip(), (body or "").strip(), (footer or "").strip()
    if header and body and re.search(r"\[Shot 1\]\s*$", header):
        text = re.sub(r"\[Shot 1\]\s*$", "[Shot 1] " + body, header, count=1)
    else:
        text = "\n\n".join(part for part in (header, body) if part)
    if footer:
        text = text.rstrip() + "\n\n" + footer
    return _blank(text)


def _finish(text: str) -> str:
    return _blank(rescue_quiet(strip_timestamps(strip_title_lines(text))))


def parts(prompt: str, beats: list[str] | None, count: int) -> list[str]:
    """The prompt for each part of a long video, ``count`` long."""

    if count < 1:
        return []
    header, segments, footer = parse(prompt or "")
    if len(segments) >= 2:
        return [_finish(_join(header, segments[min(index, len(segments) - 1)], footer)) for index in range(count)]
    cleaned = _finish(prompt or "")
    beats = [line.strip() for line in (beats or []) if str(line).strip()]
    if not beats:
        return [cleaned] * count
    out = []
    for index in range(count):
        beat = f"In this part of the video: {beats[min(index, len(beats) - 1)].rstrip('.')}."
        if "[Shot 1] " in cleaned:
            out.append(cleaned.replace("[Shot 1] ", f"[Shot 1] {beat} ", 1))
        else:
            out.append(f"{beat} {cleaned}" if cleaned else beat)
    return out


def with_picture(prompt: str, chained: bool, lead: str = LEAD) -> str:
    """Open a part that has a first-frame picture. A chained part continues from the previous shot."""

    prompt = prompt or ""
    if prompt.startswith("For the target video"):
        if chained and prompt.startswith(LEAD):
            return CONTINUE + prompt[len(LEAD):]
        return prompt
    return f"{CONTINUE if chained else lead}\n\n{prompt}"
