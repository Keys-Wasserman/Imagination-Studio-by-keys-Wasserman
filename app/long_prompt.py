"""A long video's prompts: each clip is told only its own part of the story.

The model makes at most 15 seconds at a time, so a longer job is a chain of clips (server.long_take). When the
beats box is empty, “Segment N” / “SEGMENT N (m:ss–m:ss)” headings in the prompt are read as those beats, and each
part is given the shared header plus only its own section. Absolute timestamps inside a Segment become beats timed
from the start of that part (“0:15–0:19” in a segment that starts at 0:15 is “00:00–00:04 of this part”); only a
time that cannot be placed in its part is taken out. Title lines are taken out of each part. A part that opens on
the last frame of the one before is told it continues from the previous shot, not that it starts at 0.00 seconds.
“Mouths stay closed.” is placed before a title card so it is not written on the card.

A long video's parts open on the last frame of the part before by default (a chain). ``part_starts`` decides, per
part, whether that happens: the segment board's ``start`` (“previous”, “text”, “image”) when the job carries it,
otherwise a part whose own text opens on a hard cut, on black or in a new scene starts fresh. The first part is
never chained.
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
# one clock time, with an optional range end and optional surrounding brackets
CLOCK = re.compile(
    r"(?P<open>[(\[]?)(?P<a>\d{1,2}:\d{2})(?:\s*(?P<dash>[-–—])\s*(?P<b>\d{1,2}:\d{2}))?(?P<close>[)\]]?)"
)
RANGE = re.compile(r"(?P<a>\d{1,2}:\d{2})\s*[-–—]\s*(?P<b>\d{1,2}:\d{2})")
# a beat we wrote ourselves: never read it as an absolute time again
RELATIVE_MARK = " of this part"
RELATIVE = re.compile(r"\b\d{2}:\d{2}(?:\s*[-–—]\s*\d{2}:\d{2})?" + RELATIVE_MARK)
DEFAULT_PART_SECONDS = 15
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


def _clock(token: str) -> int:
    """Seconds for an ``m:ss`` clock time."""

    minutes, seconds = token.split(":")
    return int(minutes) * 60 + int(seconds)


def _relative_clock(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def _heading_range(hit: re.Match) -> tuple[int, int] | None:
    """The ``(start, end)`` seconds of a Segment heading's ``(m:ss–m:ss)``, or None."""

    found = RANGE.search(hit.group("t") or "")
    if not found:
        return None
    start, end = _clock(found.group("a")), _clock(found.group("b"))
    return (start, end) if end > start else None


def _tidy(text: str) -> str:
    """Trailing spaces off each line, runs of blank lines collapsed, trimmed. Line breaks are kept."""

    text = re.sub(r"[ \t]+\n", "\n", text or "")
    return _blank(text)


def relativize_timestamps(text: str, start: float, length: float | None = None) -> str:
    """Rewrite absolute m:ss markers as beats timed from the start of this part, and keep them.

    A marker inside the part ``[start, start + length]`` becomes e.g. ``00:00–00:04 of this part``. A range that
    runs past the end of the part is clipped to the part. A marker that cannot be placed in the part (before its
    start, or at or after its end) is taken out, as every marker was before. Beats already written are left alone.
    """

    text = text or ""
    kept: list[str] = []

    def protect(match: re.Match) -> str:
        kept.append(match.group(0))
        return f"\x00{len(kept) - 1}\x00"

    masked = RELATIVE.sub(protect, text)
    slack = 0.5

    def rewrite(match: re.Match) -> str:
        a = _clock(match.group("a")) - start
        b = _clock(match.group("b")) - start if match.group("b") else None
        if a < -slack:
            return ""
        if length is not None:
            if a > length + slack:  # a beat at the very end of the part is kept
                return ""
            if b is not None and b > length:
                b = length
        if b is not None and b < a - slack:
            return ""
        if b is not None and b <= a:
            b = None  # clipped to a point at the end of the part: keep it as a point beat
        beat = _relative_clock(a) + (f"–{_relative_clock(b)}" if b is not None else "") + RELATIVE_MARK
        opened, closed = match.group("open"), match.group("close")
        if opened and closed and (opened, closed) in (("(", ")"), ("[", "]")):
            return f"{opened}{beat}{closed}"
        return beat

    out = CLOCK.sub(rewrite, masked)
    out = re.sub(r"\x00(\d+)\x00", lambda m: kept[int(m.group(1))], out)
    return _tidy(out)


def _part_windows(numbers: list[int], ranges: dict[int, tuple[int, int]],
                  piece_seconds: list[float] | None) -> dict[int, tuple[float, float]]:
    """For each segment number (in order), the ``(start, length)`` of its part on the show clock.

    A heading's own ``(m:ss–m:ss)`` wins. Otherwise the parts are laid end to end from 0 using the rendered piece
    lengths when known, else 15 seconds each.
    """

    windows: dict[int, tuple[float, float]] = {}
    cursor = 0.0
    for index, number in enumerate(numbers):
        if piece_seconds and index < len(piece_seconds):
            length = float(piece_seconds[index])
        else:
            length = float(DEFAULT_PART_SECONDS)
        if number in ranges:
            start, end = ranges[number]
            windows[number] = (float(start), float(end - start))
            cursor = float(end)
        else:
            windows[number] = (cursor, length)
            cursor += length
    return windows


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


def parse(prompt: str, piece_seconds: list[float] | None = None) -> tuple[str, list[str], str]:
    """The shared header, one body per segment number, and a trailing soundscape/music footer.

    An empty segment list means the prompt had fewer than two Segment / SEGMENT headings. Timestamps inside a
    segment are rewritten as beats timed from the start of that segment's part (``piece_seconds``: the rendered
    length of each part, when known).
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
    ranges: dict[int, tuple[int, int]] = {}
    for index, hit in enumerate(hits):
        stop = hits[index + 1].start() if index + 1 < len(hits) else end
        body = " ".join(part for part in ((hit.group("rest") or "").strip().strip("“”\"'"), text[hit.end():stop]) if part)
        body = _drop_instructions(body)
        if body:
            groups.setdefault(int(hit.group("n")), []).append(body)
        span = _heading_range(hit)
        if span and int(hit.group("n")) not in ranges:
            ranges[int(hit.group("n"))] = span
    ordered = sorted(groups)
    windows = _part_windows(ordered, ranges, piece_seconds)
    segments = []
    for number in ordered:
        start, length = windows[number]
        pieces, seen = [], []
        for piece in groups[number]:
            piece = relativize_timestamps(piece, start, length)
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


def _finish(text: str, keep_relative: bool = False) -> str:
    """Title lines out, the closed-mouths line rescued. Absolute timestamps out too, unless ``keep_relative``:
    then the beats ``relativize_timestamps`` wrote for a segment stay, and only other markers go."""

    if keep_relative:
        return _blank(rescue_quiet(strip_title_lines(_strip_unplaced(text))))
    return _blank(rescue_quiet(strip_timestamps(strip_title_lines(text))))


def _strip_unplaced(text: str) -> str:
    """Take out clock markers that are not beats of this part (a beat carries `` of this part``)."""

    kept: list[str] = []

    def protect(match: re.Match) -> str:
        kept.append(match.group(0))
        return f"\x00{len(kept) - 1}\x00"

    masked = RELATIVE.sub(protect, text or "")
    masked = strip_timestamps(masked)
    return re.sub(r"\x00(\d+)\x00", lambda m: kept[int(m.group(1))], masked)


def parts(prompt: str, beats: list[str] | None, count: int, piece_seconds: list[float] | None = None) -> list[str]:
    """The prompt for each part of a long video, ``count`` long.

    ``piece_seconds``: the rendered length of each part, used to time beats when a Segment heading has no range.
    """

    if count < 1:
        return []
    header, segments, footer = parse(prompt or "", piece_seconds)
    if len(segments) >= 2:
        return [_finish(_join(header, segments[min(index, len(segments) - 1)], footer), keep_relative=True)
                for index in range(count)]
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


# ---- where each part opens: chained on the last frame of the part before, or fresh (a cut) ----

START_PREVIOUS = "previous"
START_TEXT = "text"
START_IMAGE = "image"
BOARD_STARTS = (START_PREVIOUS, START_TEXT, START_IMAGE)

# The previous part ends on a cut or on black: its last frame is a cut, or black, so the next part must not open on it.
ENDS_ON_CUT = re.compile(
    r"(?i)\b(?:hard[\s-]?cuts?\s+(?:to\s+)?(?:black|white)\b"
    r"|(?:cuts?|fades?|fading|dip(?:s)?)\s+to\s+(?:black|white)\b"
    r"|fade[\s-]?out\b"
    r"|(?:smash|jump)[\s-]?cuts?\b"
    r"|hard[\s-]?cut\b)"
)
# This part opens on a cut, on black, or in a new scene.
OPENS_ON_CUT = re.compile(
    r"(?i)(?:^|[\s(\[.:;–—-])(?:hard[\s-]?cut(?:\s+in)?\s+(?:from|to)\s+(?:black|white)\b"
    r"|(?:opens?|opening|starts?|begins?)\s+(?:on|in|from|with)\s+(?:a\s+|the\s+)?(?:black|hard[\s-]?cut|new\s+scene|title\s+card)\b"
    r"|(?:a\s+)?new\s+scene\b"
    r"|fade[\s-]?in\s+from\s+(?:black|white)\b"
    r"|(?:smash|jump)[\s-]?cut\s+(?:to|from)\b)"
)
# "no hard cut", "without a cut to black": not a cut.
NEGATED_CUT = re.compile(r"(?i)\b(?:no|not|without|never)\s+(?:a\s+|any\s+)?$")


def _mentions(pattern: re.Pattern, text: str) -> bool:
    for match in pattern.finditer(text or ""):
        before = (text or "")[max(0, match.start() - 16):match.start()]
        if NEGATED_CUT.search(before):
            continue
        return True
    return False


def _board_starts(params: dict, count: int) -> list[str | None]:
    """The segment board's ``start`` for each part, when the job carries it.

    ``params['starts']``: a list, one per part, each ``previous`` / ``text`` / ``image``. Or ``params['segments']``:
    a list of objects with a ``start`` field, as the Production board stores them. Unknown values are ignored.
    """

    raw = params.get("starts")
    if not isinstance(raw, list):
        segments = params.get("segments")
        raw = [seg.get("start") if isinstance(seg, dict) else seg for seg in segments] if isinstance(segments, list) else []
    out: list[str | None] = []
    for index in range(count):
        value = raw[index] if index < len(raw) else None
        value = str(value).strip().lower() if value is not None else None
        out.append(value if value in BOARD_STARTS else None)
    return out


def _edge(text: str, head: bool, span: int = 240) -> str:
    """The opening (or closing) stretch of a part's own text, ignoring the shared header is not needed here."""

    text = (text or "").strip()
    return text[:span] if head else text[-span:]


def part_starts(params: dict, prompts: list[str], bodies: list[str] | None = None) -> list[dict]:
    """How each part of a long video opens: ``{"start": "previous"|"text"|"image", "why": ...}``.

    Order of decision, for every part after the first:
    1. the segment board's ``start`` for that part, when the job carries one (``previous`` / ``text`` / ``image``);
    2. otherwise a cut: the previous part's text ends on a hard cut or on black, or this part's text opens on a
       hard cut, on black, or in a new scene → ``text`` (a fresh start, no first-frame picture);
    3. otherwise ``previous``: today's chain.
    The first part is ``text`` unless the job gives it a first-frame picture (``image``).
    ``bodies``: each part's own segment text, when the prompt had Segment blocks; the cut check reads those, so
    words in the shared header do not decide a cut.
    """

    count = len(prompts)
    board = _board_starts(params, count)
    # the cut check reads each part's own Segment text only: without Segment blocks the parts share one prompt,
    # and a cut word in it would say nothing about where one part ends
    own = bodies if bodies and len(bodies) >= count else None
    out: list[dict] = []
    for index in range(count):
        if index == 0:
            out.append({"start": START_IMAGE if params.get("image") else START_TEXT,
                        "why": "first part" + (" with a first-frame picture" if params.get("image") else "")})
            continue
        if board[index]:
            out.append({"start": board[index], "why": f"segment board start: {board[index]}"})
            continue
        if own is not None and _mentions(ENDS_ON_CUT, _edge(own[index - 1], head=False)):
            out.append({"start": START_TEXT, "why": "the part before ends on a hard cut or on black"})
            continue
        if own is not None and _mentions(OPENS_ON_CUT, _edge(own[index], head=True)):
            out.append({"start": START_TEXT, "why": "this part opens on a hard cut, on black, or in a new scene"})
            continue
        out.append({"start": START_PREVIOUS, "why": "default: chained on the last frame of the part before"})
    return out


def segment_bodies(prompt: str) -> list[str]:
    """Each Segment block's own body (no shared header), or an empty list."""

    return parse(prompt or "")[1]
