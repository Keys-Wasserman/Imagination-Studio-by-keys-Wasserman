"""app/long_prompt.py: python3 -m pytest tests/test_long_prompt.py (or python3 tests/test_long_prompt.py). No GPU, no network.

A long video is a chain of clips. This file checks how each part's prompt is built: Segment / SEGMENT headings
are read as the beats when the box is empty, timestamps inside a segment become beats timed from the start of
that part, title lines come out, a chained part continues from the previous shot, and “Mouths stay closed.” is not
left on a title card. A part opens on the last frame of the part before by default, but starts fresh after a hard
cut, after black, or in a new scene, and the segment board's start (previous / text / image) wins when given.
"""
import os
import re
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("STUDIO_HOME", str(Path(tempfile.mkdtemp()) / "TensorFoldStudio"))
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
import long_prompt as L  # noqa: E402
import server  # noqa: E402


AETHER = """\
integrated_multimodal_description: [Shot 1] THE AETHER PROJECT
30-second trailer | Two 15-second segments | Written for MiniMax H3
TONE: Sacred and scientific, then violently invasive.

Segment 1: “cinematic, underground research chamber, woman scientist touching light”
•  Segment 2: “same woman inside light, white eyes containing other faces”
•  Generate as two separate clips. The hard cut and silence between them should feel like a held breath.

SEGMENT 1 (0:00–0:15)
Soundtrack: High, crystalline tones.
0:00–0:04
A vast underground chamber. Hundreds of scientists stand on concentric rings.
0:04–0:08
A woman in a pale gray coat steps into the light.
0:12–0:15
Hard cut to black.

SEGMENT 2 (0:15–0:30)
Soundtrack: A low, pulsing tone.
0:15–0:19
The same woman stands inside the light. Her fingers elongate into threads.
0:27–0:30
FIGURE (soft, dual-voiced):
“We’re not finished yet.”
Title card (pale white on pure black):
THE AETHER PROJECT Mouths stay closed.

overall_soundscape: Natural ambient sound for the scene. Only ambient sound is heard.

non_diegetic_music: N/A
"""

TALK = """\
integrated_multimodal_description: [Shot 1] Prompt (30-second talk track, energetic founder style):
A young professional woman in a navy blazer speaks directly to camera. She says the whole speech.
She walks a few steps, then finishes.

overall_soundscape: Natural ambient sound for the scene. Only ambient sound is heard.

non_diegetic_music: N/A
"""


def test_segment_headings_become_two_parts_with_the_shared_header_only():
    header, segments, footer = L.parse(AETHER)
    assert len(segments) == 2
    assert "TONE: Sacred and scientific" in header
    assert "THE AETHER PROJECT" not in header and "30-second trailer" not in header
    assert "Written for MiniMax" not in header
    assert "vast underground chamber" in segments[0] and "fingers elongate" not in segments[0]
    assert "fingers elongate" in segments[1] and "vast underground chamber" not in segments[1]
    # timestamps inside a segment stay, timed from the start of that part
    assert "00:00–00:04 of this part" in segments[0] and "00:12–00:15 of this part" in segments[0]
    assert "00:00–00:04 of this part" in segments[1] and "00:12–00:15 of this part" in segments[1]
    assert "0:15–0:19" not in segments[1] and "0:27" not in segments[1]
    assert "Generate as two separate clips" not in segments[0] + segments[1] + header
    assert footer.startswith("overall_soundscape:") and "non_diegetic_music: N/A" in footer

    first, second = L.parts(AETHER, [], 2)
    assert "vast underground chamber" in first and "fingers elongate" not in first
    assert "fingers elongate" in second and "vast underground chamber" not in second
    assert "TONE: Sacred and scientific" in first and "TONE: Sacred and scientific" in second
    assert "Only ambient sound is heard." in first and "Only ambient sound is heard." in second
    assert "00:00–00:04 of this part" in first and "00:00–00:04 of this part" in second
    assert "0:15–0:30" not in second and "0:15-0:30" not in second and "0:15–0:19" not in second
    # the closed-mouths line stood on the title card; it now stands just before it
    assert "THE AETHER PROJECT Mouths stay closed." not in second
    assert "Mouths stay closed." in second
    card_at, quiet_at = second.lower().rfind("title card"), second.rfind("Mouths stay closed.")
    assert 0 <= quiet_at < card_at
    assert "THE AETHER PROJECT" in second[card_at:]  # the card itself is kept


def test_inline_segment_lines_without_blocks_are_enough():
    prompt = ('integrated_multimodal_description: [Shot 1] A rider on a red bike.\n\n'
              "Segment 1: He rides down the chute.\nSegment 2: He stops at the river and looks back.\n\n"
              "overall_soundscape: Wind. Only ambient sound is heard.\n\nnon_diegetic_music: N/A")
    first, second = L.parts(prompt, [], 2)
    assert "rides down the chute" in first and "stops at the river" not in first
    assert "stops at the river" in second and "rides down the chute" not in second
    assert "[Shot 1]" in first and "Only ambient sound is heard." in second


def test_a_prompt_without_segments_keeps_the_same_words_in_every_part():
    first, second = L.parts(TALK, [], 2)
    assert first == second
    assert "whole speech" in first and "navy blazer" in first
    # nothing to split: the talk track is one prompt (the page warns before queueing)


def test_user_beats_are_injected_when_the_prompt_has_no_segments():
    first, second = L.parts(TALK, ["She stands and starts the speech.", "She walks and finishes the line."], 2)
    assert "In this part of the video: She stands and starts the speech." in first
    assert "In this part of the video: She walks and finishes the line." in second
    assert "starts the speech" not in second and "finishes the line" not in first
    assert "navy blazer" in first and "navy blazer" in second


def test_segment_blocks_win_over_an_empty_beats_box_and_are_adopted():
    params = {"prompt": AETHER, "beats": [""], "total_seconds": 30}
    assert L.adopt_beats(params) == L.segment_beats(AETHER) and params["beats"] == L.segment_beats(AETHER)
    assert len(params["beats"]) == 2 and "vast underground chamber" in params["beats"][0]
    # a line the person wrote is kept
    given = {"prompt": AETHER, "beats": ["The chamber.", "The reveal."]}
    assert L.adopt_beats(given) == ["The chamber.", "The reveal."]


def test_timestamps_and_title_lines_come_out_of_a_part():
    text = ("[Shot 1] ECHO PROTOCOL\n30-second trailer | Written for MiniMax H3\n"
            "0:00–0:03\nA figure on a glass platform (0:03–0:06) releases a sphere.")
    cleaned = L._finish(text)
    assert "ECHO PROTOCOL" not in cleaned and "30-second trailer" not in cleaned
    assert "0:00" not in cleaned and "0:03" not in cleaned
    assert "figure on a glass platform" in cleaned and "releases a sphere" in cleaned


def test_place_quiet_stands_before_a_title_card_and_at_the_end_otherwise():
    assert L.place_quiet("A woman waits on the quay.", L.QUIET).endswith("Mouths stay closed.")
    shot = L.place_quiet("A woman turns.\nTitle card (white on black):\nTHE AETHER PROJECT", L.QUIET)
    assert "Mouths stay closed." in shot
    assert shot.index("Mouths stay closed.") < shot.lower().index("title card")
    assert shot.strip().endswith("THE AETHER PROJECT")
    # already-composed prompts, where the sentence was glued to the card
    glued = "FIGURE:\n“We’re not finished yet.”\nTitle card (pale white on pure black):\nTHE AETHER PROJECT Mouths stay closed.\n"
    fixed = L.rescue_quiet(glued)
    assert "THE AETHER PROJECT Mouths stay closed." not in fixed
    assert fixed.index("Mouths stay closed.") < fixed.lower().index("title card")
    assert "THE AETHER PROJECT" in fixed


def test_compose_puts_the_closed_mouths_line_before_a_title_card():
    prompt = server.compose({"scene": "A woman in a pale coat turns to the light.",
                             "action": "Title card (pale white on pure black):\nTHE AETHER PROJECT"}, False)
    assert "Mouths stay closed." in prompt
    assert prompt.index("Mouths stay closed.") < prompt.lower().index("title card")
    # a shot without a card is unchanged: the sentence still ends the shot, as the existing tests expect
    people = server.compose({"scene": "A woman waits on the quay.", "action": "She watches a boat leave."}, False)
    body = people.split("overall_soundscape:")[0]
    assert body.rstrip().endswith("Mouths stay closed.")


def test_a_chained_part_continues_from_the_previous_shot_not_from_zero():
    body = "integrated_multimodal_description: [Shot 1] The woman stands in the light."
    first = L.with_picture(body, chained=False, lead=server.LEAD)
    second = L.with_picture(body, chained=True, lead=server.LEAD)
    assert first.startswith(server.LEAD) and "at 0.00 seconds" in first
    assert second.startswith(L.CONTINUE) and "continuing from the previous shot" in second
    assert "at 0.00 seconds" not in second
    # a lead already on the prompt is rewritten for a chained part
    assert L.with_picture(server.LEAD + "\n\n" + body, chained=True).startswith(L.CONTINUE)


def test_long_take_sends_each_part_its_own_section_and_a_continuation_lead(monkeypatch):
    job = {"id": "1130-234123-010dd4", "kind": "long", "title": "30 s: trailer", "status": "running", "log": "",
           "outputs": [], "params": {"prompt": AETHER, "beats": [], "total_seconds": 30, "segment_seconds": 15,
                                    "preset": "small" if server.SPARK else "draft", "quality": "fh8", "seed": 42}}
    monkeypatch.setitem(server.jobs, job["id"], job)
    built = []

    def build(kind, piece, job_id):
        built.append(piece)
        return ["true"], {}, [str(server.HOME / piece["output"])]

    def run(job, command, env, label=""):
        (server.HOME / built[-1]["output"]).parent.mkdir(parents=True, exist_ok=True)
        (server.HOME / built[-1]["output"]).write_bytes(b"clip")
        return True

    monkeypatch.setattr(server, "build", build)
    monkeypatch.setattr(server, "run", run)
    monkeypatch.setattr(server, "last_frame", lambda video, image: Path(image).write_bytes(b"jpg"))
    joins = []

    def join(clips, final, total, fps, folder, env=None, drop_first=None):
        joins.append(drop_first)
        Path(final).write_bytes(b"mp4")

    monkeypatch.setattr(server.chain, "join", join)
    assert server.long_take(job)
    assert len(built) == 2 and built[0]["seed"] == 42 and built[1]["seed"] == 43
    assert "vast underground chamber" in built[0]["prompt"] and "fingers elongate" not in built[0]["prompt"]
    assert "fingers elongate" in built[1]["prompt"] and "vast underground chamber" not in built[1]["prompt"]
    assert not built[0]["prompt"].startswith("For the target video")  # no first frame on part 1
    # Segment 1 ends “Hard cut to black.”: part 2 starts fresh, with no first-frame picture and no continuation lead
    assert not built[1].get("image")
    assert not built[1]["prompt"].startswith(L.CONTINUE)
    assert "at 0.00 seconds" not in built[1]["prompt"]
    assert joins == [[False, False]]  # a fresh part keeps its own first frame in the join
    assert job["params"]["part_starts"][1]["start"] == "text"
    assert job["params"]["beats"] and "vast underground chamber" in job["params"]["beats"][0]


CONTINUOUS = """\
integrated_multimodal_description: [Shot 1] A rider crosses the desert.

SEGMENT 1 (0:00–0:15)
0:00–0:05
She rides down the dune, dust trailing behind.
0:10–0:15
She crests the ridge and keeps riding.

SEGMENT 2 (0:15–0:30)
0:15–0:20
She rides on along the ridge toward the river.
0:22–0:26 (0:26–0:30)
She slows at the water.

overall_soundscape: Wind.
"""


def test_timestamps_become_beats_relative_to_their_part():
    first, second = L.parts(CONTINUOUS, [], 2, [15, 15])
    assert "00:00–00:05 of this part" in first and "00:10–00:15 of this part" in first
    # 0:15 is the start of part 2, so it is 00:00 there; 0:22–0:26 is 00:07–00:11
    assert "00:00–00:05 of this part" in second
    assert "00:07–00:11 of this part (00:11–00:15 of this part)" in second
    # no absolute show time is left (a relative beat such as 00:15 is fine)
    assert not re.search(r"(?<!\d)0:(?:15|22|26)\b", second)


def test_segments_without_a_heading_range_use_the_part_lengths():
    prompt = ("Segment 1: The market opens.\n0:02–0:06\nStalls fill the square.\n"
              "Segment 2: Night falls.\n0:20–0:24\nLanterns are lit.\n")
    first, second = L.parts(prompt, [], 2, [15, 15])
    assert "00:02–00:06 of this part" in first
    assert "00:05–00:09 of this part" in second  # 0:20 on a show clock, part 2 starts at 0:15
    # 10-second parts: part 2 runs 0:10–0:20 on the show clock, so 0:20 is its very end and 0:24 is past it:
    # the range is kept as a point beat at the end of the part
    _, second10 = L.parts(prompt, [], 2, [10, 10])
    assert "00:10 of this part" in second10 and "00:14" not in second10


def test_a_time_that_cannot_be_placed_in_its_part_is_dropped():
    # 0:40 is past the end of a part that runs 0:15–0:30
    prompt = "SEGMENT 1 (0:00–0:15)\nA.\nSEGMENT 2 (0:15–0:30)\n0:40\nB.\n0:20\nC.\n"
    _, second = L.parts(prompt, [], 2, [15, 15])
    assert "0:40" not in second
    assert "00:05 of this part" in second and "B." in second and "C." in second


def test_relative_beats_are_not_rewritten_twice():
    once = L.relativize_timestamps("0:15–0:19\nShe turns.", 15, 15)
    assert once == L.relativize_timestamps(once, 15, 15)
    assert "00:00–00:04 of this part" in once


def test_a_prompt_without_segments_still_loses_its_timestamps():
    cleaned = L._finish("[Shot 1] ECHO PROTOCOL\n0:00–0:03\nA figure waits.")
    assert "0:00" not in cleaned and "figure waits" in cleaned


def test_part_starts_default_to_chained_and_a_hard_cut_starts_fresh():
    prompts = L.parts(CONTINUOUS, [], 2, [15, 15])
    starts = L.part_starts({}, prompts, L.segment_bodies(CONTINUOUS))
    assert [s["start"] for s in starts] == ["text", "previous"]
    aether_prompts = L.parts(AETHER, [], 2, [15, 15])
    aether = L.part_starts({}, aether_prompts, L.segment_bodies(AETHER))
    assert aether[1]["start"] == "text" and "hard cut" in aether[1]["why"]


def test_the_segment_board_start_wins_over_the_text():
    prompts = L.parts(AETHER, [], 2, [15, 15])
    bodies = L.segment_bodies(AETHER)
    # the board says continue, although segment 1 ends on a hard cut to black
    forced = L.part_starts({"starts": ["text", "previous"]}, prompts, bodies)
    assert forced[1]["start"] == "previous" and "segment board" in forced[1]["why"]
    # the board says start from text, although nothing in the text is a cut
    cont = L.parts(CONTINUOUS, [], 2, [15, 15])
    fresh = L.part_starts({"segments": [{"start": "text"}, {"start": "text"}]}, cont, L.segment_bodies(CONTINUOUS))
    assert fresh[1]["start"] == "text"
    image = L.part_starts({"starts": [None, "image"]}, cont, L.segment_bodies(CONTINUOUS))
    assert image[1]["start"] == "image"
    unknown = L.part_starts({"starts": [None, "sideways"]}, cont, L.segment_bodies(CONTINUOUS))
    assert unknown[1]["start"] == "previous"


def test_a_new_scene_or_black_opening_starts_fresh_but_a_negated_cut_does_not():
    new_scene = "Segment 1: She waits on the quay.\nSegment 2: A new scene: the harbour at night.\n"
    starts = L.part_starts({}, L.parts(new_scene, [], 2), L.segment_bodies(new_scene))
    assert starts[1]["start"] == "text"
    negated = "Segment 1: She waits. No hard cut.\nSegment 2: She turns to the boat.\n"
    starts = L.part_starts({}, L.parts(negated, [], 2), L.segment_bodies(negated))
    assert starts[1]["start"] == "previous"


def test_long_take_chains_by_default_and_honours_a_fresh_board_start(monkeypatch):
    def run_long(params):
        job = {"id": "t-long", "kind": "long", "title": "30 s", "status": "running", "log": "", "outputs": [],
               "params": params}
        monkeypatch.setitem(server.jobs, job["id"], job)
        built, joins, stills = [], [], []

        def build(kind, piece, job_id):
            built.append(piece)
            return ["true"], {}, [str(server.HOME / piece["output"])]

        def run(job, command, env, label=""):
            (server.HOME / built[-1]["output"]).parent.mkdir(parents=True, exist_ok=True)
            (server.HOME / built[-1]["output"]).write_bytes(b"clip")
            return True

        def join(clips, final, total, fps, folder, env=None, drop_first=None):
            joins.append(drop_first)
            Path(final).write_bytes(b"mp4")

        monkeypatch.setattr(server, "build", build)
        monkeypatch.setattr(server, "run", run)
        monkeypatch.setattr(server, "last_frame", lambda video, image: stills.append(image) or Path(image).write_bytes(b"jpg"))
        monkeypatch.setattr(server.chain, "join", join)
        assert server.long_take(job)
        return job, built, joins, stills

    base = {"prompt": CONTINUOUS, "beats": [], "total_seconds": 30, "segment_seconds": 15,
            "preset": "small" if server.SPARK else "draft", "quality": "fh8", "seed": 7}
    job, built, joins, stills = run_long(dict(base))
    assert built[1]["prompt"].startswith(L.CONTINUE) and built[1]["image"]
    assert joins == [[False, True]] and len(stills) == 1
    assert "part 2: chained" in job["log"]

    job, built, joins, stills = run_long({**base, "starts": ["text", "text"]})
    assert not built[1].get("image") and not built[1]["prompt"].startswith(L.CONTINUE)
    assert joins == [[False, False]] and stills == []
    assert "part 2: fresh start (segment board start: text)" in job["log"]
