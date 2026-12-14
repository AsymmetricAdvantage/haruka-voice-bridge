"""Endpointing and turn-taking for the voice bridge.

Why this exists: a sentence spoken with pauses in it produced one reply per pause. The
old loop treated any 700ms of silence as end-of-turn, and each of those silences started
its own STT/LLM/TTS pass, so "hey, so I was thinking... maybe we could... go tomorrow"
came back as three separate replies, each answering a fragment.

Three rules, in order of how much they matter:

1. Silence is not the end of a turn. A mid-thought pause and a finished thought are
   identical to an energy VAD, so a candidate endpoint is judged semantically before
   anything gets generated. Obviously-unfinished text keeps listening with no model call,
   obviously-finished text answers straight away, and only the ambiguous middle pays for
   one short classification call.
2. One turn, one reply. The whole utterance goes through a single pass. There is no
   drain loop, so leftover audio can never become a second reply.
3. New speech supersedes. Speech arriving while a reply is being generated or played
   cancels it through an epoch counter, so audio for an utterance the caller has already
   moved past can never reach the wire.

The pause we wait for is chosen by content, not by a flat timer: a clause dangling on a
conjunction earns a longer wait (plainly mid-thought), while an ambiguous clause is checked
again promptly so the final answer is not pushed out by dead air. If the caller holds an
utterance open and then goes quiet for good, a forced reply uses the transcript we already
have, without re-transcribing anything, so they are never left in silence.

A fourth rule applies when nobody is talking at all: after a reply has finished playing
and the line has been quiet for IDLE_CHECKIN_MS, the state machine asks for a single
scripted re-engagement (the bridge's version of Grok Voice's turn_detection.idle_timeout_ms).
It never fires mid-utterance, while a pass is running or while audio is playing.

This module is synchronous and free of I/O on purpose: frames go in, actions come out,
which is what makes the behaviour testable without a phone call (see test_turn.py).
"""
import os
from typing import Any, Dict, List, Optional

# --- tunables (env-overridable so a call can be tuned without a rebuild) -------------
VAD_LEVEL = int(os.getenv("VAD_LEVEL", "500"))
MIN_SILENCE_MS = int(os.getenv("ENDPOINT_MIN_MS", "1100"))
EXTENDED_SILENCE_MS = int(os.getenv("ENDPOINT_EXTENDED_MS", "1700"))
HARD_MAX_SILENCE_MS = int(os.getenv("ENDPOINT_HARD_MAX_MS", "3000"))
MAX_UTTERANCE_MS = int(os.getenv("MAX_UTTERANCE_MS", "30000"))
IDLE_CHECKIN_MS = int(os.getenv("IDLE_CHECKIN_MS", "20000"))
IDLE_MAX_CHECKINS = int(os.getenv("IDLE_MAX_CHECKINS", "1"))

GATE_SYSTEM = (
    "You judge whether a speaker has finished their turn on a live phone call. You are "
    "given the transcript of what they just said. Reply with exactly one word. DONE if "
    "they completed a thought and are waiting for an answer. WAIT if they are "
    "mid-sentence, or trailing off in a way that suggests more is coming: a dangling "
    "conjunction, an unfinished clause, a filler word at the end. Output one word only."
)

# Words that leave a clause hanging: if the transcript ends on one of these the speaker is
# almost certainly still going, so we can wait without spending a model call.
_HANGING = {
    "and", "but", "so", "or", "nor", "because", "if", "unless", "until", "while", "when",
    "that", "which", "who", "whose", "to", "of", "in", "on", "at", "with", "for", "from",
    "by", "as", "than", "then", "plus", "about", "into", "over", "under", "the", "a", "an",
    "my", "your", "his", "her", "its", "our", "their", "is", "was", "were", "are", "am",
    "be", "been", "being", "do", "does", "did", "have", "has", "had", "can", "could",
    "would", "should", "will", "shall", "may", "might", "must", "not", "just", "also",
    "really", "very", "kind", "sort", "going", "gonna", "wanna", "gotta", "like",
}
# Trailing fillers and hesitation noises.
_FILLER = {"uh", "uhh", "uhm", "um", "umm", "er", "erm", "hmm", "hmmm", "mmm", "eh", "ah",
           "well", "okay", "ok", "kay", "yeah", "yep", "so", "right"}

# MPEG audio frame tables (layer/version bits as they appear in the 4-byte header).
_BITRATE = {
    (1, 3): [0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448],
    (1, 2): [0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384],
    (1, 1): [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
    (2, 3): [0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256],
    (2, 2): [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
    (2, 1): [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
    (0, 3): [0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256],
    (0, 2): [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
    (0, 1): [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
}
_SAMPLE_RATE = {3: [44100, 48000, 32000], 2: [22050, 24000, 16000], 0: [11025, 12000, 8000]}


def mp3_duration_ms(data: bytes) -> int:
    """Playback length of an MP3 buffer, by walking its frame headers.

    Needed to know how much of a reply the caller had actually heard when they talked
    over it. Returns 0 for anything that does not parse as MP3, so the bridge then
    leaves the history untouched rather than guessing.
    """
    i = 0
    if data[:3] == b"ID3" and len(data) >= 10:
        i = 10 + (((data[6] & 0x7F) << 21) | ((data[7] & 0x7F) << 14)
                  | ((data[8] & 0x7F) << 7) | (data[9] & 0x7F))
    seconds = 0.0
    while i + 4 <= len(data):
        if data[i] != 0xFF or (data[i + 1] & 0xE0) != 0xE0:
            j = data.find(b"\xff", i + 1)
            if j == -1 or j + 4 > len(data):
                break
            i = j
            continue
        header = int.from_bytes(data[i:i + 4], "big")
        version = (header >> 19) & 3
        layer = (header >> 17) & 3
        br_idx = (header >> 12) & 15
        sr_idx = (header >> 10) & 3
        pad = (header >> 9) & 1
        if version == 1 or layer == 0 or br_idx in (0, 15) or sr_idx == 3:
            i += 1
            continue
        bitrate = _BITRATE[(version, layer)][br_idx] * 1000
        rate = _SAMPLE_RATE[version][sr_idx]
        if layer == 3:                       # Layer I
            samples = 384
        elif layer == 1:                     # Layer III
            samples = 1152 if version == 3 else 576
        else:                                # Layer II
            samples = 1152
        length = (samples // 8) * bitrate // rate + pad
        if length <= 4:
            break
        seconds += samples / rate
        i += length
    return int(round(seconds * 1000))


def trim_interrupted(text: str, fraction: float) -> Optional[str]:
    """Assistant text that had been heard when the caller talked over it.

    Same intent as OpenAI's conversation.item.truncate: the unplayed tail must not stay in
    the model's memory, or it will believe it said things the caller never heard.
    Returns the spoken prefix with an [interrupted] marker, or None when almost nothing
    was heard and the message should just be dropped.
    """
    if fraction >= 0.92:
        return text
    words = (text or "").split()
    if fraction <= 0.04 or len(words) <= 1:
        return None
    keep = max(1, min(len(words) - 1, int(len(words) * fraction)))
    return " ".join(words[:keep]) + " [interrupted]"


def looks_complete(text: str) -> Optional[bool]:
    """Cheap tri-state read on a transcript.

    True  -> reads finished, answer it without spending a model call.
    False -> reads mid-thought, keep listening without spending a model call.
    None  -> genuinely ambiguous, worth one short classification call.

    Deliberately biased against True: answering early is the bug we are fixing, and the
    hard-silence cap upstream still guarantees a reply when the caller really has trailed
    off, so a wrong False costs a little dead air rather than a fragment answer.
    """
    t = (text or "").strip()
    if not t:
        return None
    words = t.split()
    last = words[-1].strip(".,!?;:—-").lower()
    if last in _HANGING or last in _FILLER:
        return False
    if t[-1] in ".!?" and len(words) >= 3:
        return True
    # A single short word with no terminator ("hey", "yeah") is a complete turn only when
    # it is not one of the hesitation fillers already handled above.
    if len(words) == 1 and t[-1] not in ",;:":
        return True
    return None


class TurnState:
    """Frame-driven utterance buffer and reply-ownership state machine.

    The caller feeds every inbound media frame to push() and performs the actions it
    returns. Nothing here touches a socket, a model or a clock.
    """

    def __init__(self, *, threshold: int = None, min_ms: int = None, extended_ms: int = None,
                 hard_max_ms: int = None, max_utterance_ms: int = None,
                 idle_checkin_ms: int = None, idle_max: int = None) -> None:
        self.threshold = threshold if threshold is not None else VAD_LEVEL
        self.min_ms = min_ms if min_ms is not None else MIN_SILENCE_MS
        self.extended_ms = extended_ms if extended_ms is not None else EXTENDED_SILENCE_MS
        self.hard_max_ms = hard_max_ms if hard_max_ms is not None else HARD_MAX_SILENCE_MS
        self.max_utterance_ms = (max_utterance_ms if max_utterance_ms is not None
                                 else MAX_UTTERANCE_MS)
        self.idle_checkin_ms = (idle_checkin_ms if idle_checkin_ms is not None
                                else IDLE_CHECKIN_MS)
        self.idle_max = idle_max if idle_max is not None else IDLE_MAX_CHECKINS
        self.epoch = 0                 # bumped whenever we abandon work in flight
        self.buffered: List[bytes] = []
        self.buffered_ms = 0
        self.pending_text = ""         # transcript held back because the caller wasn't done
        self.silence_ms = 0
        self.idle_ms = 0               # quiet stretch with nothing pending (for the check-in)
        self.idle_checkins = 0
        self.speech_seen = False
        self.in_pass = False           # an STT/gate pass is running
        self.playing = False           # our audio is queued on the wire
        self.held_once = False         # at least one utterance held back for this turn
        self.next_window_ms = self.min_ms   # how long a pause must last before a pass
        self.new_speech_since_pass = False  # anything new to transcribe?

    # ------------------------------------------------------------------ inbound frames
    def push(self, level: int, chunk: bytes) -> List[Dict[str, Any]]:
        """Feed one media frame; returns the actions the caller must perform."""
        actions: List[Dict[str, Any]] = []
        chunk_ms = max(1, len(chunk) // 8)          # PCMU @ 8kHz = 8 bytes per ms

        if level > self.threshold:
            self.idle_ms = 0
            self.idle_checkins = 0
            # `playing` is true both while audio is on the wire and while a reply is
            # still being generated (verdict_reply sets it), so it marks every state in
            # which caller speech has something of ours to supersede.
            busy = self.playing or self.in_pass
            if self.playing:
                # Barge-in: stop our audio. This is separate from cancelling the pass,
                # because audio already queued at the carrier keeps playing otherwise.
                actions.append({"type": "barge_in"})
                self.playing = False
            if busy:
                # They resumed before we answered: abandon the work in flight so its
                # reply can never be sent over the top of them. The held transcript is
                # kept, so the eventual answer still covers the whole utterance.
                self.epoch += 1
                self.in_pass = False
                actions.append({"type": "cancel"})
            self.speech_seen = True
            self.new_speech_since_pass = True
            self.silence_ms = 0
            self.buffered.append(chunk)
            self.buffered_ms += chunk_ms
            if self.buffered_ms >= self.max_utterance_ms and not self.in_pass:
                # A monologue with no real pause: evaluate so the reply is not starved.
                actions.append({"type": "evaluate", "force": True})
            return actions

        # Silence only means something while we are collecting an utterance, while we
        # are holding one open waiting for it to continue, or (below) while waiting for
        # the caller to say anything at all after our reply.
        if not self.speech_seen and not self.held_once:
            if (self.idle_checkin_ms > 0 and not self.in_pass and not self.playing
                    and self.idle_checkins < self.idle_max):
                self.idle_ms += chunk_ms
                if self.idle_ms >= self.idle_checkin_ms:
                    self.idle_ms = 0
                    self.idle_checkins += 1
                    # Claim the pass like a reply in flight, so speech arriving while
                    # the check-in is synthesized still cancels it.
                    self.in_pass = True
                    actions.append({"type": "idle_checkin", "epoch": self.epoch})
            return actions

        self.silence_ms += chunk_ms
        self.buffered.append(chunk)                 # keep trailing silence for the STT model
        self.buffered_ms += chunk_ms

        if self.in_pass:
            return actions                        # one pass at a time

        if self.held_once and not self.new_speech_since_pass:
            # We already hold this audio's transcript and verdict, so re-transcribing it
            # would only burn calls. Wait for a continuation, or answer at the cap with
            # what we already have.
            if self.silence_ms >= self.hard_max_ms:
                actions.append({"type": "force_reply"})
            return actions

        if self.silence_ms >= self.next_window_ms:
            actions.append({"type": "evaluate", "force": False})
        return actions

    # ------------------------------------------------------------------ pass lifecycle
    def begin_pass(self):
        """Claim the buffered audio for an STT + gate pass. Returns (epoch, audio, held)."""
        audio = b"".join(self.buffered)
        held = self.pending_text
        self.buffered.clear()
        self.buffered_ms = 0
        self.silence_ms = 0
        self.speech_seen = False
        self.new_speech_since_pass = False
        self.in_pass = True
        return self.epoch, audio, held

    def begin_forced_pass(self):
        """Give up waiting for a continuation. Returns (epoch, transcript) with no STT."""
        full = self.pending_text
        self.pending_text = ""
        self.held_once = False
        self.next_window_ms = self.min_ms
        self.buffered.clear()
        self.buffered_ms = 0
        self.silence_ms = 0
        self.speech_seen = False
        self.new_speech_since_pass = False
        self.in_pass = True
        return self.epoch, full

    def verdict_wait(self, text: str, hanging: bool = False) -> None:
        """Caller is mid-thought: hold this text and keep listening.

        `hanging` means the clause plainly dangles (an obvious mid-thought), which earns a
        longer wait before the next check. An ambiguous clause gets checked again promptly
        so the final answer is not pushed out by dead air.
        """
        self.pending_text = f"{self.pending_text} {text}".strip() if self.pending_text else text
        self.held_once = True
        self.next_window_ms = self.extended_ms if hanging else self.min_ms
        self.in_pass = False

    def verdict_reply(self) -> str:
        """Caller is done: hand back the whole utterance and start owning playback."""
        full = self.pending_text
        self.pending_text = ""
        self.held_once = False
        self.next_window_ms = self.min_ms
        self.in_pass = False
        self.playing = True
        self.idle_ms = 0
        return full

    def verdict_empty(self) -> None:
        """Nothing transcribable (or a failure): release the pass, keep any held text."""
        self.in_pass = False

    def playback_started(self) -> None:
        self.playing = True

    def playback_finished(self) -> None:
        self.playing = False
        self.idle_ms = 0              # the quiet stretch that earns a check-in starts here

    def superseded(self, epoch: int) -> bool:
        """True when a pass started at `epoch` should no longer produce audio."""
        return epoch != self.epoch

    def utterance_text(self, text: str) -> str:
        """Join a fresh transcript onto anything held back."""
        return f"{self.pending_text} {text}".strip() if self.pending_text else text
