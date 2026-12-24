"""GRID-only CTC decoding with the published six-slot vocabulary."""

from functools import lru_cache
from string import ascii_lowercase

import numpy as np

GRID_SLOTS = (
    ("bin", "lay", "place", "set"),
    ("blue", "green", "red", "white"),
    ("at", "by", "in", "with"),
    tuple(letter for letter in ascii_lowercase if letter != "w"),
    ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"),
    ("again", "now", "please", "soon"),
)
MIN_GRID_FRAMES = len(GRID_SLOTS) - 1 + sum(
    min(len(word) + sum(a == b for a, b in zip(word, word[1:])) for word in slot)
    for slot in GRID_SLOTS
)


def is_grid_sentence(text):
    words = text.split(" ")
    return len(words) == len(GRID_SLOTS) and all(
        word in slot for word, slot in zip(words, GRID_SLOTS)
    )


@lru_cache(maxsize=1)
def ctc_graph(alphabet):
    """Build word tries joined by spaces, then add CTC blank and repeat states."""
    tokens = {char: index for index, char in enumerate(alphabet, 1)}
    incoming = [[]]
    emissions = [0]

    def node(token):
        incoming.append([])
        emissions.append(token)
        return len(incoming) - 1

    start = 0
    for index, words in enumerate(GRID_SLOTS):
        edges, ends = {}, []
        for word in words:
            current = start
            for char in word:
                edge = (current, char)
                if edge not in edges:
                    edges[edge] = node(tokens[char])
                    incoming[edges[edge]].append(current)
                current = edges[edge]
            ends.append(current)
        if index < len(GRID_SLOTS) - 1:
            start = node(tokens[" "])
            incoming[start].extend(ends)

    # Even states emit blank. Odd states emit their node's incoming character.
    predecessors, state_tokens = [], []
    for current, token in enumerate(emissions):
        blank, character = 2 * current, 2 * current + 1
        predecessors.append([blank, character] if current else [blank])
        state_tokens.append(0)
        sources = [character]
        for parent in incoming[current]:
            sources.append(2 * parent)
            if parent and emissions[parent] != token:
                sources.append(2 * parent + 1)
        predecessors.append(sources if current else [])
        state_tokens.append(token)

    width = max(map(len, predecessors))
    padded = [sources + [-1] * (width - len(sources)) for sources in predecessors]
    accepting = [2 * end + offset for end in ends for offset in (0, 1)]
    return np.asarray(padded), np.asarray(state_tokens), np.asarray(accepting)


def grid_decode(log_probs, alphabet=" " + ascii_lowercase):
    """Return the transcript on the highest-scoring valid CTC alignment."""
    frames = np.asarray(log_probs)
    if frames.ndim != 2 or frames.shape[1] != len(alphabet) + 1:
        raise ValueError("Expected frame-by-token CTC log probabilities")
    predecessors, emissions, accepting = ctc_graph(alphabet)
    states = np.arange(len(emissions))
    scores = np.full(len(states) + 1, -np.inf)
    scores[0] = 0.0
    history = []
    for frame in frames:
        candidates = scores[predecessors]
        choice = candidates.argmax(axis=1)
        history.append(predecessors[states, choice])
        scores[:-1] = candidates[states, choice] + frame[emissions]

    state = accepting[scores[accepting].argmax()]
    if not np.isfinite(scores[state]):
        raise ValueError("No complete GRID sentence fits the supplied frames")
    reversed_chars = []
    for previous_states in reversed(history):
        previous = previous_states[state]
        token = emissions[state]
        if token and previous != state:
            reversed_chars.append(alphabet[token - 1])
        state = previous
    return "".join(reversed(reversed_chars))


def grid_decode_short_clips(log_probs):
    """Repeat scores only when a short crop cannot fit even the shortest command."""
    frames = np.asarray(log_probs)
    if 0 < len(frames) < MIN_GRID_FRAMES:
        indices = np.arange(MIN_GRID_FRAMES) * len(frames) // MIN_GRID_FRAMES
        frames = frames[indices]
    return grid_decode(frames)
