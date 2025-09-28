# vocabulary.py
# A fixed vocabulary of 100 words, mapping token IDs (0-99) to strings.

VOCABULARY = [
    "rock", "wind", "leaf", "stream", "sky", "moon", "sun", "star", "dust", "tree",
    "fire", "ice", "gold", "iron", "shard", "echo", "light", "shadow", "song", "key",
    "door", "gate", "wall", "path", "void", "seed", "spore", "moss", "clay", "sand",
    "tide", "wave", "reef", "bone", "shell", "fang", "claw", "horn", "scale", "pollen",
    "nectar", "root", "bark", "vine", "thorn", "rune", "sigil", "token", "scroll", "map",
    "orb", "gem", "lens", "prism", "spark", "ember", "ash", "soot", "fume", "mist",
    "haze", "dew", "rain", "snow", "hail", "frost", "salt", "acid", "venom", "blood",
    "flesh", "mind", "soul", "dream", "vision", "voice", "word", "sign", "form", "mask",
    "ring", "chain", "bead", "cord", "thread", "web", "net", "knot", "loop", "spiral",
    "arc", "dot", "line", "box", "rod", "staff", "wand", "blade", "point", "edge"
]

assert len(VOCABULARY) == 100, "Vocabulary must contain exactly 100 words."

def tokens_to_words(tokens):
    """Converts a list of integer tokens to a list of words."""
    if not all(0 <= token_id < len(VOCABULARY) for token_id in tokens):
        # Handle potential out-of-bounds error gracefully
        return ["<ERROR>"] * len(tokens)
    return [VOCABULARY[token_id] for token_id in tokens]

def words_to_tokens(words):
    """Converts a list of words back to a list of integer tokens."""
    word_to_id = {word: i for i, word in enumerate(VOCABULARY)}
    if not all(word in word_to_id for word in words):
        raise ValueError("One or more words are not in the vocabulary.")
    return [word_to_id[word] for word in words]
