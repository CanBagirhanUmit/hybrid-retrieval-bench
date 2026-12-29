import pytest
from transformers import BertTokenizer

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
WORDS = ["cats", "dogs", "bark", "purr", "chase", "markets", "crashed", "stock", "query", ":"]


@pytest.fixture
def tokenizer():
    """A real WordPiece tokenizer over an in-memory vocabulary."""
    return BertTokenizer(vocab={token: i for i, token in enumerate(SPECIAL_TOKENS + WORDS)})
