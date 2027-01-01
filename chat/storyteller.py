"""The writer model makes its own sentences, one byte at a time."""
from model.transformer import NovaModel
from tokenizer.byte_tokenizer import ByteTokenizer
from utils.checkpoint import latest_checkpoint, load_checkpoint

_model = None


def tell(start, temperature=0.8):
    global _model
    if _model is None:
        path = latest_checkpoint("writer")
        if not path:
            return None
        state = load_checkpoint(path)
        _model = NovaModel(**state["model_config"])
        _model.load_state_dict(state["model"])
        _model.eval()
    tokenizer = ByteTokenizer()
    start = start[0].upper() + start[1:]
    ids = _model.generate(tokenizer.encode(start), 300, temperature, 40, 0.9, stop=[10])   # stop at new line
    return start + tokenizer.decode(ids)
