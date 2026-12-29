"""06 · Run the same model and generation loop as the HTTP server."""
from guide.request import CAPACITY, TEAM
from minillm.runner import Runner
from minillm.tokenizer import encode, tokenizer


if __name__ == "__main__":
    tok = tokenizer()
    ids = encode(tok, TEAM)
    runner = Runner.from_pretrained(capacity=CAPACITY)
    reply = runner.generate(ids, 2)
    print(len(ids), "in,", len(reply), "out,", runner.model.caches[0].length, "cached")
    print(reply, tok.decode(reply, skip_special_tokens=True))
