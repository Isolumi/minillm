"""Run Google's IFEval checker in its own environment, on decoded responses only."""

import json
import random
import sys

from instruction_following_eval import evaluation_lib
from langdetect import DetectorFactory


def main():
    DetectorFactory.seed = 5090
    prompts = {q.key: q for q in evaluation_lib.read_prompt_list(sys.argv[1])}
    for line in sys.stdin:
        key, reply = json.loads(line)
        item = prompts[key]
        random.seed(key)
        result = evaluation_lib.test_instruction_following_strict(item, {item.prompt: reply})
        print(int(all(result.follow_instruction_list)))


if __name__ == "__main__":
    main()
