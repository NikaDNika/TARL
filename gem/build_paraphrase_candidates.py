import os
import json
import argparse
from collections import Counter


def collect_strings_from_sample(frame, counter):
    keys = ['lang_goal', 'p0_lang_goal', 'p1_lang_goal']
    for k in keys:
        if k in frame and isinstance(frame[k], str):
            text = frame[k].strip()
            if len(text) > 0:
                counter[text] += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_jsonl', type=str, default=None)
    parser.add_argument('--output', type=str, default='gem/paraphrase_candidates.json')
    args = parser.parse_args()

    counter = Counter()

    if args.input_jsonl is None:
        return

    with open(args.input_jsonl, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            frame = json.loads(line)
            collect_strings_from_sample(frame, counter)

    result = [{"text": k, "count": v} for k, v in counter.most_common()]
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(result)} unique strings to {args.output}")


if __name__ == '__main__':
    main()