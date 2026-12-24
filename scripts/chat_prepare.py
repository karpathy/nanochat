"""
Prepare the chat data: the SFT rows, once per dataset, after scripts/base_prepare.py
(it needs the tokenizer that base_prepare trained there).

The SFT data is general chat (SmolTalk) plus a multiple-choice format primer (MMLU's
auxiliary_train: the train splits of ARC, OBQA, RACE and MC-TEST). Models this small
don't do multiple choice out of the box; the primer teaches the "answer with a letter"
format that ChatCORE's categorical tasks score. Conversations are rendered to tokens
with the loss mask folded into the targets (IGNORE everywhere but the assistant's
tokens) and packed into rows of the same length and format as the pretraining shards
(nanochat/dataloader.py). Whole conversations only (a reply needs its prompt), so rows
are padded rather than cropped. Val is SmolTalk's test split.

    sft_train_NNNNN.bin (fixed-size chunks of conversations), sft_val_00000.bin

Shards that exist are skipped. Changing the mix (e.g. --primer-epochs) needs the
sft_*.bin shards deleted.

python -m scripts.chat_prepare
"""

import os
import time
import random
import argparse
from multiprocessing import Pool

import numpy as np

from harness.experiment import format_record, format_invocation
from nanochat.common import get_dataset_name, get_dataset_dir
from nanochat.tokenizer import RustBPETokenizer, get_tokenizer_dir
from nanochat.dataloader import write_shard, read_header, split_info, pack_rows, IGNORE
from harness.tasks import SmolTalk, MMLU

SHARD_CONVERSATIONS = 20_000 # conversations per SFT train shard (fixed, so shard names don't depend on -w)


def sft_conversations(split, primer_epochs):
    """The conversations of an SFT split as (source, row) pairs in a fixed shuffled order,
    so the sources are mixed throughout training. The primer is oversampled by repetition."""
    if split == "sft_train":
        smoltalk = SmolTalk(split="train")
        primer = MMLU(split="auxiliary_train")
        pairs = [(smoltalk, row) for row in range(len(smoltalk))]
        pairs += [(primer, row) for _ in range(primer_epochs) for row in range(len(primer))]
        random.Random(42).shuffle(pairs)
    else:
        smoltalk = SmolTalk(split="test")
        pairs = [(smoltalk, row) for row in range(len(smoltalk))]
    return pairs


def pack_conversations(conversations, tokenizer, row_len):
    """Render conversations as (input, target) pairs and pack them into padded rows.
    Conversations with no supervised assistant tokens within row_len are skipped so no
    packed row consists solely of IGNORE targets (which makes cross-entropy 0/0 = NaN)."""
    bos = tokenizer.get_bos_token_id()
    skipped = 0
    def docs():
        nonlocal skipped
        for conversation in conversations:
            # row_len + 1 tokens yield row_len (input, target) pairs, matching base_prepare.py
            ids, mask = tokenizer.render_conversation(conversation, max_tokens=row_len + 1)
            if not any(mask[1:]):
                skipped += 1
                continue
            yield [(ids[t], ids[t + 1] if mask[t + 1] else IGNORE) for t in range(len(ids) - 1)]
    rows = []
    content_tokens = 0
    for row in pack_rows(docs(), row_len, crop=False):
        content_tokens += len(row)
        row = row + [(bos, IGNORE)] * (row_len - len(row)) # pad: never trained on
        rows.append(np.array(row, dtype=np.uint16))
    rows = np.stack(rows) if rows else np.empty((0, row_len, 2), dtype=np.uint16) # (num_rows, row_len, 2)
    return rows, content_tokens, skipped


def init_worker(tokenizer_dir):
    global worker_tokenizer
    worker_tokenizer = RustBPETokenizer.from_directory(tokenizer_dir)


def pack_shard(job):
    """Render conversations [start, stop) of a split into padded rows and write the shard.
    Returns (name, num_rows, content_tokens, skipped)."""
    split, start, stop, primer_epochs, row_len, vocab_size, active_tokenizer_id, out_path = job
    pairs = sft_conversations(split, primer_epochs)
    conversations = (source[row] for source, row in pairs[start:stop])
    rows, content_tokens, skipped = pack_conversations(conversations, worker_tokenizer, row_len)
    assert rows.shape[0] > 0, f"{out_path}: no supervised conversations fit within row_len={row_len}"
    write_shard(out_path, rows[:, :, 0], rows[:, :, 1], vocab_size, active_tokenizer_id)
    return os.path.basename(out_path), rows.shape[0], content_tokens, skipped


def main():
    parser = argparse.ArgumentParser(description="Prepare the chat data: the packed SFT rows")
    parser.add_argument("--primer-epochs", type=int, default=3, help="epochs of the multiple-choice format primer (MMLU auxiliary_train) in the SFT mix")
    parser.add_argument("-w", "--num-workers", type=int, default=32, help="parallel workers for packing shards")
    args = parser.parse_args()
    print(format_invocation(args))

    # the tokenizer and the row geometry come from the pretraining shards, so the two agree by construction
    dataset_name = get_dataset_name()
    dataset_dir = get_dataset_dir()
    tokenizer_dir = get_tokenizer_dir()
    assert os.path.exists(os.path.join(tokenizer_dir, "tokenizer.pkl")), f"No tokenizer in {dataset_dir}: run python -m scripts.base_prepare first"
    row_len, _, vocab_size, active_tokenizer_id = split_info("val")

    num_train_conversations = len(sft_conversations("sft_train", args.primer_epochs)) # constructing the datasets here also downloads them once, before the workers start
    num_val_conversations = len(sft_conversations("sft_val", args.primer_epochs))
    jobs = []
    for i, start in enumerate(range(0, num_train_conversations, SHARD_CONVERSATIONS)):
        stop = min(start + SHARD_CONVERSATIONS, num_train_conversations)
        jobs.append(("sft_train", start, stop, args.primer_epochs, row_len, vocab_size, active_tokenizer_id, os.path.join(dataset_dir, f"sft_train_{i:05d}.bin")))
    jobs.append(("sft_val", 0, num_val_conversations, args.primer_epochs, row_len, vocab_size, active_tokenizer_id, os.path.join(dataset_dir, "sft_val_00000.bin")))
    todo = []
    for job in jobs:
        out_path = job[-1]
        if os.path.exists(out_path):
            _, _, _, shard_tokenizer_id = read_header(out_path)
            assert shard_tokenizer_id == active_tokenizer_id, f"{out_path} was packed with a different tokenizer: delete the sft_*.bin shards to re-pack"
        else:
            todo.append(job)
    print(f"sft shards: {len(jobs) - len(todo)} of {len(jobs)} exist, {len(todo)} to pack with {args.num_workers} workers")
    t0 = time.time()
    if todo:
        with Pool(args.num_workers, initializer=init_worker, initargs=(tokenizer_dir,)) as pool:
            for name, num_rows, content_tokens, skipped in pool.imap_unordered(pack_shard, todo):
                pad_frac = 1 - content_tokens / (num_rows * row_len)
                print(f"{name}: {num_rows:,} rows, {content_tokens:,} tokens ({100 * pad_frac:.1f}% padding, {skipped:,} skipped)")
    pack_time = time.time() - t0

    # The stage record (see harness/experiment.py): what is on disk now
    _, sft_train_rows, _, _ = split_info("sft_train")
    _, sft_val_rows, _, _ = split_info("sft_val")
    print(format_record("summary",
        dataset=dataset_name,
        row_len=row_len,
        sft_train_rows=sft_train_rows,
        sft_val_rows=sft_val_rows,
        primer_epochs=args.primer_epochs,
        pack_time_sec=round(pack_time, 1),
    ))


if __name__ == "__main__":
    main()
