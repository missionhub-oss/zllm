import argparse
import glob
import json
import os
import re
import struct
import sys

ZAXB_MAGIC = 0x4258415A
ZAXB_VERSION = 1
ZAXB_ALIGN = 64

SEC_TOKENIZER = 1
SEC_EMBED = 2
SEC_LAYER = 3
SEC_POST = 4
SEC_VISION = 5

DTYPE_BF16 = 0
DTYPE_FP16 = 1
DTYPE_FP32 = 2

HT_SHIFT = 45
HT_SIZE = 1 << (64 - HT_SHIFT)  # 524288
HT_MASK = HT_SIZE - 1
HT_EMPTY_RANK = 0xFFFFFFFF
FIB_MULT_64 = 0x9E3779B97F4A7C15

CHAT_FAMILY_MAP = {
    "qwen3": 0,
    "qwen2": 5,
    "qwen2.5": 5,
    "deepseek": 0,
    "qwen3.5": 1,
    "qwen4": 2,
    "llama": 3,
    "gemma": 4,
    "minicpm": 5,
    "phi": 6,
    "mistral": 7,
    "raw": 8,
}


def bytes_to_unicode_inv():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def decode_gpt2_piece(piece, inv):
    out = bytearray()
    for ch in piece:
        if ch in inv:
            out.append(inv[ch])
        else:
            out.extend(ch.encode("utf-8"))
    return bytes(out)


def build_tokenizer_section(tok_json_path, vocab_size_hint):
    with open(tok_json_path, "r", encoding="utf-8") as f:
        tj = json.load(f)

    model = tj.get("model", {})
    vocab = model.get("vocab", {})
    merges = model.get("merges", [])
    added = tj.get("added_tokens", [])

    max_id = max([int(v) for v in vocab.values()] + [int(t["id"]) for t in added] + [0])
    vocab_size = max(vocab_size_hint, max_id + 1)

    inv = bytes_to_unicode_inv()
    decoder_type = (tj.get("decoder") or {}).get("type", "")
    use_byte_level = decoder_type == "ByteLevel" or any(
        d.get("type") == "ByteLevel" for d in (tj.get("decoder") or {}).get("decoders", [])
    )

    pieces = [b""] * vocab_size
    for tok_str, tid in vocab.items():
        tid = int(tid)
        if 0 <= tid < vocab_size:
            pieces[tid] = decode_gpt2_piece(tok_str, inv) if use_byte_level else tok_str.encode("utf-8")
    for item in added:
        tid = int(item["id"])
        if 0 <= tid < vocab_size:
            pieces[tid] = item["content"].encode("utf-8")

    b2t = [0] * 256
    for b in range(256):
        raw = bytes([b])
        found = None
        if use_byte_level:
            # ByteLevel single-byte token lookup
            for tok_str, tid in vocab.items():
                if len(tok_str) == 1 and inv.get(tok_str) == b:
                    found = int(tid)
                    break
        if found is None:
            for tid, p in enumerate(pieces):
                if p == raw:
                    found = tid
                    break
        b2t[b] = found if found is not None else 0

    tok_offs = [0] * (vocab_size + 1)
    tok_bytes = bytearray()
    for tid in range(vocab_size):
        tok_offs[tid] = len(tok_bytes)
        tok_bytes.extend(pieces[tid])
    tok_offs[vocab_size] = len(tok_bytes)

    # Build open-addressed Fibonacci hash table matching src/core/tokenizer.c
    ht_keys = [0] * HT_SIZE
    ht_merged = [0] * HT_SIZE
    ht_ranks = [HT_EMPTY_RANK] * HT_SIZE

    for rank, m in enumerate(merges):
        if isinstance(m, str):
            parts = m.split(" ")
            if len(parts) != 2:
                continue
            a_str, b_str = parts
        elif isinstance(m, list) and len(m) == 2:
            a_str, b_str = m[0], m[1]
        else:
            continue
        id_a = vocab.get(a_str)
        id_b = vocab.get(b_str)
        id_m = vocab.get(a_str + b_str)
        if id_a is None or id_b is None or id_m is None:
            continue
        key = ((int(id_a) & 0xFFFFFFFF) << 32) | (int(id_b) & 0xFFFFFFFF)
        slot = ((key * FIB_MULT_64) & 0xFFFFFFFFFFFFFFFF) >> HT_SHIFT
        while ht_ranks[slot] != HT_EMPTY_RANK:
            if ht_keys[slot] == key:
                break
            slot = (slot + 1) & HT_MASK
        if ht_ranks[slot] == HT_EMPTY_RANK:
            ht_keys[slot] = key
            ht_merged[slot] = int(id_m)
            ht_ranks[slot] = rank

    # Pack tok_header_t + b2t + tok_offs + tok_bytes (padded to 8) + ht
    off_b2t = 32
    off_offsets = off_b2t + 256 * 4
    off_bytes = off_offsets + (vocab_size + 1) * 4
    off_ht = (off_bytes + len(tok_bytes) + 7) & ~7

    buf = bytearray(off_ht + HT_SIZE * 16)
    struct.pack_into("<QQQQ", buf, 0, off_b2t, off_offsets, off_bytes, off_ht)
    struct.pack_into("<256I", buf, off_b2t, *b2t)
    struct.pack_into(f"<{vocab_size + 1}I", buf, off_offsets, *tok_offs)
    buf[off_bytes : off_bytes + len(tok_bytes)] = tok_bytes

    pos = off_ht
    for i in range(HT_SIZE):
        struct.pack_into("<QII", buf, pos, ht_keys[i], ht_merged[i], ht_ranks[i])
        pos += 16

    specials = {}
    for item in added:
        specials[item["content"]] = int(item["id"])
    return bytes(buf), vocab_size, specials


def detect_embed_dtype(path):
    name = os.path.basename(path).lower()
    if "bfloat16" in name or "bf16" in name:
        return DTYPE_BF16
    if "fp16" in name or "float16" in name:
        return DTYPE_FP16
    if "fp32" in name or "float32" in name:
        return DTYPE_FP32
    return DTYPE_BF16


def align_up(v, a):
    return (v + a - 1) & ~(a - 1)


def find_layers(model_dir):
    found = {}
    for path in glob.glob(os.path.join(model_dir, "*.axmodel")):
        base = os.path.basename(path)
        m = re.search(r"_l(\d+)_together\.axmodel$", base)
        if not m:
            m = re.search(r"_l(\d+)\.axmodel$", base)
        if m:
            found[int(m.group(1))] = path
    return [found[i] for i in sorted(found.keys())]


def find_single(model_dir, patterns):
    for pat in patterns:
        matches = sorted(glob.glob(os.path.join(model_dir, pat)))
        if matches:
            return matches[0]
    return None


def main():
    ap = argparse.ArgumentParser(description="Pack AX8850 Pulsar2 LLM/VLM directory into a ZAXB bundle")
    ap.add_argument("model_dir", help="Directory containing config.json, embed bin, layer axmodels, post axmodel, tokenizer.json")
    ap.add_argument("-o", "--output", required=True, help="Output .zaxb file path")
    ap.add_argument("--name", default=None, help="Override model name")
    ap.add_argument("--family", default=None, choices=sorted(CHAT_FAMILY_MAP.keys()), help="Chat template family")
    ap.add_argument("--tokenizer", default=None, help="Path to HuggingFace tokenizer.json")
    ap.add_argument("--max-seq", type=int, default=2048, help="Max KV context length")
    args = ap.parse_args()

    cfg_path = os.path.join(args.model_dir, "config.json")
    cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

    layers = find_layers(args.model_dir)
    if not layers:
        sys.exit(f"No *_l<N>_together.axmodel files found in {args.model_dir}")
    post_path = find_single(args.model_dir, ["*_post.axmodel", "post.axmodel"])
    if not post_path:
        sys.exit(f"No *_post.axmodel file found in {args.model_dir}")
    embed_path = find_single(
        args.model_dir,
        ["*embed_tokens*.bfloat16.bin", "*embed_tokens*.fp16.bin", "*embed_tokens*.fp32.bin", "*embed*.bin"],
    )
    if not embed_path:
        sys.exit(f"No embed_tokens binary found in {args.model_dir}")
    vision_path = find_single(args.model_dir, ["*vision*.axmodel", "*vit*.axmodel", "*vpm*.axmodel"])

    embed_dtype = detect_embed_dtype(embed_path)
    elem_bytes = 4 if embed_dtype == DTYPE_FP32 else 2

    vocab_size = int(cfg.get("tokens_embed_num") or cfg.get("vocab_size") or 0)
    hidden_size = int(cfg.get("tokens_embed_size") or cfg.get("hidden_size") or 0)
    embed_size = os.path.getsize(embed_path)
    if vocab_size == 0 and hidden_size > 0:
        vocab_size = embed_size // (hidden_size * elem_bytes)
    if hidden_size == 0 and vocab_size > 0:
        hidden_size = embed_size // (vocab_size * elem_bytes)
    if vocab_size <= 0 or hidden_size <= 0 or vocab_size * hidden_size * elem_bytes != embed_size:
        sys.exit(
            f"Embed size mismatch: file={embed_size} vs vocab={vocab_size} * hidden={hidden_size} * {elem_bytes}"
        )

    tok_path = args.tokenizer or find_single(args.model_dir, ["tokenizer.json"])
    if not tok_path:
        sys.exit(f"No tokenizer.json found in {args.model_dir}; pass --tokenizer")

    tok_blob, tok_vocab, specials = build_tokenizer_section(tok_path, vocab_size)
    if tok_vocab > vocab_size:
        vocab_size = tok_vocab

    model_name = args.name or cfg.get("model_name") or os.path.basename(os.path.abspath(args.model_dir))
    fam_key = args.family
    if not fam_key:
        low = (str(cfg.get("model_type", "")) + " " + model_name).lower()
        for k in ("qwen3.5", "qwen4", "qwen3", "qwen2", "deepseek", "llama", "gemma", "minicpm", "phi", "mistral"):
            if k in low:
                fam_key = k
                break
        fam_key = fam_key or "qwen3"
    chat_family = CHAT_FAMILY_MAP[fam_key]

    bos_id = int(cfg.get("bos_token_id") or specials.get("<|begin_of_text|>", 0) or 0)
    eos_raw = cfg.get("eos_token_id", 0)
    if isinstance(eos_raw, list):
        eos_1 = int(eos_raw[0]) if len(eos_raw) > 0 else 0
        eos_2 = int(eos_raw[1]) if len(eos_raw) > 1 else 0
    else:
        eos_1 = int(eos_raw or specials.get("<|im_end|>", 0) or specials.get("<|eot_id|>", 0) or 0)
        eos_2 = int(specials.get("<|endoftext|>", 0) or 0)
        if eos_2 == eos_1:
            eos_2 = 0

    im_start = int(specials.get("<|im_start|>", specials.get("<|start_header_id|>", 0)))
    im_end = int(specials.get("<|im_end|>", specials.get("<|eot_id|>", 0)))
    think_start = int(specials.get("<think>", 0))
    think_end = int(specials.get("</think>", 0))

    sections = []
    sections.append((SEC_TOKENIZER, 0, tok_blob, None))
    sections.append((SEC_EMBED, 0, None, embed_path))
    for i, lp in enumerate(layers):
        sections.append((SEC_LAYER, i, None, lp))
    sections.append((SEC_POST, 0, None, post_path))
    if vision_path:
        sections.append((SEC_VISION, 0, None, vision_path))

    header_size = 152
    sections_offset = align_up(header_size, ZAXB_ALIGN)
    sec_table_size = len(sections) * 24
    cursor = align_up(sections_offset + sec_table_size, ZAXB_ALIGN)

    sec_entries = []
    for kind, idx, blob, path in sections:
        sz = len(blob) if blob is not None else os.path.getsize(path)
        sec_entries.append((kind, idx, cursor, sz, blob, path))
        cursor = align_up(cursor + sz, ZAXB_ALIGN)

    total_size = cursor
    name_bytes = model_name.encode("utf-8")[:63].ljust(64, b"\x00")
    hdr = struct.pack(
        "<18IQQ64s",
        ZAXB_MAGIC,
        ZAXB_VERSION,
        0,
        chat_family,
        vocab_size,
        hidden_size,
        len(layers),
        args.max_seq,
        embed_dtype,
        HT_MASK,
        bos_id,
        eos_1,
        eos_2,
        im_start,
        im_end,
        think_start,
        think_end,
        len(sec_entries),
        sections_offset,
        total_size,
        name_bytes,
    )
    assert len(hdr) == header_size

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "wb") as out:
        out.write(hdr)
        out.write(b"\x00" * (sections_offset - len(hdr)))
        for kind, idx, off, sz, _, _ in sec_entries:
            out.write(struct.pack("<IIQQ", kind, idx, off, sz))
        for kind, idx, off, sz, blob, path in sec_entries:
            cur = out.tell()
            if cur < off:
                out.write(b"\x00" * (off - cur))
            if blob is not None:
                out.write(blob)
            else:
                with open(path, "rb") as src:
                    while True:
                        chunk = src.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
        cur = out.tell()
        if cur < total_size:
            out.write(b"\x00" * (total_size - cur))

    print(
        f"Packed {args.output}: {total_size / 1048576:.2f} MiB | model={model_name} "
        f"layers={len(layers)} vocab={vocab_size} hidden={hidden_size} "
        f"family={fam_key}({chat_family}) eos={eos_1}/{eos_2} "
        f"im={im_start}/{im_end} think={think_start}/{think_end}"
    )


if __name__ == "__main__":
    main()
