"""Agreement between two `--logits-file` dumps: Pearson r, RMS, top-1/top-k and the argmax.

`logit-diff.py` reports the decision-side numbers (top-1, top-k, KL); this one reports the ones a weight correction is
judged by before that, so a correction that keeps the distribution but shifts it is visible:

    python port/tools/logit-agree.py base.bin corrected.bin [-k 5]

Both files are the engine's raw `n_vocab` f32 logits for the same prompt, one float per vocabulary entry.
"""
import argparse
import math
import struct
import sys


def load(path):
    data = open(path, 'rb').read()
    if len(data) % 4 != 0:
        sys.exit('%s: %d bytes is not a multiple of 4' % (path, len(data)))
    return struct.unpack('<%df' % (len(data) // 4), data)


def pearson(a, b):
    n = len(a)
    ma = sum(a) / n
    mb = sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((x - mb) ** 2 for x in b)
    cov = sum((a[i] - ma) * (b[i] - mb) for i in range(n))
    den = math.sqrt(va * vb)
    return cov / den if den > 0.0 else float('nan')


def topk(xs, k):
    return sorted(range(len(xs)), key=lambda i: xs[i], reverse=True)[:k]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('base')
    ap.add_argument('corrected')
    ap.add_argument('-k', type=int, default=5)
    args = ap.parse_args()

    a, b = load(args.base), load(args.corrected)
    n = min(len(a), len(b))
    if len(a) != len(b):
        print('warning: %d vs %d logits, comparing the first %d' % (len(a), len(b), n))
    a, b = a[:n], b[:n]

    rms = math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(n)) / n)
    mean = sum(a) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in a) / n)
    maxabs = max(abs(a[i] - b[i]) for i in range(n))
    ta, tb = topk(a, args.k), topk(b, args.k)
    overlap = len(set(ta) & set(tb))

    print('pearson r            %.8f' % pearson(a, b))
    print('rms                  %.6f   (%.4f%% of the base logit std %.6f)' % (rms, 100.0 * rms / std if std else 0.0, std))
    print('max |diff|           %.6f' % maxabs)
    print('argmax base/corr     %d / %d   %s' % (ta[0], tb[0], 'same' if ta[0] == tb[0] else 'DIFFERENT'))
    print('top-%d overlap        %d / %d' % (args.k, overlap, args.k))
    print('base top-%d           %s' % (args.k, ', '.join('%d(%.3f)' % (i, a[i]) for i in ta)))
    print('corr top-%d           %s' % (args.k, ', '.join('%d(%.3f)' % (i, b[i]) for i in tb)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
