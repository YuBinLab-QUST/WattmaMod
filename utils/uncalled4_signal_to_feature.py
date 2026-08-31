import argparse
import traceback
import numpy as np
import sys
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.zstd import read_zstd, write_zstd

XNEW = np.linspace(0, 1, 100, dtype=np.float32)
_interp_cache = {}

def build_motif_matcher(motif):
    bases = {
        'A': {'A'},
        'C': {'C'},
        'G': {'G'},
        'T': {'T'},
        'M': {'A','C'},
        'V': {'A','C','G'},
        'R': {'A','G'},
        'H': {'A','C','T'},
        'W': {'A','T'},
        'D': {'A','G','T'},
        'S': {'C','G'},
        'B': {'C','G','T'},
        'Y': {'C','T'},
        'N': {'A','C','G','T'},
        'K': {'G','T'}
    }

    allowed = [bases[x] for x in motif]

    def match(kmer):
        return (
            kmer[0] in allowed[0] and
            kmer[1] in allowed[1] and
            kmer[2] in allowed[2] and
            kmer[3] in allowed[3] and
            kmer[4] in allowed[4]
        )

    return match

def extract_5mer_features(signal_file: str, args):
    if len(args.motif) != 5:
        raise ValueError("Motif must be exactly 5 bases")
    motif_match = build_motif_matcher(args.motif) if args.motif else None
    out, raw_out = write_zstd(args.out)
    header = [
        "read_id","chr","pos1","5mer",
        "mean","std","median","length","base_qual",
        "sig_-2","sig_-1","sig_0","sig_+1","sig_+2"
    ]
    out.write("\t".join(header) + "\n")

    count = 0
    out_buffer = []
    buffer_size = 10_000   # number of output lines before writing
    f, raw = read_zstd(signal_file)
        
    try:
        for line in tqdm(f, desc="Processing reads", unit=" reads", file=sys.stderr, mininterval=30):
            line = line.rstrip("\n")
            if not line or line.startswith("read_id"):
                continue
            items = line.split("\t")
            read_id  = items[0]
            chrom    = items[1]
            start    = int(items[2])     
            ref_seq  = items[3]
            base_q   = items[4]
            sequence = items[5]        
            dwell    = items[6]
            sig_str  = items[7]
            base_quality_list = [int(x) for x in base_q.split("|") if x != ""]
            dwell_list = [int(x) for x in dwell.split(",") if x != ""]

            per_base_segments = []
            for part in sig_str.split("|"):
                seg = np.fromstring(part, sep=",", dtype=np.float32)
                seg = seg[np.isfinite(seg)]
                per_base_segments.append(seg)
            full_signal = np.concatenate(per_base_segments)

            if full_signal.size == 0:
                continue
            med = np.median(full_signal)
            mad = np.median(np.abs(full_signal - med))

            inv_mad = 1.0 / mad
            # Normalize every segment once and cache its statistics
            segment_stats = []

            for seg in per_base_segments:
                seg = (seg - med) * inv_mad

                if len(seg) == 0:
                    segment_stats.append(None)
                    continue

                l = len(seg)
                if l == 1:
                    interp_sig = [round(float(seg[0]), 4)] * 100
                else:
                    xp = _interp_cache.get(l)
                    if xp is None:
                        xp = np.linspace(0, 1, l, dtype=np.float32)
                        _interp_cache[l] = xp
                    interp_sig = np.round(np.interp(XNEW, xp, seg), 4).tolist()

                segment_stats.append((
                    round(float(seg.mean()), 3),
                    round(float(seg.std()), 3),
                    round(float(np.median(seg)), 3),
                    interp_sig,
                ))

            non_gap_prefix = [0] * (len(ref_seq) + 1)
            for idx, b in enumerate(ref_seq):
                non_gap_prefix[idx+1] = non_gap_prefix[idx] + (1 if b != "-" else 0)

            for i in range(10, len(ref_seq) - 18):

                if ref_seq[i] == "-":
                    continue
                
                kmer_sequence = sequence[i-2:i+3]

                if kmer_sequence != ref_seq[i-2:i+3]:
                    continue
                if motif_match and not motif_match(kmer_sequence):
                    continue
                if i+2 >= len(per_base_segments):
                    continue

                stats5 = segment_stats[i-2:i+3]

                if any(s is None for s in stats5):
                    continue

                means = [s[0] for s in stats5]
                stds = [s[1] for s in stats5]
                medians = [s[2] for s in stats5]
                five_interp = [s[3] for s in stats5]

                length5 = dwell_list[i-2:i+3]
                baseq5  = base_quality_list[i-2:i+3]
                if len(length5) != 5 or len(baseq5) != 5:
                    continue
                offset = non_gap_prefix[i]
                pos1 = start + offset

                out_buffer.append(
                    "%s\t%s\t%d\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" % (
                        read_id, chrom, pos1, kmer_sequence,
                        "|".join(map(str, means)),
                        "|".join(map(str, stds)),
                        "|".join(map(str, medians)),
                        "|".join(map(str, length5)),
                        "|".join(map(str, baseq5)),
                        "|".join(map(str, five_interp[0])),
                        "|".join(map(str, five_interp[1])),
                        "|".join(map(str, five_interp[2])),
                        "|".join(map(str, five_interp[3])),
                        "|".join(map(str, five_interp[4])),
                    )
                )

                if len(out_buffer) >= buffer_size:
                    out.write("".join(out_buffer))
                    out_buffer.clear()
                
                count += 1

    except Exception as e:
        print(e, file=sys.stderr)
        traceback.print_exc()

    finally:
        f.close()
        if raw is not None:
            raw.close()

        if out_buffer:
            out.write("".join(out_buffer))
            out_buffer.clear()
            
        out.close()
        if raw_out is not None:
            stream, fh = raw_out
            stream.close()
            fh.close()
    
    print(f"[*] done. total {count} 5-mer features → {args.out}", file=sys.stderr)

def main():
    ap = argparse.ArgumentParser(description="Extract 5-mer signal features based on sequence consistency and motif scanning.")
    ap.add_argument("-s", "--signal", required=True, type=str, help="Input signal file (.zst-compressed)")
    ap.add_argument("-m", "--motif", required=True, type=str, help="5-mer IUPAC pattern (exact match)")
    ap.add_argument("-o", "--out", required=True, type=str, help="Output feature file (.zst-compressed)")
    args = ap.parse_args()
    extract_5mer_features(args.signal, args)

if __name__ == "__main__":
    main()