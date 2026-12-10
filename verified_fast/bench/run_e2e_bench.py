# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
import random
import subprocess
import time
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
STOCK = str(REPO_ROOT / "minimap2_stock")
FAST = str(REPO_ROOT / "minimap2_fast")

def gen_dna(rng: random.Random, length: int) -> str:
    return "".join(rng.choices("ACGT", k=length))

def mutate(rng: random.Random, seq: str, sub_rate: float, indel_rate: float, sv_prob: float = 0.0) -> str:
    out = []
    bases = "ACGT"
    i = 0
    n = len(seq)
    while i < n:
        r = rng.random()
        if sv_prob > 0 and r < sv_prob:
            sv_len = rng.randint(30, 150)
            if rng.random() < 0.5:
                i += sv_len  # deletion
            else:
                out.append(gen_dna(rng, sv_len))  # insertion
            continue
        if r < sub_rate:
            c = seq[i]
            out.append(rng.choice([b for b in bases if b != c]))
            i += 1
        elif r < sub_rate + indel_rate * 0.5:
            i += 1  # 1bp deletion
        elif r < sub_rate + indel_rate:
            out.append(rng.choice(bases))
            out.append(seq[i])
            i += 1
        else:
            out.append(seq[i])
            i += 1
    return "".join(out)

def write_fasta(path: Path, records: list[tuple[str, str]]) -> None:
    with path.open("w") as f:
        for name, seq in records:
            f.write(f">{name}\n")
            for i in range(0, len(seq), 80):
                f.write(seq[i:i+80] + "\n")

def bench_case(label: str, extra_args: list[str], ref: Path, qry: Path, repeats: int = 3) -> None:
    stock_sam = BENCH_DIR / f"{label}_stock.sam"
    fast_sam = BENCH_DIR / f"{label}_fast.sam"

    def run_bin(binary: str, out_path: Path) -> float:
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            with out_path.open("w") as out_f:
                subprocess.run(
                    [binary, *extra_args, str(ref), str(qry)],
                    stdout=out_f,
                    stderr=subprocess.DEVNULL,
                    check=True,
                )
            times.append(time.perf_counter() - t0)
        return min(times)

    t_stock = run_bin(STOCK, stock_sam)
    t_fast = run_bin(FAST, fast_sam)

    # Verify byte-for-byte identical SAM (excluding @PG CL line which contains binary path)
    s_lines = [l for l in stock_sam.read_text().splitlines() if not l.startswith("@PG\t")]
    f_lines = [l for l in fast_sam.read_text().splitlines() if not l.startswith("@PG\t")]
    assert s_lines == f_lines, f"DIFF DETECTED in {label}! ({len(s_lines)} vs {len(f_lines)} lines)"

    speedup = t_stock / t_fast
    print(f"{label:38s} | stock={t_stock:6.3f}s | fast={t_fast:6.3f}s | speedup={speedup:5.2f}x | 0-diff ({len(f_lines)} SAM lines)")

def main() -> None:
    rng = random.Random(42)
    ref_path = BENCH_DIR / "ref_2mb.fa"
    ont_path = BENCH_DIR / "reads_ont_20kb.fa"
    asm_path = BENCH_DIR / "reads_asm20_25kb.fa"

    if not ref_path.exists():
        print("Generating 2 Mbp reference + synthetic ONT (20kb, 8% err) + ASM20 (25kb, 5% err + SVs)...")
        ref = gen_dna(rng, 2_000_000)
        write_fasta(ref_path, [("chr1", ref)])

        ont_reads = []
        for idx in range(120):
            pos = rng.randint(0, len(ref) - 22_000)
            read = mutate(rng, ref[pos:pos+20_000], sub_rate=0.04, indel_rate=0.04)
            ont_reads.append((f"ont_{idx}", read))
        write_fasta(ont_path, ont_reads)

        asm_reads = []
        for idx in range(80):
            pos = rng.randint(0, len(ref) - 27_000)
            read = mutate(rng, ref[pos:pos+25_000], sub_rate=0.03, indel_rate=0.02, sv_prob=0.0008)
            asm_reads.append((f"asm_{idx}", read))
        write_fasta(asm_path, asm_reads)

    print("\n=== END-TO-END MINIMAP2 BENCHMARK (Apple Silicon M5 Pro, min of 3 runs) ===")
    bench_case("ont_default_skip25_t1", ["-x", "map-ont", "-a", "-t", "1"], ref_path, ont_path)
    bench_case("ont_exact_skip5000_t1", ["-x", "map-ont", "-a", "-t", "1", "--max-chain-skip", "5000"], ref_path, ont_path)
    bench_case("asm20_sv_default_t1", ["-x", "asm20", "-a", "-t", "1"], ref_path, asm_path)
    bench_case("asm20_sv_skip5000_t1", ["-x", "asm20", "-a", "-t", "1", "--max-chain-skip", "5000"], ref_path, asm_path)
    bench_case("ont_default_skip25_t4", ["-x", "map-ont", "-a", "-t", "4"], ref_path, ont_path)
    bench_case("asm20_sv_default_t4", ["-x", "asm20", "-a", "-t", "4"], ref_path, asm_path)

if __name__ == "__main__":
    main()
