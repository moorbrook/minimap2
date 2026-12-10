clone minimap2 https://github.com/lh3/minimap2

and then use pstack arena skill

/arena

Task: Produce a concrete, runnable plan + initial implementation sketch for a formally proven, faster machine-code version of minimap2’s dominant hot paths (primarily chaining and base-level alignment / ksw2, secondarily minimizer seeding).

Goal: Explore multiple distinct techniques in parallel without pre-judging which will win. The final artifact must make it possible to claim observational equivalence to a known-good stock minimap2 (or mm2-fast with --max-chain-skip set high enough) while targeting maximal hardware exploitation.

Artifact each candidate must produce (in its own worktree):
- A short design document describing the chosen technique(s).
- Concrete next steps / code skeleton / Lean sketch / build instructions that a human or follow-on agent could immediately continue.
- Explicit statement of how equivalence will be established (empirical differential testing is acceptable as a start, but Lean-style machine-code equivalence proofs in the spirit of Tacit Research’s “proved-faster-machine-code” approach should be preferred or planned).
- Expected performance levers and any bare-metal / Ring-0 / pure-NASM / SASS angles that are realistic.

Context the candidates must respect:
- Stock minimap2 is already well-engineered C with SSE/AVX.
- mm2-fast exists (AVX-512 chaining + alignment, claims identical output under appropriate max-skip).
- Tacit Research (tacitresearch.com/blog/proved-faster-machine-code) showed an agent can rewrite hot functions and prove equivalence in Lean against a machine-code semantics model, yielding real speedups.
- Extreme “based” options in the spirit of llm.asm (pure NASM, bare-metal Multiboot/UEFI, hand-written SASS, zero libc, huge pages, APIC bring-up) are allowed if the candidate can argue they are feasible for the equivalence goal.
- Do not assume one technique is superior. Try different angles: hand-written AVX-512 NASM with Lean proofs, incremental rewrite of mm2-fast kernels, GPU SASS for chaining, pure Rust + verification, hybrid empirical + formal, etc.

Rubric (for later judging — candidates do not see this):
1. Strength and practicality of the equivalence claim (formal Lean machine-code proof preferred; rigorous differential testing acceptable).
2. Realism of the performance approach given current hardware (x86-64 AVX-512, possible GPU SASS, etc.).
3. Clarity and actionability of the next implementation steps.
4. Coherence and maintainability of the design (a future person can extend it without breaking invariants).
5. Willingness to explore non-obvious techniques without dogmatic attachment to one style.

Run the full arena process (Frame → Fan out → Cross-judge → Pick → Graft → Verify). Output the synthesized artifact plus the synthesis note.
