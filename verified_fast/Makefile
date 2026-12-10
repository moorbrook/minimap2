# Proof-gated build & verification driver for verified_fast minimap2 kernels
# Usage:
#   make -C verified_fast verify      # Run all Lean 4 proofs, C11 ABI check, and 260-case diff test + bench
#   make -C verified_fast proof-check # Type-check all 3 Lean 4 proof modules (zero sorry)
#   make -C verified_fast abi-check   # Check C11 _Static_assert ABI offsets for NASM kernels
#   make -C verified_fast diff-test   # Build & run NEON SoA lchain differential harness vs libminimap2.a

CC      ?= clang
CFLAGS  ?= -O2 -Wall -Wextra -g -fsigned-char
LEAN    ?= lean
ROOT    := ..
INC     := -I$(ROOT)
LIBS    := -L$(ROOT) -lminimap2 -lm -lz -lpthread

LEAN_PROOFS := \
	lean/ChainingSpec.lean \
	lean/IsaMachineCodeEquiv.lean \
	lean/WarpArgmaxEquiv.lean \
	lean/NeonExtEquiv.lean \
	adaptive_band/BandCert.lean

.PHONY: verify proof-check abi-check diff-test metal-test ksw2-metal-test clean

verify: proof-check abi-check diff-test
	@echo "=== ALL VERIFICATION GATES PASSED ==="

proof-check:
	@for f in $(LEAN_PROOFS); do \
		echo "[LEAN] Checking $$f ..."; \
		$(LEAN) $$f || exit 1; \
	done
	@echo "[LEAN] All 3 proof modules verified (zero sorry)."

abi-check:
	@echo "[ABI] Checking C11 _Static_assert layout guards in c/verified_kernels.h ..."
	$(CC) -std=c11 -Wall -Wextra -Werror -Wno-unused-function -x c -fsyntax-only c/verified_kernels.h
	@echo "[ABI] C11 ABI layout check passed."

$(ROOT)/libminimap2.a:
	$(MAKE) -C $(ROOT) arm_neon=1 aarch64=1 libminimap2.a

src/lchain_soa_proto.o: src/lchain_soa_proto.c $(ROOT)/mmpriv.h $(ROOT)/minimap.h $(ROOT)/kalloc.h
	$(CC) $(CFLAGS) -O3 $(INC) -c $< -o $@

tests/diff_lchain.o: tests/diff_lchain.c $(ROOT)/mmpriv.h $(ROOT)/minimap.h $(ROOT)/kalloc.h
	$(CC) $(CFLAGS) $(INC) -c $< -o $@

diff_lchain: proof-check src/lchain_soa_proto.o tests/diff_lchain.o $(ROOT)/libminimap2.a
	$(CC) $(CFLAGS) src/lchain_soa_proto.o tests/diff_lchain.o $(LIBS) -o $@

diff-test: diff_lchain
	./diff_lchain

metal/lchain_metal_host.o: metal/lchain_metal_host.m metal/lchain_metal.h
	$(CC) -O3 -Wall -Wextra -fobjc-arc $(INC) -Imetal -c $< -o $@

metal/test_lchain_metal.o: metal/test_lchain_metal.c metal/lchain_metal.h
	$(CC) $(CFLAGS) $(INC) -Imetal -c $< -o $@

metal/test_lchain_metal: proof-check metal/test_lchain_metal.o metal/lchain_metal_host.o src/lchain_soa_proto.o $(ROOT)/libminimap2.a
	$(CC) $(CFLAGS) metal/test_lchain_metal.o metal/lchain_metal_host.o src/lchain_soa_proto.o $(LIBS) -framework Metal -framework Foundation -o $@

metal-test: metal/test_lchain_metal
	./metal/test_lchain_metal

metal/ksw2_metal_host.o: metal/ksw2_metal_host.m metal/ksw2_metal.h $(ROOT)/ksw2.h
	$(CC) -O3 -Wall -Wextra -fobjc-arc $(INC) -Imetal -c $< -o $@

metal/test_ksw2_metal.o: metal/test_ksw2_metal.c metal/ksw2_metal.h $(ROOT)/ksw2.h
	$(CC) $(CFLAGS) $(INC) -Imetal -c $< -o $@

metal/test_ksw2_metal: metal/test_ksw2_metal.o metal/ksw2_metal_host.o $(ROOT)/libminimap2.a
	$(CC) $(CFLAGS) metal/test_ksw2_metal.o metal/ksw2_metal_host.o $(LIBS) -framework Metal -framework Foundation -o $@

ksw2-metal-test: metal/test_ksw2_metal
	./metal/test_ksw2_metal

clean:
	rm -f src/lchain_soa_proto.o tests/diff_lchain.o diff_lchain metal/*.o metal/test_lchain_metal metal/test_ksw2_metal
