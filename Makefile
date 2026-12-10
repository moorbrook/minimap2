CFLAGS=		-g -Wall -O2 -Wc++-compat #-Wextra
CPPFLAGS=	-DHAVE_KALLOC
INCLUDES=
OBJS=		kthread.o kalloc.o misc.o bseq.o sketch.o sdust.o options.o index.o \
			lchain.o align.o hit.o seed.o jump.o map.o format.o pe.o esterr.o splitidx.o \
			ksw2_ll_sse.o
PROG=		minimap2
PROG_EXTRA=	sdust minimap2-lite
LIBS=		-lm -lz -lpthread

ifneq ($(verified_fast),)
	verified_neon=1
	idx_prefetch=1
	fast_gzip=1
	adaptive_band=1
	neon_pad2x=1
endif

ifneq ($(aarch64),)
	arm_neon=1
endif

ifeq ($(arm_neon),) # if arm_neon is not defined
ifeq ($(sse2only),) # if sse2only is not defined
	OBJS+=ksw2_extz2_sse41.o ksw2_extd2_sse41.o ksw2_exts2_sse41.o ksw2_extz2_sse2.o ksw2_extd2_sse2.o ksw2_exts2_sse2.o ksw2_dispatch.o
else                # if sse2only is defined
	OBJS+=ksw2_extz2_sse.o ksw2_extd2_sse.o ksw2_exts2_sse.o
endif
else				# if arm_neon is defined
	OBJS+=ksw2_extz2_neon.o ksw2_extd2_neon.o ksw2_exts2_neon.o
    INCLUDES+=-Isse2neon
ifeq ($(aarch64),)	#if aarch64 is not defined
	CFLAGS+=-D_FILE_OFFSET_BITS=64 -mfpu=neon -fsigned-char
else				#if aarch64 is defined
	CFLAGS+=-D_FILE_OFFSET_BITS=64 -fsigned-char
ifneq ($(verified_neon),)
	CFLAGS+=-O3 -mcpu=native -DMM2_VERIFIED_NEON
	INCLUDES+=-I.
	OBJS+=verified_fast/src/lchain_soa_proto.o
endif
endif
endif

ifneq ($(hugepage_index),)
	CFLAGS+=-DMM2_HUGEPAGE_INDEX
	INCLUDES+=-I.
endif
ifneq ($(idx_prefetch),)
	CFLAGS+=-DMM2_IDX_PREFETCH
	INCLUDES+=-I.
endif
ifneq ($(kalloc_slab),)
	CFLAGS+=-DMM2_KALLOC_SLAB
endif

ifneq ($(fast_gzip),)
	CFLAGS+=-DMM2_FAST_GZIP
	INCLUDES+=-I.
	OBJS+=verified_fast/fast_gzip/mm_fast_gz.o
	LIBDEFLATE_PREFIX?=$(shell if [ -d /opt/homebrew/opt/libdeflate ]; then echo /opt/homebrew/opt/libdeflate; elif [ -d /usr/local/opt/libdeflate ]; then echo /usr/local/opt/libdeflate; elif pkg-config --exists libdeflate 2>/dev/null; then pkg-config --variable=prefix libdeflate; fi)
ifneq ($(LIBDEFLATE_PREFIX),)
	CFLAGS+=-DMM2_HAVE_LIBDEFLATE
	INCLUDES+=-I$(LIBDEFLATE_PREFIX)/include
	LIBS+=-L$(LIBDEFLATE_PREFIX)/lib -Wl,-rpath,$(LIBDEFLATE_PREFIX)/lib -ldeflate
endif
endif

ifneq ($(adaptive_band),)
	CFLAGS+=-DMM2_ADAPTIVE_BAND
endif
ifneq ($(adaptive_band_stats),)
	CFLAGS+=-DMM2_ADAPTIVE_BAND_STATS
endif
ifneq ($(wfa2),)
	CFLAGS+=-DMM2_WFA2
	INCLUDES+=-I.
	OBJS+=verified_fast/wfa2/ksw2_wfa2.o
endif
ifneq ($(sme2),)
	CFLAGS+=-DMM2_SME2
	INCLUDES+=-I.
	OBJS+=verified_fast/sme2/ksw2_extd2_sme2.o
else ifneq ($(neon_pad2x),)
	CFLAGS+=-DMM2_NEON_PAD2X
	INCLUDES+=-I.
	OBJS+=verified_fast/sme2/ksw2_extd2_neon_pad2x.o
endif
ifneq ($(metal_gpu),)
	CFLAGS+=-DMM2_METAL_GPU
	INCLUDES+=-I.
	OBJS+=verified_fast/metal/lchain_metal_host.o verified_fast/metal/ksw2_metal_host.o
	LIBS+=-framework Metal -framework Foundation
endif

ifneq ($(asan),)
	CFLAGS+=-fsanitize=address
	LIBS+=-fsanitize=address -ldl
endif

ifneq ($(tsan),)
	CFLAGS+=-fsanitize=thread
	LIBS+=-fsanitize=thread -ldl
endif

.PHONY:all extra clean depend
.SUFFIXES:.c .o

.c.o:
		$(CC) -c $(CFLAGS) $(CPPFLAGS) $(INCLUDES) $< -o $@

all:$(PROG)

extra:all $(PROG_EXTRA)

minimap2:main.o libminimap2.a
		$(CC) $(CFLAGS) main.o -o $@ -L. -lminimap2 $(LIBS)

minimap2-lite:example.o libminimap2.a
		$(CC) $(CFLAGS) $< -o $@ -L. -lminimap2 $(LIBS)

libminimap2.a:$(OBJS)
		$(AR) -csru $@ $(OBJS)

sdust:sdust.c kalloc.o kalloc.h kdq.h kvec.h kseq.h ketopt.h sdust.h
		$(CC) -D_SDUST_MAIN $(CFLAGS) $< kalloc.o -o $@ -lz

# SSE-specific targets on x86/x86_64

ifeq ($(arm_neon),)   # if arm_neon is defined, compile this target with the default setting (i.e. no -msse2)
ksw2_ll_sse.o:ksw2_ll_sse.c ksw2.h kalloc.h
		$(CC) -c $(CFLAGS) -msse2 $(CPPFLAGS) $(INCLUDES) $< -o $@
endif

ksw2_extz2_sse41.o:ksw2_extz2_sse.c ksw2.h kalloc.h
		$(CC) -c $(CFLAGS) -msse4.1 $(CPPFLAGS) -DKSW_CPU_DISPATCH $(INCLUDES) $< -o $@

ksw2_extz2_sse2.o:ksw2_extz2_sse.c ksw2.h kalloc.h
		$(CC) -c $(CFLAGS) -msse2 -mno-sse4.1 $(CPPFLAGS) -DKSW_CPU_DISPATCH -DKSW_SSE2_ONLY $(INCLUDES) $< -o $@

ksw2_extd2_sse41.o:ksw2_extd2_sse.c ksw2.h kalloc.h
		$(CC) -c $(CFLAGS) -msse4.1 $(CPPFLAGS) -DKSW_CPU_DISPATCH $(INCLUDES) $< -o $@

ksw2_extd2_sse2.o:ksw2_extd2_sse.c ksw2.h kalloc.h
		$(CC) -c $(CFLAGS) -msse2 -mno-sse4.1 $(CPPFLAGS) -DKSW_CPU_DISPATCH -DKSW_SSE2_ONLY $(INCLUDES) $< -o $@

ksw2_exts2_sse41.o:ksw2_exts2_sse.c ksw2.h kalloc.h
		$(CC) -c $(CFLAGS) -msse4.1 $(CPPFLAGS) -DKSW_CPU_DISPATCH $(INCLUDES) $< -o $@

ksw2_exts2_sse2.o:ksw2_exts2_sse.c ksw2.h kalloc.h
		$(CC) -c $(CFLAGS) -msse2 -mno-sse4.1 $(CPPFLAGS) -DKSW_CPU_DISPATCH -DKSW_SSE2_ONLY $(INCLUDES) $< -o $@

ksw2_dispatch.o:ksw2_dispatch.c ksw2.h
		$(CC) -c $(CFLAGS) -msse4.1 $(CPPFLAGS) -DKSW_CPU_DISPATCH $(INCLUDES) $< -o $@

# NEON-specific targets on ARM

ksw2_extz2_neon.o:ksw2_extz2_sse.c ksw2.h kalloc.h
		$(CC) -c $(CFLAGS) $(CPPFLAGS) -DKSW_SSE2_ONLY -D__SSE2__ $(INCLUDES) $< -o $@

ksw2_extd2_neon.o:ksw2_extd2_sse.c ksw2.h kalloc.h
		$(CC) -c $(CFLAGS) $(CPPFLAGS) -DKSW_SSE2_ONLY -D__SSE2__ $(INCLUDES) $< -o $@

ksw2_exts2_neon.o:ksw2_exts2_sse.c ksw2.h kalloc.h
		$(CC) -c $(CFLAGS) $(CPPFLAGS) -DKSW_SSE2_ONLY -D__SSE2__ $(INCLUDES) $< -o $@

# Apple Silicon Metal GPU targets (metal_gpu=1)

verified_fast/metal/lchain_metal_lib.h:verified_fast/metal/lchain_metal.metal
		xcrun -sdk macosx metal -fno-fast-math -c $< -o verified_fast/metal/lchain_metal.air
		xcrun -sdk macosx metallib verified_fast/metal/lchain_metal.air -o verified_fast/metal/lchain_metal.metallib
		(cd verified_fast/metal && xxd -i lchain_metal.metallib > lchain_metal_lib.h)

verified_fast/metal/ksw2_metal_lib.h:verified_fast/metal/ksw2_metal.metal
		xcrun -sdk macosx metal -fno-fast-math -c $< -o verified_fast/metal/ksw2_metal.air
		xcrun -sdk macosx metallib verified_fast/metal/ksw2_metal.air -o verified_fast/metal/ksw2_metal.metallib
		(cd verified_fast/metal && xxd -i ksw2_metal.metallib > ksw2_metal_lib.h)

verified_fast/metal/lchain_metal_host.o:verified_fast/metal/lchain_metal_host.m verified_fast/metal/lchain_metal.h verified_fast/metal/lchain_metal_lib.h
		$(CC) -O3 -Wall -Wextra -fobjc-arc -DMM2_METAL_EMBEDDED_LIB -I. -Iverified_fast/metal -c $< -o $@

verified_fast/metal/ksw2_metal_host.o:verified_fast/metal/ksw2_metal_host.m verified_fast/metal/ksw2_metal.h verified_fast/metal/ksw2_metal_lib.h ksw2.h
		$(CC) -O3 -Wall -Wextra -fobjc-arc -DMM2_METAL_EMBEDDED_LIB -I. -Iverified_fast/metal -c $< -o $@

# other non-file targets

clean:
		rm -fr gmon.out *.o verified_fast/src/*.o verified_fast/fast_gzip/*.o verified_fast/wfa2/*.o verified_fast/sme2/*.o verified_fast/metal/*.o verified_fast/metal/*.air verified_fast/metal/*.metallib verified_fast/metal/*_lib.h a.out $(PROG) $(PROG_EXTRA) *~ *.a *.dSYM build dist mappy*.so mappy.c python/mappy.c mappy.egg* .eggs

depend:
		(LC_ALL=C; export LC_ALL; makedepend -Y -- $(CFLAGS) $(CPPFLAGS) -- *.c)

# DO NOT DELETE

align.o: minimap.h mmpriv.h bseq.h kseq.h ksw2.h kalloc.h
bseq.o: bseq.h kvec.h kalloc.h kseq.h
esterr.o: mmpriv.h minimap.h bseq.h kseq.h
example.o: minimap.h kseq.h
format.o: kalloc.h mmpriv.h minimap.h bseq.h kseq.h
hit.o: mmpriv.h minimap.h bseq.h kseq.h kalloc.h khash.h
index.o: kthread.h bseq.h minimap.h mmpriv.h kseq.h ksw2.h kalloc.h kvec.h
index.o: khash.h ksort.h
jump.o: mmpriv.h minimap.h bseq.h kseq.h
kalloc.o: kalloc.h
ksw2_extd2_sse.o: ksw2.h kalloc.h
ksw2_exts2_sse.o: ksw2.h kalloc.h
ksw2_extz2_sse.o: ksw2.h kalloc.h
ksw2_ll_sse.o: ksw2.h kalloc.h
kthread.o: kthread.h
lchain.o: mmpriv.h minimap.h bseq.h kseq.h kalloc.h krmq.h
main.o: bseq.h minimap.h mmpriv.h kseq.h ketopt.h
map.o: kthread.h kvec.h kalloc.h sdust.h mmpriv.h minimap.h bseq.h kseq.h
map.o: khash.h ksort.h
misc.o: mmpriv.h minimap.h bseq.h kseq.h ksort.h
options.o: mmpriv.h minimap.h bseq.h kseq.h
pe.o: mmpriv.h minimap.h bseq.h kseq.h kvec.h kalloc.h ksort.h
sdust.o: kalloc.h kdq.h kvec.h sdust.h
seed.o: mmpriv.h minimap.h bseq.h kseq.h kalloc.h ksort.h
sketch.o: kvec.h kalloc.h mmpriv.h minimap.h bseq.h kseq.h
splitidx.o: mmpriv.h minimap.h bseq.h kseq.h
