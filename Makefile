# Platform comes from HIP_PLATFORM / hipconfig (nvidia or amd).
# Override the target arch for other GPUs, e.g.
#   make ARCH_FLAGS=-arch=sm_90              (H100)
#   make ARCH_FLAGS=--offload-arch=gfx90a   (MI250)
HIPCC    ?= hipcc
PLATFORM ?= $(shell hipconfig --platform 2>/dev/null)

ifneq (,$(filter nvidia nvcc,$(PLATFORM)))
  ARCH_FLAGS ?= -arch=sm_89
  LANG_FLAGS  = -x cu -Xcompiler -Wno-deprecated-declarations -I$(shell hipconfig --path)/include
else
  ARCH_FLAGS ?= --offload-arch=gfx942
endif

CXXFLAGS = -O3 -std=c++17 $(ARCH_FLAGS) $(LANG_FLAGS)

all: build/device_query

build/%: src/%.hip
	@mkdir -p build
	$(HIPCC) $(CXXFLAGS) $< -o $@

clean:
	rm -rf build

.PHONY: all clean
