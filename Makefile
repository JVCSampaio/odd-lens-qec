CXX ?= g++
ARCH_FLAGS ?= -march=native
CXXFLAGS := -O3 $(ARCH_FLAGS) -std=c++20 -fPIC

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    LIB_NAME := liblens_qec.dylib
    SHARED_FLAG := -dynamiclib
else
    LIB_NAME := liblens_qec.so
    SHARED_FLAG := -shared
endif

TARGET := python/odd_lens_qec/$(LIB_NAME)

.PHONY: all verify test clean

all: $(TARGET)

$(TARGET): include/lens_qec.hpp src/lens_qec_c_api.cpp
	$(CXX) $(CXXFLAGS) $(SHARED_FLAG) -Iinclude src/lens_qec_c_api.cpp -o $@

verify: all
	PYTHONPATH=python python3 scripts/verify_all_2min.py

test: all
	PYTHONPATH=python python3 tests/test_qec_suite.py

clean:
	rm -f python/odd_lens_qec/liblens_qec.so python/odd_lens_qec/liblens_qec.dylib python/odd_lens_qec/lens_qec.dll
