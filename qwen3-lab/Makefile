CXX = g++
CXXFLAGS = -O3 -std=c++17 -mavx2 -mfma -mf16c -ffp-contract=off -fno-math-errno -fopenmp -Wall -Wextra -Werror
REF_LIBS = -I"$(REF)" -L"$(REF)" -lllama -lggml -lggml-base -Wl,-rpath-link,"$(REF)"
.PHONY: all check
all: run test reuse speculate pipeline

test: test.cpp kernel.hpp panel.S
	$(CXX) $(CXXFLAGS) test.cpp panel.S -o $@

check: test
	OMP_WAIT_POLICY=PASSIVE ./test

run: run.cpp cli.hpp model.hpp kernel.hpp panel.S
	$(CXX) $(CXXFLAGS) run.cpp panel.S -o $@

# Optional external reference. Point REF at the headers and libraries from b13093.
oracle: oracle.cpp
	$(CXX) -std=c++17 -O2 -Wall -Wextra oracle.cpp $(REF_LIBS) -o $@

reuse: reuse.cpp reuse.hpp cli.hpp model.hpp kernel.hpp panel.S
	$(CXX) $(CXXFLAGS) reuse.cpp panel.S -o $@

speculate: speculate.cpp reuse.hpp cli.hpp model.hpp kernel.hpp panel.S
	$(CXX) $(CXXFLAGS) speculate.cpp panel.S -o $@

pipeline: pipeline.cpp reuse.hpp cli.hpp model.hpp kernel.hpp panel.S
	$(CXX) $(CXXFLAGS) pipeline.cpp panel.S -o $@

pipeline-ref: pipeline.cpp reuse.hpp cli.hpp model.hpp kernel.hpp panel.S
	$(CXX) $(CXXFLAGS) -DWITH_LLAMA pipeline.cpp panel.S $(REF_LIBS) -o $@

.PHONY: report verify
report:
	python3 report.py results/stripe-decode.csv results/asm-decode.csv results/confirm-known-*.csv results/greedy-*.csv
	python3 report.py --base llama results/stream*.csv results/prefill.csv

verify: check
	python3 verify.py
