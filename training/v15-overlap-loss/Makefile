CXX ?= g++
FLAGS = -std=c++11 -O2 -Wall -Wextra -Werror -DNOODLE2_GRAPH_MAX_NODES=16
SRC_ND := $(wildcard lib/Noodle2/src/*.cpp)
.PHONY: all clean test
all: build/batch_overlap build/batch_v15 build/batch_overlap_050
build/batch_overlap: src/batch_noodle2.cpp $(SRC_ND) include/peaknet_model_flash.h
	@mkdir -p build
	$(CXX) $(FLAGS) -Ilib/Noodle2/src -Iinclude $(SRC_ND) src/batch_noodle2.cpp -o $@
build/batch_v15: src/batch_noodle2.cpp $(SRC_ND) v15_reference/include/peaknet_model_flash.h
	@mkdir -p build
	$(CXX) $(FLAGS) -Ilib/Noodle2/src -Iv15_reference/include $(SRC_ND) src/batch_noodle2.cpp -o $@
build/batch_overlap_050: src/batch_noodle2.cpp $(SRC_ND) ablation/lambda_050/peaknet_model_flash.h
	@mkdir -p build
	$(CXX) $(FLAGS) -Ilib/Noodle2/src -Iablation/lambda_050 $(SRC_ND) src/batch_noodle2.cpp -o $@
build/test_golden_050: src/test_golden.cpp $(SRC_ND) ablation/lambda_050/peaknet_golden.h ablation/lambda_050/peaknet_model_flash.h
	@mkdir -p build
	$(CXX) $(FLAGS) -Ilib/Noodle2/src -Iablation/lambda_050 $(SRC_ND) src/test_golden.cpp -o $@
build/test_golden: src/test_golden.cpp $(SRC_ND) include/peaknet_golden.h include/peaknet_model_flash.h
	@mkdir -p build
	$(CXX) $(FLAGS) -Ilib/Noodle2/src -Iinclude $(SRC_ND) src/test_golden.cpp -o $@
test: build/test_golden build/test_golden_050
	./build/test_golden
	./build/test_golden_050
clean:
	rm -rf build
