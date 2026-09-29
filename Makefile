CXX ?= c++
CPPFLAGS ?= -Iinclude
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra -Wpedantic

BUILD_DIR ?= build
LIB_OBJECT := $(BUILD_DIR)/layout_planner.o
TEST_OBJECT := $(BUILD_DIR)/layout_planner_test.o
TEST_PROGRAM := $(BUILD_DIR)/layout_planner_test
DEMO_OBJECT := $(BUILD_DIR)/layout_planner_demo.o
DEMO_PROGRAM := $(BUILD_DIR)/layout_planner_demo

.PHONY: all test demo clean

all: $(TEST_PROGRAM) $(DEMO_PROGRAM)

test: $(TEST_PROGRAM) $(DEMO_PROGRAM)
	$(TEST_PROGRAM)
	@printf '\n'
	$(DEMO_PROGRAM)

demo: $(DEMO_PROGRAM)
	$(DEMO_PROGRAM)

$(TEST_PROGRAM): $(LIB_OBJECT) $(TEST_OBJECT)
	$(CXX) $(CXXFLAGS) $^ -o $@

$(LIB_OBJECT): src/layout_planner.cpp include/hpxfft/layout_planner.hpp | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(TEST_OBJECT): tests/layout_planner_test.cpp include/hpxfft/layout_planner.hpp | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(DEMO_OBJECT): examples/layout_planner_demo.cpp include/hpxfft/layout_planner.hpp | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(DEMO_PROGRAM): $(LIB_OBJECT) $(DEMO_OBJECT)
	$(CXX) $(CXXFLAGS) $^ -o $@

$(BUILD_DIR):
	mkdir -p $@

clean:
	$(RM) -r $(BUILD_DIR)
