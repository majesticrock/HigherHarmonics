USE_MPI ?= ON

all: PRESET = default
cascadelake: PRESET = cascadelake
icelake: PRESET = icelake
debug: PRESET = debug

all cascadelake icelake debug:
	@cmake --preset $(PRESET) -DUSE_MPI=$(USE_MPI)
	+@cmake --build --preset $(PRESET)

nompi:
	@cmake -S . -B build/nompi -DCMAKE_BUILD_TYPE=NO_MPI -DUSE_MPI=OFF
	+@cmake --build build/nompi

clean:
	@rm -rf build
	@rm -rf auto_generated*

.PHONY: all clean icelake cascadelake debug nompi