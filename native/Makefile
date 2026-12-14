# Apple Silicon native DeltaGRU
CC ?= clang
CFLAGS ?= -O3 -fPIC -Wall -Wextra -std=c11 -Wno-deprecated-declarations \
	-mcpu=native -ffp-contract=fast
LDFLAGS ?= -framework Accelerate

LIB = libdeltagru.dylib

.PHONY: all clean

all: $(LIB)

$(LIB): delta_gru.c delta_gru.h
	$(CC) $(CFLAGS) -shared -o $@ delta_gru.c $(LDFLAGS)

clean:
	rm -f $(LIB) *.o
