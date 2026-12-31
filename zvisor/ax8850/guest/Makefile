# SPDX-License-Identifier: Apache-2.0
obj-m += ivshmem_flat_linux.o

KDIR ?= /lib/modules/$(shell uname -r)/build
CC ?= cc
CFLAGS ?= -std=c11 -D_GNU_SOURCE -O2 -Wall -Wextra -Werror
RPC_DIR ?= ../../../src/drivers/npu/axnpu
DAEMON_SRCS := zllm_npu_daemon.c ax_llm_runtime.c ax_spec_draft.c

ifdef AX_SDK_INCLUDE
DAEMON_FLAGS := -DHAVE_AX_ENGINE -I$(AX_SDK_INCLUDE) -ldl -lm
else
DAEMON_FLAGS := -lm
endif

all: daemon

daemon: $(DAEMON_SRCS) ax_llm_runtime.h ax_spec_draft.h $(RPC_DIR)/zllm_npu_rpc.h $(RPC_DIR)/zllm_axb.h
	$(CC) $(CFLAGS) -I$(RPC_DIR) $(DAEMON_SRCS) -o zllm-npu-daemon $(DAEMON_FLAGS)

module:
	$(MAKE) -C $(KDIR) M=$(CURDIR) modules

clean:
	rm -f zllm-npu-daemon
	if [ -d "$(KDIR)" ]; then $(MAKE) -C $(KDIR) M=$(CURDIR) clean; fi

.PHONY: all daemon module clean
