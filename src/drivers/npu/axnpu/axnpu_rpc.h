/* SPDX-License-Identifier: Apache-2.0 */
#ifndef AXNPU_RPC_H
#define AXNPU_RPC_H

#include "zllm_npu_rpc.h"

struct axnpu_rpc {
	struct zllm_npu_rpc_control *window;
	uint64_t generation;
	uint64_t sequence;
};

struct axnpu_rpc_stream {
	uint32_t limit;
	uint32_t count;
	void (*on_token)(uint32_t token, void *user);
	void *user;
};

/* Serialized by the VM manager. Request and reply fields use CPU byte order.
 * PREFILL and DECODE_STEP carry LE32 token IDs. arg0 returns the next ID.
 * HELLO arg0 is the ABI major, arg1 is 1 for transport verification only.
 */
#ifdef __ZEPHYR__
int axnpu_rpc_init(struct axnpu_rpc *rpc);
uint32_t axnpu_rpc_local_peer(void);
#endif
void axnpu_rpc_reset(struct axnpu_rpc *rpc);
int axnpu_rpc_call(struct axnpu_rpc *rpc, struct zllm_npu_rpc_msg *msg,
		   const void *payload, uint32_t size, int timeout_ms);
int axnpu_rpc_call_stream(struct axnpu_rpc *rpc, struct zllm_npu_rpc_msg *msg,
			  const void *payload, uint32_t size, int timeout_ms,
			  struct axnpu_rpc_stream *stream);

#endif
