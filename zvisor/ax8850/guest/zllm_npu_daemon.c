/* SPDX-License-Identifier: Apache-2.0 */
#include "ax_llm_runtime.h"
#include "ax_spec_draft.h"
#include "zllm_npu_rpc.h"

#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define RING_HOST       _IO('Z', 0x01)
#define MAX_MODEL_BYTES (2048U * 1024U * 1024U)
#define MAX_TOKENS      65536U

static volatile sig_atomic_t stopping;
static bool verify;
static struct ax_llm_runtime *axrt;

static struct {
	uint64_t generation, model, session;
	uint8_t *bytes;
	uint32_t length, received;
	bool     committed, online, multi_part;
	uint32_t history[MAX_TOKENS];
	uint32_t count;
} state;

static int unload(bool quiesce)
{
	if (!verify && axrt) {
		if (quiesce) {
			ax_llm_close_hw(axrt);
		} else {
			ax_llm_unload(axrt);
		}
	}
	free(state.bytes);
	state.bytes = NULL;
	state.length = state.received = state.count = 0;
	state.model = state.session = 0;
	state.committed = false;
	state.multi_part = false;
	if (quiesce) {
		state.online = false;
	}
	return 0;
}

static int decode_batch(struct zllm_npu_rpc_control *w, const struct zllm_npu_rpc_msg *q,
			const uint8_t *payload, struct zllm_npu_rpc_msg *reply)
{
	struct zllm_npu_rpc_decode_batch_req req;
	struct zllm_npu_rpc_decode_stream_hdr *sh = zllm_npu_rpc_stream(w);

	if (ZLLM_NPU_RPC_LE32(q->payload_size) != sizeof(req)) {
		return -EINVAL;
	}
	memcpy(&req, payload, sizeof(req));
	uint32_t steps = ZLLM_NPU_RPC_LE32(req.max_steps);
	uint32_t cur = ZLLM_NPU_RPC_LE32(req.first_token);
	uint32_t eos_1 = ZLLM_NPU_RPC_LE32(req.eos_1);
	uint32_t eos_2 = ZLLM_NPU_RPC_LE32(req.eos_2);
	uint32_t im_end = ZLLM_NPU_RPC_LE32(req.im_end);
	uint32_t produced = 0, reason = ZLLM_NPU_RPC_STOP_MAX_TOKENS;
	int rc = 0;

	if (!steps || steps > ZLLM_NPU_RPC_STREAM_CAPACITY || req.flags) {
		return -EINVAL;
	}
	sh->count = 0;
	sh->done = 0;
	sh->status = 0;
	sh->stop_reason = 0;
	memset(sh->reserved, 0, sizeof(sh->reserved));
	__atomic_store_n(&sh->magic, ZLLM_NPU_RPC_LE32(ZLLM_NPU_RPC_MAGIC), __ATOMIC_RELEASE);
	while (produced < steps) {
		uint32_t out_toks[AX_SPEC_MAX_DEPTH + 1U];
		uint32_t out_n = 0, spec_stop = 0;

		if (stopping) {
			rc = -EINTR;
			break;
		}
		if (state.count >= MAX_TOKENS) {
			reason = ZLLM_NPU_RPC_STOP_KV_LIMIT;
			break;
		}
		uint32_t rem = steps - produced;
		uint32_t max_hist = MAX_TOKENS - state.count;

		if (rem > AX_SPEC_MAX_DEPTH + 1U) {
			rem = AX_SPEC_MAX_DEPTH + 1U;
		}
		if (rem > max_hist) {
			rem = max_hist;
		}
		ax_llm_prof_step_begin(axrt, 1, produced ? 0 : ZLLM_NPU_RPC_LE64(q->request_id));
		if (!verify) {
			rc = ax_llm_decode_spec(axrt, cur, rem, eos_1, eos_2, im_end,
						out_toks, &out_n, &spec_stop);
		} else {
			out_toks[0] = cur;
			out_n = 1;
			if (zllm_npu_rpc_is_eos(out_toks[0], eos_1, eos_2, im_end)) {
				out_n = 0;
				spec_stop = 1;
			}
		}
		ax_llm_prof_step_end(axrt, out_n + (spec_stop ? 1U : 0U));
		if (rc == -ENOSPC) {
			reason = ZLLM_NPU_RPC_STOP_KV_LIMIT;
			rc = 0;
			break;
		}
		if (rc) {
			break;
		}
		state.history[state.count++] = cur;
		if (spec_stop) {
			for (uint32_t j = 0; j < out_n; j++) {
				if (state.count < MAX_TOKENS) {
					state.history[state.count++] = out_toks[j];
				}
				sh->tokens[produced++] = ZLLM_NPU_RPC_LE32(out_toks[j]);
			}
			if (out_n) {
				__atomic_store_n(&sh->count, ZLLM_NPU_RPC_LE32(produced),
						 __ATOMIC_RELEASE);
			}
			reason = ZLLM_NPU_RPC_STOP_EOS;
			break;
		}
		if (!out_n) {
			break;
		}
		for (uint32_t j = 0; j + 1U < out_n && state.count < MAX_TOKENS; j++) {
			state.history[state.count++] = out_toks[j];
		}
		for (uint32_t j = 0; j < out_n; j++) {
			sh->tokens[produced++] = ZLLM_NPU_RPC_LE32(out_toks[j]);
		}
		__atomic_store_n(&sh->count, ZLLM_NPU_RPC_LE32(produced), __ATOMIC_RELEASE);
		cur = out_toks[out_n - 1U];
	}
	sh->stop_reason = ZLLM_NPU_RPC_LE32(reason);
	sh->status = (int32_t)ZLLM_NPU_RPC_LE32(rc);
	__atomic_store_n(&sh->done, ZLLM_NPU_RPC_LE32(1), __ATOMIC_RELEASE);
	reply->arg0 = ZLLM_NPU_RPC_LE64(produced);
	reply->arg1 = ZLLM_NPU_RPC_LE64(reason);
	return rc;
}

static int dispatch(struct zllm_npu_rpc_control *w, const struct zllm_npu_rpc_msg *q,
		    const uint8_t *payload, struct zllm_npu_rpc_msg *reply)
{
	uint16_t cmd = ZLLM_NPU_RPC_LE16(q->command);
	uint64_t model = ZLLM_NPU_RPC_LE64(q->model_id);
	uint64_t session = ZLLM_NPU_RPC_LE64(q->session_id);
	uint64_t arg0 = ZLLM_NPU_RPC_LE64(q->arg0);
	uint64_t arg1 = ZLLM_NPU_RPC_LE64(q->arg1);
	uint32_t size = ZLLM_NPU_RPC_LE32(q->payload_size);
	int rc;

	if (q->flags || q->status || !q->request_id) {
		return -EINVAL;
	}
	if (size && cmd != ZLLM_NPU_RPC_MODEL_CHUNK && cmd != ZLLM_NPU_RPC_PREFILL &&
	    cmd != ZLLM_NPU_RPC_DECODE_STEP && cmd != ZLLM_NPU_RPC_MODEL_OPEN_PATH &&
	    cmd != ZLLM_NPU_RPC_SAMPLE_CFG && cmd != ZLLM_NPU_RPC_VISION_ENCODE &&
	    cmd != ZLLM_NPU_RPC_DECODE_BATCH) {
		return -EINVAL;
	}
	if (cmd == ZLLM_NPU_RPC_NPU_QUIESCE) {
		return unload(true);
	}
	if (cmd == ZLLM_NPU_RPC_HELLO) {
		if (!verify && !state.online) {
			rc = ax_llm_open_hw(axrt);
			if (rc) {
				ax_llm_close_hw(axrt);
				return rc;
			}
		}
		state.online = true;
		reply->arg0 = ZLLM_NPU_RPC_LE64(ZLLM_NPU_RPC_ABI_MAJOR);
		reply->arg1 = ZLLM_NPU_RPC_LE64(verify);
		return 0;
	}
	if (!state.online) {
		return -ENOTCONN;
	}
	if (cmd == ZLLM_NPU_RPC_HEARTBEAT) {
		return 0;
	}
	if (cmd == ZLLM_NPU_RPC_PROF_CTL) {
		return ax_llm_prof_ctl(axrt, arg0);
	}
	if (cmd == ZLLM_NPU_RPC_SAMPLE_CFG) {
		if (size != sizeof(struct zllm_npu_rpc_sample_cfg)) {
			return -EINVAL;
		}
		struct zllm_npu_rpc_sample_cfg cfg;

		memcpy(&cfg, payload, sizeof(cfg));
		if (!verify && axrt) {
			ax_llm_set_sampler(axrt, &cfg);
		}
		return 0;
	}
	if (cmd == ZLLM_NPU_RPC_ABORT) {
		if (!arg0 || arg0 >= ZLLM_NPU_RPC_LE64(q->request_id)) {
			return -EINVAL;
		}
		if (!state.committed) {
			return unload(false);
		}
		state.count = 0;
		if (!verify && axrt) {
			ax_llm_kv_reset(axrt);
		}
		return 0;
	}
	if (cmd == ZLLM_NPU_RPC_MODEL_BEGIN) {
		if (!model || !arg0 || arg0 > MAX_MODEL_BYTES) {
			return -EINVAL;
		}
		rc = unload(false);
		if (rc) {
			return rc;
		}
		state.multi_part = (arg1 != 0);
		if (!state.multi_part) {
			state.bytes = malloc(arg0);
			if (!state.bytes) {
				return -ENOMEM;
			}
		}
		state.length = (uint32_t)arg0;
		state.model = model;
		return 0;
	}
	if (cmd == ZLLM_NPU_RPC_MODEL_OPEN_PATH) {
		if (!model || !size || size >= 512U) {
			return -EINVAL;
		}
		char path[512];

		memcpy(path, payload, size);
		path[size] = '\0';
		rc = unload(false);
		if (rc) {
			return rc;
		}
		if (!verify) {
			rc = ax_llm_open_path(axrt, path);
			if (rc) {
				return rc;
			}
		}
		state.model = model;
		state.committed = true;
		state.multi_part = true;
		return 0;
	}
	if (!model || model != state.model) {
		return -ENOENT;
	}
	switch (cmd) {
	case ZLLM_NPU_RPC_MODEL_PART_BEGIN: {
		if (state.committed || !state.multi_part) {
			return -EINVAL;
		}
		uint32_t kind = (uint32_t)(arg0 >> 32);
		uint32_t index = (uint32_t)(arg0 & 0xffffffffULL);
		uint32_t extra = (uint32_t)(arg1 >> 32);
		uint32_t psize = (uint32_t)(arg1 & 0xffffffffULL);

		if (!psize) {
			return -EINVAL;
		}
		if (!verify) {
			return ax_llm_part_begin(axrt, kind, index, extra, psize);
		}
		return 0;
	}
	case ZLLM_NPU_RPC_MODEL_CHUNK:
		if (state.committed || !size) {
			return -EINVAL;
		}
		if (state.multi_part) {
			if (!verify) {
				rc = ax_llm_part_chunk(axrt, (size_t)arg0, payload, size);
				if (rc) {
					return rc;
				}
			}
			state.received += size;
			return 0;
		}
		if (arg0 != state.received || size > state.length - state.received) {
			return -EINVAL;
		}
		memcpy(state.bytes + state.received, payload, size);
		state.received += size;
		return 0;
	case ZLLM_NPU_RPC_MODEL_COMMIT:
		if (state.committed) {
			return -EINVAL;
		}
		if (!state.multi_part && state.received != state.length) {
			return -EINVAL;
		}
		if (!verify) {
			rc = state.multi_part
			     ? ax_llm_commit_multi(axrt)
			     : ax_llm_load_single(axrt, state.bytes, state.length);
			if (rc) {
				unload(false);
				return rc;
			}
		}
		free(state.bytes);
		state.bytes = NULL;
		state.committed = true;
		reply->arg0 = ZLLM_NPU_RPC_LE64(state.received);
		return 0;
	case ZLLM_NPU_RPC_MODEL_INFO: {
		if (!state.committed) {
			return -ENOENT;
		}
		struct ax_llm_info info = {0};

		if (!verify) {
			rc = ax_llm_get_info(axrt, &info);
			if (rc) {
				return rc;
			}
		}
		uint64_t a0 = ((uint64_t)info.n_layers << 32) |
			      ((uint64_t)(info.prefill_chunk & 0xffffU) << 16) |
			      (uint64_t)(info.max_kv_len & 0xffffU);
		uint64_t a1 = ((uint64_t)info.cmm_used_kib << 32) | (uint64_t)info.vocab_size;

		reply->arg0 = ZLLM_NPU_RPC_LE64(a0);
		reply->arg1 = ZLLM_NPU_RPC_LE64(a1);
		return 0;
	}
	case ZLLM_NPU_RPC_MODEL_UNLOAD:
		return unload(false);
	case ZLLM_NPU_RPC_SESSION_CREATE:
		if (!state.committed || !session) {
			return -EINVAL;
		}
		if (state.session) {
			return -EBUSY;
		}
		state.session = session;
		state.count = 0;
		if (!verify && axrt) {
			ax_llm_kv_reset(axrt);
		}
		return 0;
	}
	if (!session || session != state.session) {
		return -ENOENT;
	}
	switch (cmd) {
	case ZLLM_NPU_RPC_SESSION_DESTROY:
		state.session = 0;
		state.count = 0;
		if (!verify && axrt) {
			ax_llm_kv_reset(axrt);
		}
		return 0;
	case ZLLM_NPU_RPC_KV_RESET:
		state.count = 0;
		if (!verify && axrt) {
			ax_llm_kv_reset(axrt);
		}
		return 0;
	case ZLLM_NPU_RPC_VISION_ENCODE: {
		if (!size) {
			return -EINVAL;
		}
		uint32_t vtok = 0, vhid = 0;

		if (!verify) {
			rc = ax_llm_vision_encode(axrt, payload, size, &vtok, &vhid);
			if (rc) {
				return rc;
			}
		}
		reply->arg0 = ZLLM_NPU_RPC_LE64(vtok);
		reply->arg1 = ZLLM_NPU_RPC_LE64(vhid);
		return 0;
	}
	case ZLLM_NPU_RPC_DECODE_BATCH:
		return decode_batch(w, q, payload, reply);
	case ZLLM_NPU_RPC_PREFILL:
	case ZLLM_NPU_RPC_DECODE_STEP: {
		uint32_t n = size / sizeof(uint32_t);
		uint32_t count = state.count + n;
		uint32_t next;

		if (!size || (size % 4) || (cmd == ZLLM_NPU_RPC_DECODE_STEP && n != 1)) {
			return -EINVAL;
		}
		if (count > MAX_TOKENS) {
			return -ENOSPC;
		}
		ax_llm_prof_step_begin(axrt, n, ZLLM_NPU_RPC_LE64(q->request_id));
		for (uint32_t i = 0; i < n; i++) {
			uint32_t id;

			memcpy(&id, payload + 4 * i, sizeof(id));
			state.history[state.count + i] = ZLLM_NPU_RPC_LE32(id);
		}
		next = state.history[count - 1];
		rc = 0;
		if (!verify) {
			rc = (cmd == ZLLM_NPU_RPC_PREFILL)
			     ? ax_llm_prefill(axrt, state.history + state.count, n, &next)
			     : ax_llm_decode(axrt, state.history[state.count], &next);
		}
		ax_llm_prof_step_end(axrt, n);
		if (rc) {
			return rc;
		}
		state.count = count;
		reply->arg0 = ZLLM_NPU_RPC_LE64(next);
		reply->arg1 = ZLLM_NPU_RPC_LE64(count);
		return 0;
	}
	default:
		return -ENOTSUP;
	}
}

static uint32_t acquire(struct zllm_npu_rpc_index *idx)
{
	return ZLLM_NPU_RPC_LE32(__atomic_load_n(&idx->value, __ATOMIC_ACQUIRE));
}

static void publish(struct zllm_npu_rpc_index *idx, uint32_t value)
{
	__atomic_store_n(&idx->value, ZLLM_NPU_RPC_LE32(value), __ATOMIC_RELEASE);
}

static int process(struct zllm_npu_rpc_control *w)
{
	struct zllm_npu_rpc_header *h = &w->header;

	if (ZLLM_NPU_RPC_LE32(__atomic_load_n(&h->magic, __ATOMIC_ACQUIRE)) !=
	    ZLLM_NPU_RPC_MAGIC) {
		return 0;
	}
	if (ZLLM_NPU_RPC_LE16(h->abi_major) != ZLLM_NPU_RPC_ABI_MAJOR ||
	    ZLLM_NPU_RPC_LE32(h->ring_size) != ZLLM_NPU_RPC_RING_SIZE ||
	    ZLLM_NPU_RPC_LE32(h->window_size) != ZLLM_NPU_RPC_WINDOW_SIZE || !h->generation) {
		return -EPROTO;
	}
	uint64_t generation = ZLLM_NPU_RPC_LE64(h->generation);

	if (state.generation != generation) {
		if (unload(true)) {
			return -EIO;
		}
		int rc = ax_llm_set_prof_ring(axrt, (uint8_t *)w + AXNPU_PROF_VM1_OFFSET,
					      AXNPU_PROF_RING_BYTES);

		if (rc) {
			return rc;
		}
		state.generation = generation;
	}
	uint32_t tx = acquire(&h->tx_tail);
	uint32_t rx = acquire(&h->rx_head);
	uint32_t count = acquire(&h->tx_head) - tx;
	uint32_t used = rx - acquire(&h->rx_tail);

	if (count > ZLLM_NPU_RPC_RING_SIZE || used > ZLLM_NPU_RPC_RING_SIZE) {
		return -EPROTO;
	}
	if (!count || used == ZLLM_NPU_RPC_RING_SIZE) {
		return 0;
	}
	struct zllm_npu_rpc_msg q = w->tx[tx % ZLLM_NPU_RPC_RING_SIZE];
	struct zllm_npu_rpc_msg reply = {
		.command = q.command, .request_id = q.request_id, .generation = q.generation,
		.model_id = q.model_id, .session_id = q.session_id,
	};
	uint32_t offset = ZLLM_NPU_RPC_LE32(q.payload_offset);
	uint32_t size = ZLLM_NPU_RPC_LE32(q.payload_size);
	int rc;

	if (ZLLM_NPU_RPC_LE64(q.generation) != generation) {
		rc = -ESTALE;
	} else if (!zllm_npu_rpc_payload_valid(1, offset, size)) {
		rc = -EINVAL;
	} else {
		rc = dispatch(w, &q, (uint8_t *)w + offset, &reply);
	}
	reply.status = (int32_t)ZLLM_NPU_RPC_LE32(rc);
	w->rx[rx % ZLLM_NPU_RPC_RING_SIZE] = reply;
	publish(&h->tx_tail, tx + 1);
	publish(&h->rx_head, rx + 1);
	return 1;
}

static void stop(int signo)
{
	(void)signo;
	stopping = 1;
}

static uint64_t monotonic_us(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000U + ts.tv_nsec / 1000U;
}

static int serve(int fd, bool file, struct zllm_npu_rpc_control *w)
{
	struct pollfd pfd = { .fd = fd, .events = POLLIN };
	uint64_t spin_until = 0;

	while (!stopping) {
		int rc = process(w);

		if (rc < 0) {
			return rc;
		}
		if (rc > 0) {
			if (!file && ioctl(fd, RING_HOST) < 0) {
				return -errno;
			}
			spin_until = monotonic_us() + 2000U;
			continue;
		}
		if (spin_until && monotonic_us() < spin_until) {
			continue;
		}
		spin_until = 0;
		rc = file ? poll(NULL, 0, 1) : poll(&pfd, 1, 100);
		if (rc < 0 && errno != EINTR) {
			return -errno;
		}
		if (rc > 0) {
			uint32_t event;

			if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
				return -ENODEV;
			}
			ssize_t n = read(fd, &event, sizeof(event));

			if (n < 0 && (errno == EINTR || errno == EAGAIN)) {
				continue;
			}
			if (n != sizeof(event)) {
				return -EIO;
			}
		}
	}
	return 0;
}

int main(int argc, char **argv)
{
	static const struct option options[] = {
		{ "device", required_argument, NULL, 'd' },
		{ "shm-file", required_argument, NULL, 'f' },
		{ "mode", required_argument, NULL, 'm' },
		{ NULL, 0, NULL, 0 },
	};
	const char *path = NULL;
	bool file = false;
	int opt;

	while ((opt = getopt_long(argc, argv, "", options, NULL)) != -1) {
		if ((opt == 'd' || opt == 'f') && !path) {
			path = optarg;
			file = (opt == 'f');
		} else if (opt == 'm' && !strcmp(optarg, "rpc-verify")) {
			verify = true;
		} else if (opt == 'm' && !strcmp(optarg, "ax-engine")) {
			verify = false;
		} else {
			return 2;
		}
	}
	if (optind != argc) {
		return 2;
	}
#ifndef HAVE_AX_ENGINE
	if (!verify) {
		fprintf(stderr, "AX Engine requires AX_SDK_INCLUDE at build time\n");
		return 2;
	}
#endif
	axrt = ax_llm_create();
	if (!axrt) {
		return 1;
	}
	int fd = open(path ? path : "/dev/zvisor_ivshmem0", O_RDWR | O_CLOEXEC | O_NONBLOCK);
	struct stat st;

	if (fd < 0) {
		perror("open ivshmem");
		ax_llm_destroy(axrt);
		return 1;
	}
	if (fstat(fd, &st) || (file ? !S_ISREG(st.st_mode) ||
	    st.st_size != ZLLM_NPU_RPC_WINDOW_SIZE : !S_ISCHR(st.st_mode))) {
		fprintf(stderr, "Invalid ivshmem device or file size\n");
		close(fd);
		ax_llm_destroy(axrt);
		return 1;
	}
	void *window = mmap(NULL, ZLLM_NPU_RPC_WINDOW_SIZE, PROT_READ | PROT_WRITE,
			    MAP_SHARED, fd, 0);
	if (window == MAP_FAILED) {
		perror("mmap ivshmem");
		close(fd);
		ax_llm_destroy(axrt);
		return 1;
	}
	signal(SIGINT, stop);
	signal(SIGTERM, stop);
	int rc = serve(fd, file, window);

	(void)unload(true);
	ax_llm_destroy(axrt);
	munmap(window, ZLLM_NPU_RPC_WINDOW_SIZE);
	close(fd);
	if (rc) {
		fprintf(stderr, "ivshmem: %s\n", strerror(-rc));
	}
	return rc ? 1 : 0;
}
