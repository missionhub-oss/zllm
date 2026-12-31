/* SPDX-License-Identifier: Apache-2.0 */
#include "axnpu_vm.h"
#include "axnpu_rpc.h"
#include "zllm_axb.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <zephyr/devicetree.h>
#include <zephyr/kernel.h>
#include <zephyr/kernel/internal/mm.h>

#define MODEL       DT_REG_ADDR(DT_NODELABEL(axmodel_stage))
#define MODEL_LIMIT DT_REG_SIZE(DT_NODELABEL(axmodel_stage))
#define PAGE        CONFIG_MMU_PAGE_SIZE
#define MODEL_CHUNK MB(8)
#define BOOT_MS     30000
#define REQUEST_MS  10000
#define COMMIT_MS   60000
#define PREFILL_MS  60000
#define MAX_SECS    160U

BUILD_ASSERT(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);

static K_MUTEX_DEFINE(control);
static K_THREAD_STACK_DEFINE(monitor_stack, 4096);
static struct k_thread monitor_thread;
static struct axnpu_rpc rpc;
static struct axnpu_status status;
static struct axnpu_model_meta model_meta;
static struct zaxb_section zaxb_secs[MAX_SECS];
static uint32_t history[CONFIG_LLM_DEFAULT_CTX];
static uint32_t active_slot;
static bool monitoring;
static atomic_t recovering;

static void *map_stage(uintptr_t hpa, size_t bytes)
{
	uintptr_t aligned = ROUND_DOWN(hpa, PAGE);
	size_t pad = hpa - aligned;
	uint8_t *base = k_mem_map_phys_guard(aligned, ROUND_UP(bytes + pad, PAGE),
					     K_MEM_CACHE_WB | K_MEM_PERM_RW | K_MEM_MAP_UNINIT,
					     false);

	return base ? (base + pad) : NULL;
}

static void unmap_stage(void *ptr, uintptr_t hpa, size_t bytes)
{
	uintptr_t aligned = ROUND_DOWN(hpa, PAGE);
	size_t pad = hpa - aligned;

	k_mem_unmap_phys_guard((uint8_t *)ptr - pad, ROUND_UP(bytes + pad, PAGE), false);
}

static int simple(uint16_t cmd, int timeout)
{
	struct zllm_npu_rpc_msg msg = { .command = cmd };

	return axnpu_rpc_call(&rpc, &msg, NULL, 0, timeout);
}

static int session(uint16_t cmd)
{
	struct zllm_npu_rpc_msg msg = { .command = cmd, .model_id = 1, .session_id = 1 };

	return axnpu_rpc_call(&rpc, &msg, NULL, 0, REQUEST_MS);
}

static void unload(void)
{
	struct zllm_npu_rpc_msg msg = {
		.command = ZLLM_NPU_RPC_MODEL_UNLOAD, .model_id = 1,
	};

	(void)axnpu_rpc_call(&rpc, &msg, NULL, 0, 500);
}

static bool probe_zaxb_header(struct zaxb_header *hdr_out)
{
	void *p = map_stage(MODEL, sizeof(*hdr_out));

	if (!p) {
		return false;
	}
	memcpy(hdr_out, p, sizeof(*hdr_out));
	unmap_stage(p, MODEL, sizeof(*hdr_out));

	return hdr_out->magic == ZAXB_MAGIC &&
	       hdr_out->version == ZAXB_VERSION &&
	       hdr_out->section_count > 0U &&
	       hdr_out->section_count <= MAX_SECS &&
	       hdr_out->total_size >= sizeof(*hdr_out) &&
	       hdr_out->total_size <= MODEL_LIMIT &&
	       hdr_out->sections_offset +
		       (uint64_t)hdr_out->section_count * sizeof(struct zaxb_section) <=
		       hdr_out->total_size;
}

static void query_runtime_info(void)
{
	struct zllm_npu_rpc_msg msg = {
		.command = ZLLM_NPU_RPC_MODEL_INFO, .model_id = 1,
	};

	if (axnpu_rpc_call(&rpc, &msg, NULL, 0, REQUEST_MS) != 0) {
		return;
	}
	uint32_t n_layers = (uint32_t)(msg.arg0 >> 32);
	uint32_t prefill_chunk = (uint32_t)((msg.arg0 >> 16) & 0xffffU);
	uint32_t max_kv = (uint32_t)(msg.arg0 & 0xffffU);
	uint32_t cmm_kib = (uint32_t)(msg.arg1 >> 32);
	uint32_t vocab = (uint32_t)(msg.arg1 & 0xffffffffU);

	if (n_layers) {
		model_meta.n_layers = n_layers;
	}
	if (prefill_chunk) {
		model_meta.prefill_chunk = prefill_chunk;
	}
	if (max_kv) {
		model_meta.max_seq = max_kv;
	}
	if (cmm_kib) {
		model_meta.cmm_used_kib = cmm_kib;
	}
	if (vocab) {
		model_meta.vocab_size = vocab;
	}
}

static int copy_stage_to_ram(uintptr_t src_hpa, uint8_t *dst, size_t size)
{
	for (size_t off = 0; off < size; off += MODEL_CHUNK) {
		size_t n = MIN(MODEL_CHUNK, size - off);
		void *p = map_stage(src_hpa + off, n);

		if (!p) {
			return -ENOMEM;
		}
		memcpy(dst + off, p, n);
		unmap_stage(p, src_hpa + off, n);
	}
	return 0;
}

static int upload_zaxb(const struct zaxb_header *hdr)
{
	size_t sec_bytes = (size_t)hdr->section_count * sizeof(struct zaxb_section);
	void *sec_map = map_stage(MODEL + (uintptr_t)hdr->sections_offset, sec_bytes);

	if (!sec_map) {
		return -ENOMEM;
	}
	memcpy(zaxb_secs, sec_map, sec_bytes);
	unmap_stage(sec_map, MODEL + (uintptr_t)hdr->sections_offset, sec_bytes);

	memset(&model_meta, 0, sizeof(model_meta));
	model_meta.is_zaxb = true;
	memcpy(model_meta.model_name, hdr->model_name, sizeof(model_meta.model_name));
	model_meta.model_name[sizeof(model_meta.model_name) - 1U] = '\0';
	model_meta.chat_family = hdr->chat_family;
	model_meta.vocab_size = hdr->vocab_size;
	model_meta.hidden_size = hdr->hidden_size;
	model_meta.n_layers = hdr->n_layers;
	model_meta.max_seq = hdr->max_seq;
	model_meta.ht_mask = hdr->ht_mask;
	model_meta.bos_id = hdr->bos_id;
	model_meta.eos_1 = hdr->eos_1;
	model_meta.eos_2 = hdr->eos_2;
	model_meta.im_start_id = hdr->im_start_id;
	model_meta.im_end_id = hdr->im_end_id;
	model_meta.think_start_id = hdr->think_start_id;
	model_meta.think_end_id = hdr->think_end_id;
	model_meta.total_bytes = (uint32_t)hdr->total_size;

	/* Copy native ZLLM BPE tokenizer table into VM0 LLM_ARENA. */
	for (uint32_t i = 0; i < hdr->section_count; i++) {
		if (zaxb_secs[i].kind != ZAXB_SEC_TOKENIZER) {
			continue;
		}
		if (zaxb_secs[i].offset + zaxb_secs[i].size > hdr->total_size ||
		    zaxb_secs[i].size > CONFIG_LLM_ARENA_MAX_SIZE) {
			return -EINVAL;
		}
		uint8_t *arena = (uint8_t *)(uintptr_t)CONFIG_LLM_ARENA_PHYS_ADDR;
		int rc = copy_stage_to_ram(MODEL + (uintptr_t)zaxb_secs[i].offset,
					   arena, (size_t)zaxb_secs[i].size);
		if (rc) {
			return rc;
		}
		model_meta.tok_base = arena;
		model_meta.tok_size = (size_t)zaxb_secs[i].size;
		break;
	}
	if (!model_meta.tok_base) {
		return -EINVAL;
	}

	printf("[axnpu] loading %s (%.2f MiB, %u layers) to VM1 NPU...\n",
	       model_meta.model_name, (double)hdr->total_size / (1024.0 * 1024.0),
	       hdr->n_layers);

	struct zllm_npu_rpc_msg msg = {
		.command = ZLLM_NPU_RPC_MODEL_BEGIN,
		.model_id = 1,
		.arg0 = hdr->total_size,
		.arg1 = 1, /* multi-part ZAXB streaming */
	};
	int rc = axnpu_rpc_call(&rpc, &msg, NULL, 0, REQUEST_MS);

	for (uint32_t i = 0; !rc && i < hdr->section_count; i++) {
		uint32_t kind = zaxb_secs[i].kind;

		if (kind == ZAXB_SEC_TOKENIZER) {
			continue;
		}
		if (kind == ZAXB_SEC_VISION) {
			model_meta.has_vision = true;
		}
		if (zaxb_secs[i].offset + zaxb_secs[i].size > hdr->total_size ||
		    zaxb_secs[i].size > UINT32_MAX) {
			rc = -EINVAL;
			break;
		}
		uint32_t extra = (kind == ZAXB_SEC_EMBED)
				 ? ((hdr->embed_dtype << 16) | (hdr->hidden_size & 0xffffU))
				 : 0U;

		msg = (struct zllm_npu_rpc_msg){
			.command = ZLLM_NPU_RPC_MODEL_PART_BEGIN,
			.model_id = 1,
			.arg0 = ((uint64_t)kind << 32) | zaxb_secs[i].index,
			.arg1 = ((uint64_t)extra << 32) | zaxb_secs[i].size,
		};
		rc = axnpu_rpc_call(&rpc, &msg, NULL, 0, REQUEST_MS);

		for (size_t off = 0; !rc && off < (size_t)zaxb_secs[i].size; off += MODEL_CHUNK) {
			size_t n = MIN(MODEL_CHUNK, (size_t)zaxb_secs[i].size - off);
			uintptr_t hpa = MODEL + (uintptr_t)zaxb_secs[i].offset + off;
			void *chunk = map_stage(hpa, n);

			if (!chunk) {
				rc = -ENOMEM;
				break;
			}
			msg = (struct zllm_npu_rpc_msg){
				.command = ZLLM_NPU_RPC_MODEL_CHUNK,
				.model_id = 1,
				.arg0 = off,
			};
			rc = axnpu_rpc_call(&rpc, &msg, chunk, n, COMMIT_MS);
			unmap_stage(chunk, hpa, n);
		}
	}
	if (!rc) {
		msg = (struct zllm_npu_rpc_msg){
			.command = ZLLM_NPU_RPC_MODEL_COMMIT,
			.model_id = 1,
		};
		rc = axnpu_rpc_call(&rpc, &msg, NULL, 0, COMMIT_MS);
	}
	if (!rc) {
		query_runtime_info();
		rc = session(ZLLM_NPU_RPC_SESSION_CREATE);
	}
	if (rc) {
		unload();
		memset(&model_meta, 0, sizeof(model_meta));
	}
	return rc;
}

static int upload_single(uint32_t bytes)
{
	struct zllm_npu_rpc_msg msg = {
		.command = ZLLM_NPU_RPC_MODEL_BEGIN, .model_id = 1, .arg0 = bytes,
	};
	int rc = axnpu_rpc_call(&rpc, &msg, NULL, 0, REQUEST_MS);

	memset(&model_meta, 0, sizeof(model_meta));
	for (size_t off = 0; !rc && off < bytes; off += MODEL_CHUNK) {
		size_t n = MIN(MODEL_CHUNK, bytes - off);
		void *chunk = map_stage(MODEL + off, n);

		if (!chunk) {
			rc = -ENOMEM;
			break;
		}
		msg = (struct zllm_npu_rpc_msg){
			.command = ZLLM_NPU_RPC_MODEL_CHUNK, .model_id = 1, .arg0 = off,
		};
		rc = axnpu_rpc_call(&rpc, &msg, chunk, n, REQUEST_MS);
		unmap_stage(chunk, MODEL + off, n);
	}
	if (!rc) {
		msg = (struct zllm_npu_rpc_msg){
			.command = ZLLM_NPU_RPC_MODEL_COMMIT, .model_id = 1,
		};
		rc = axnpu_rpc_call(&rpc, &msg, NULL, 0, BOOT_MS);
	}
	if (!rc) {
		rc = session(ZLLM_NPU_RPC_SESSION_CREATE);
	}
	if (rc) {
		unload();
	}
	return rc;
}

static int upload(uint32_t *bytes_inout)
{
	struct zaxb_header hdr;

	if (!status.verify && probe_zaxb_header(&hdr)) {
		if (*bytes_inout && *bytes_inout != (uint32_t)hdr.total_size) {
			return -EINVAL;
		}
		*bytes_inout = (uint32_t)hdr.total_size;
		return upload_zaxb(&hdr);
	}
	if (!*bytes_inout || *bytes_inout > MODEL_LIMIT) {
		return -EINVAL;
	}
	return upload_single(*bytes_inout);
}

static int forward(bool decode, const uint32_t *tokens, uint32_t n, uint32_t *next)
{
	struct zllm_npu_rpc_msg msg = {
		.command = decode ? ZLLM_NPU_RPC_DECODE_STEP : ZLLM_NPU_RPC_PREFILL,
		.model_id = 1, .session_id = 1,
	};
	int rc = axnpu_rpc_call(&rpc, &msg, tokens, n * sizeof(*tokens),
				decode ? REQUEST_MS : PREFILL_MS);

	if (!rc && msg.arg0 > UINT32_MAX) {
		rc = -EPROTO;
	}
	if (!rc && next) {
		*next = (uint32_t)msg.arg0;
	}
	return rc;
}

static int connect_peer(bool reset)
{
	bool was_verify = status.verify;
	int rc;

	if (status.online && reset) {
		(void)simple(ZLLM_NPU_RPC_NPU_QUIESCE, 500);
	}
	status.online = false;
	axnpu_rpc_reset(&rpc);
	status.generation = rpc.generation;
	status.vm_state = axnpu_rpc_local_peer();

	struct zllm_npu_rpc_msg hello = { .command = ZLLM_NPU_RPC_HELLO };

	rc = axnpu_rpc_call(&rpc, &hello, NULL, 0, BOOT_MS);
	if (rc || hello.arg0 != ZLLM_NPU_RPC_ABI_MAJOR || hello.arg1 > 1) {
		return rc ? rc : -EPROTO;
	}
	status.verify = hello.arg1 != 0;
	if (status.model_bytes) {
		if (status.verify != was_verify) {
			return -EPROTO;
		}
		uint32_t bytes = status.model_bytes;

		rc = upload(&bytes);
		if (!rc && status.history_count) {
			rc = forward(false, history, status.history_count, NULL);
		}
	}
	status.online = !rc;
	return rc;
}

static void monitor(void *a, void *b, void *c)
{
	ARG_UNUSED(a);
	ARG_UNUSED(b);
	ARG_UNUSED(c);
	for (;;) {
		k_sleep(K_SECONDS(2));
		k_mutex_lock(&control, K_FOREVER);
		if (status.online && simple(ZLLM_NPU_RPC_HEARTBEAT, 1000)) {
			atomic_set(&recovering, 1);
			status.last_error = connect_peer(true);
			atomic_clear(&recovering);
		}
		k_mutex_unlock(&control);
	}
}

int axnpu_vm_start(bool reset)
{
	int rc = k_mutex_lock(&control, K_NO_WAIT);

	if (rc) {
		return -EBUSY;
	}
	if (status.online && !reset) {
		goto out;
	}
	rc = axnpu_rpc_init(&rpc);
	if (rc) {
		goto out;
	}
	atomic_set(&recovering, 1);
	rc = connect_peer(reset);
	atomic_clear(&recovering);
	if (!rc && !monitoring) {
		k_tid_t tid = k_thread_create(&monitor_thread, monitor_stack,
			K_THREAD_STACK_SIZEOF(monitor_stack), monitor, NULL, NULL, NULL,
			K_PRIO_PREEMPT(5), 0, K_FOREVER);

		rc = k_thread_cpu_pin(tid, 0);
		if (rc) {
			k_thread_abort(tid);
			status.online = false;
		} else {
			k_thread_start(tid);
			monitoring = true;
		}
	}
out:
	status.last_error = rc;
	k_mutex_unlock(&control);
	return rc;
}

void axnpu_vm_status(struct axnpu_status *out)
{
	k_mutex_lock(&control, K_FOREVER);
	*out = status;
	k_mutex_unlock(&control);
}

bool axnpu_vm_has_zaxb(void)
{
	struct zaxb_header hdr;

	return probe_zaxb_header(&hdr);
}

void axnpu_vm_meta(struct axnpu_model_meta *meta)
{
	if (!meta) {
		return;
	}
	k_mutex_lock(&control, K_FOREVER);
	*meta = model_meta;
	k_mutex_unlock(&control);
}

int axnpu_vm_ping(void)
{
	if (atomic_get(&recovering) || k_mutex_lock(&control, K_MSEC(1100))) {
		return -EBUSY;
	}
	int rc = status.online ? simple(ZLLM_NPU_RPC_HEARTBEAT, 1000) : -ENOTCONN;

	k_mutex_unlock(&control);
	return rc;
}

int axnpu_vm_load(uint32_t bytes)
{
	if (bytes > MODEL_LIMIT) {
		return -EINVAL;
	}
	if (atomic_get(&recovering) || k_mutex_lock(&control, K_MSEC(5000))) {
		return -EBUSY;
	}
	uint32_t actual = bytes;
	int rc = status.online ? upload(&actual) : -ENOTCONN;

	status.last_error = rc;
	status.model_bytes = rc ? 0 : actual;
	status.history_count = 0;
	k_mutex_unlock(&control);
	return rc;
}

int axnpu_vm_load_path(const char *path)
{
	if (!path || !path[0] || strlen(path) >= 512U) {
		return -EINVAL;
	}
	if (atomic_get(&recovering) || k_mutex_lock(&control, K_MSEC(5000))) {
		return -EBUSY;
	}
	int rc = -ENOTCONN;

	if (status.online) {
		struct zllm_npu_rpc_msg msg = {
			.command = ZLLM_NPU_RPC_MODEL_OPEN_PATH,
			.model_id = 1,
		};

		rc = axnpu_rpc_call(&rpc, &msg, path, strlen(path), COMMIT_MS);
		if (!rc) {
			memset(&model_meta, 0, sizeof(model_meta));
			strncpy(model_meta.model_name, path, sizeof(model_meta.model_name) - 1U);
			query_runtime_info();
			rc = session(ZLLM_NPU_RPC_SESSION_CREATE);
		}
	}
	status.last_error = rc;
	status.model_bytes = rc ? 0 : 1U;
	status.history_count = 0;
	k_mutex_unlock(&control);
	return rc;
}

void axnpu_vm_detach(void)
{
	k_mutex_lock(&control, K_FOREVER);
	if (status.online && status.model_bytes) {
		unload();
	}
	status.model_bytes = 0;
	status.history_count = 0;
	memset(&model_meta, 0, sizeof(model_meta));
	k_mutex_unlock(&control);
}

int axnpu_vm_set_sampler(float temperature, uint32_t top_k, float top_p,
			 float rep_penalty, uint32_t penalty_window, uint64_t rng_seed)
{
	if (atomic_get(&recovering) || k_mutex_lock(&control, K_MSEC(2000))) {
		return -EBUSY;
	}
	int rc = -ENOTCONN;

	if (status.online) {
		struct zllm_npu_rpc_sample_cfg cfg = {
			.top_k = top_k,
			.penalty_window = penalty_window,
			.rng_seed = rng_seed,
		};

		memcpy(&cfg.temperature_bits, &temperature, sizeof(float));
		memcpy(&cfg.top_p_bits, &top_p, sizeof(float));
		memcpy(&cfg.rep_penalty_bits, &rep_penalty, sizeof(float));

		struct zllm_npu_rpc_msg msg = {
			.command = ZLLM_NPU_RPC_SAMPLE_CFG,
			.model_id = 1,
		};

		rc = axnpu_rpc_call(&rpc, &msg, &cfg, sizeof(cfg), REQUEST_MS);
	}
	k_mutex_unlock(&control);
	return rc;
}

void axnpu_vm_clear(uint32_t slot)
{
	k_mutex_lock(&control, K_FOREVER);
	if (active_slot == slot || status.history_count) {
		if (status.online && status.model_bytes) {
			(void)session(ZLLM_NPU_RPC_KV_RESET);
		}
		status.history_count = 0;
	}
	k_mutex_unlock(&control);
}

int axnpu_vm_prefill(uint32_t slot, const uint32_t *tokens, uint32_t n, uint32_t *next)
{
	if (!tokens || !n) {
		return -EINVAL;
	}
	if (atomic_get(&recovering) || k_mutex_lock(&control, K_MSEC(5000))) {
		return -EBUSY;
	}
	int rc = 0;

	if (!status.online || !status.model_bytes || status.verify) {
		rc = -ENODEV;
		goto out;
	}
	if (active_slot != slot) {
		rc = session(ZLLM_NPU_RPC_KV_RESET);
		status.history_count = 0;
		active_slot = slot;
	}
	if (!rc) {
		rc = forward(false, tokens, n, next);
	}
	if (!rc) {
		if (status.history_count + n <= ARRAY_SIZE(history)) {
			memcpy(history + status.history_count, tokens, n * sizeof(*tokens));
		}
		status.history_count += n;
	}
out:
	status.last_error = rc;
	k_mutex_unlock(&control);
	return rc;
}

int axnpu_vm_decode(uint32_t slot, uint32_t token, uint32_t *next)
{
	if (atomic_get(&recovering) || k_mutex_lock(&control, K_MSEC(5000))) {
		return -EBUSY;
	}
	int rc = 0;

	if (!status.online || !status.model_bytes || status.verify) {
		rc = -ENODEV;
		goto out;
	}
	if (active_slot != slot) {
		rc = -EINVAL;
		goto out;
	}
	rc = forward(true, &token, 1U, next);
	if (!rc) {
		if (status.history_count < ARRAY_SIZE(history)) {
			history[status.history_count] = token;
		}
		status.history_count++;
	}
out:
	status.last_error = rc;
	k_mutex_unlock(&control);
	return rc;
}

int axnpu_vm_infer(uint32_t slot, const uint32_t *tokens, uint32_t pos, uint32_t n,
		   bool decode, uint32_t vocab, uint32_t *next)
{
	if (!tokens || !next || pos > ARRAY_SIZE(history) || !n || n > ARRAY_SIZE(history) - pos) {
		return -EINVAL;
	}
	if (atomic_get(&recovering) || k_mutex_lock(&control, K_MSEC(1100))) {
		return -EBUSY;
	}
	int rc = 0;

	if (!status.online || !status.model_bytes || status.verify) {
		rc = -ENODEV;
		goto out;
	}
	if (!pos || active_slot != slot || pos != status.history_count) {
		rc = session(ZLLM_NPU_RPC_KV_RESET);
		if (!rc && pos) {
			rc = forward(false, tokens, pos, NULL);
		}
	}
	if (!rc) {
		rc = forward(decode, tokens + pos, n, next);
	}
	if (!rc && *next >= vocab) {
		rc = -EPROTO;
	}
	if (!rc) {
		memcpy(history, tokens, (pos + n) * sizeof(*tokens));
		status.history_count = pos + n;
		active_slot = slot;
	}
out:
	status.last_error = rc;
	k_mutex_unlock(&control);
	return rc;
}
