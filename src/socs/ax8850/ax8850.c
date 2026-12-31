/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <zephyr/arch/arm64/cpu.h>
#include <zephyr/arch/arm64/cache.h>
#include <zephyr/devicetree.h>
#include <zephyr/kernel.h>
#include <errno.h>
#include <stdio.h>

#include "ax8850.h"

#define DRAM_BASE  ((uint64_t)DT_REG_ADDR(DT_CHOSEN(zephyr_sram)))
#define DRAM_END   (DRAM_BASE + (uint64_t)DT_REG_SIZE(DT_CHOSEN(zephyr_sram)))
#define ARENA_BASE ((uint64_t)CONFIG_LLM_ARENA_PHYS_ADDR)
#define ARENA_END  (ARENA_BASE + (uint64_t)CONFIG_LLM_ARENA_MAX_SIZE)
#define MODEL_BASE ((uint64_t)CONFIG_LLM_MODEL_PHYS_ADDR)
#define MODEL_END  (MODEL_BASE + (uint64_t)CONFIG_LLM_MODEL_MAX_SIZE)

#define RANGES_DISJOINT(a0, a1, b0, b1) (((a1) <= (b0)) || ((b1) <= (a0)))

BUILD_ASSERT(IS_ALIGNED(CONFIG_LLM_ARENA_PHYS_ADDR | CONFIG_LLM_ARENA_MAX_SIZE |
			 CONFIG_LLM_MODEL_PHYS_ADDR | CONFIG_LLM_MODEL_MAX_SIZE, BIT(21)),
	     "AX8850 LLM regions must be 2 MiB aligned");
BUILD_ASSERT(CONFIG_LLM_ARENA_MAX_SIZE && CONFIG_LLM_MODEL_MAX_SIZE &&
	     RANGES_DISJOINT(ARENA_BASE, ARENA_END, MODEL_BASE, MODEL_END) &&
	     RANGES_DISJOINT(ARENA_BASE, ARENA_END, DRAM_BASE, DRAM_END) &&
	     RANGES_DISJOINT(MODEL_BASE, MODEL_END, DRAM_BASE, DRAM_END),
	     "Expected non-overlapping AX8850 arena, model, and Zephyr DRAM regions");

#define ID_AA64ISAR0_DP_MASK     GENMASK64(47, 44)
#define MIDR_PARTNUM_MASK        GENMASK64(15, 4)
#define ID_AA64ISAR0_ATOMIC_MASK GENMASK64(23, 20)
#define CORTEX_A55_PART          0xd05U

static int slot_to_cpu[CONFIG_MP_MAX_NUM_CPUS];
static unsigned int host_cpu_count;

struct cpu_sample {
	uint64_t mpidr;
	uint64_t midr;
	uint64_t isar0;
	uint64_t ctr;
	int cpu;
};

static struct k_thread probe_thread;
K_THREAD_STACK_DEFINE(probe_stack, 2048);

static void sample_cpu(void *arg, void *unused1, void *unused2)
{
	struct cpu_sample *sample = arg;

	ARG_UNUSED(unused1);
	ARG_UNUSED(unused2);
	sample->cpu = arch_curr_cpu()->id;
	sample->mpidr = GET_MPIDR();
	sample->midr = read_sysreg(midr_el1);
	sample->isar0 = read_sysreg(id_aa64isar0_el1);
	sample->ctr = read_sysreg(ctr_el0);
}

struct llm_request {
	shell_cmd_handler handler;
	const struct shell *sh;
	size_t argc;
	char **argv;
	struct k_sem done;
	int result;
};

static struct k_thread inference_thread;
K_THREAD_STACK_DEFINE(inference_stack, 32768);
K_MSGQ_DEFINE_STATIC_TYPE(inference_queue, struct llm_request *, 1);
static atomic_t inference_ready;

static void inference_loop(void *unused1, void *unused2, void *unused3)
{
	ARG_UNUSED(unused1);
	ARG_UNUSED(unused2);
	ARG_UNUSED(unused3);

	for (;;) {
		struct llm_request *request;

		k_msgq_get(&inference_queue, &request, K_FOREVER);
		request->result = request->handler(request->sh, request->argc, request->argv);
		k_sem_give(&request->done);
	}
}

int llm_ax8850_init(void)
{
	const unsigned int n_cpus = arch_num_cpus();
	unsigned int slot = 0U;

	for (unsigned int cpu = 0U; cpu < n_cpus; ++cpu) {
		struct cpu_sample sample = {0};
		k_tid_t thread = k_thread_create(&probe_thread, probe_stack,
						 K_THREAD_STACK_SIZEOF(probe_stack), sample_cpu,
						 &sample, NULL, NULL, K_PRIO_COOP(2), 0, K_FOREVER);
		int err = k_thread_cpu_pin(thread, (int)cpu);

		if (err) {
			k_thread_abort(thread);
			return err;
		}
		k_thread_start(thread);
		err = k_thread_join(thread, K_SECONDS(2));
		if (err) {
			k_thread_abort(thread);
			printf("[cpu] probe did not finish on CPU %u (%d)\n", cpu, err);
			return err;
		}

		unsigned int part = FIELD_GET(MIDR_PARTNUM_MASK, sample.midr);
		unsigned int dotprod = FIELD_GET(ID_AA64ISAR0_DP_MASK, sample.isar0);
		unsigned int lse = FIELD_GET(ID_AA64ISAR0_ATOMIC_MASK, sample.isar0);
		unsigned int dminline = (sample.ctr >> CTR_EL0_DMINLINE_SHIFT) &
					CTR_EL0_DMINLINE_MASK;
		unsigned int dcache_line = 4U << dminline;

		printf("[cpu] logical=%d MPIDR=0x%llx MIDR=0x%llx part=0x%x "
		       "DotProd=%u Atomic=%u D-cache-line=%uB\n",
		       sample.cpu, (unsigned long long)sample.mpidr,
		       (unsigned long long)sample.midr, part, dotprod, lse, dcache_line);
		if (sample.cpu != (int)cpu || part != CORTEX_A55_PART ||
		    dotprod != 1U || lse < 2U) {
			return -ENODEV;
		}
		slot_to_cpu[slot++] = (int)cpu;
	}

	host_cpu_count = slot;

	k_tid_t thread = k_thread_create(&inference_thread, inference_stack,
					 K_THREAD_STACK_SIZEOF(inference_stack), inference_loop,
					 NULL, NULL, NULL, K_PRIO_COOP(2), 0, K_FOREVER);
	int err = k_thread_cpu_pin(thread, slot_to_cpu[0]);

	if (err) {
		k_thread_abort(thread);
		return err;
	}
	k_thread_start(thread);
	atomic_set(&inference_ready, 1);
	return 0;
}

unsigned int llm_ax8850_cpu_count(void)
{
	if (!atomic_get(&inference_ready) || host_cpu_count == 0U) {
		return arch_num_cpus();
	}
	return host_cpu_count;
}

int llm_ax8850_cpu(unsigned int slot)
{
	if (!atomic_get(&inference_ready) || slot >= host_cpu_count) {
		return (int)slot;
	}
	return slot_to_cpu[slot];
}

int llm_ax8850_run(shell_cmd_handler handler, const struct shell *sh, size_t argc, char **argv)
{
	if (!atomic_get(&inference_ready)) {
		return -ENODEV;
	}

	struct llm_request request = {
		.handler = handler,
		.sh = sh,
		.argc = argc,
		.argv = argv,
	};
	struct llm_request *queued = &request;

	k_sem_init(&request.done, 0, 1);
	int err = k_msgq_put(&inference_queue, &queued, K_FOREVER);

	if (err) {
		return err;
	}
	k_sem_take(&request.done, K_FOREVER);
	return request.result;
}
