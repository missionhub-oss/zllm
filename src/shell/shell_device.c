/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "shell_common.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <zephyr/kernel.h>
#include <zephyr/shell/shell.h>

#include "cpu_ops.h"
#include "llm_engine.h"
#ifdef CONFIG_LLM_AXNPU
#include "axnpu_vm.h"
#endif
#ifdef CONFIG_LLM_RK3588
#include "rk3588.h"
#endif

static int cmd_device_info(const struct shell *sh, size_t argc, char **argv)
{
	ARG_UNUSED(argc);
	ARG_UNUSED(argv);
	shell_print(sh, "board  : %s", CONFIG_BOARD);
	shell_print(sh, "cpu    : %s (%u configured, %u active threads, DotProd=%u)",
		    zllm_cpu_backend_name(), arch_num_cpus(), tp_get_threads(),
		    zllm_cpu_dotprod_level());
	shell_print(sh, "timer  : %u Hz", sys_clock_hw_cycles_per_sec());
#ifdef CONFIG_LLM_RK3588
	if (llm_rk3588_get_vm2_sim()) {
		shell_print(sh, "affinity: CPU %d (A55, vm2_sim, curr=%d)",
			    llm_rk3588_cpu(LLM_RK3588_VM2_A55_SLOT), arch_curr_cpu()->id);
	} else {
		printf("affinity:");
		for (uint32_t slot = 0; slot < tp_get_threads(); ++slot) {
			printf(" %d(%s)", llm_rk3588_cpu(slot),
			       slot < LLM_RK3588_A76_COUNT ? "A76" : "A55");
		}
		printf(" (curr=%d)\n", arch_curr_cpu()->id);
	}
#endif
	zllm_engine_print_stats(sh);
	return 0;
}

static int cmd_device_threads(const struct shell *sh, size_t argc, char **argv)
{
	if (argc >= 2) {
		uint32_t n = zllm_parse_threads(argv[1]);

		if (n == 0U) {
			return -EINVAL;
		}
		tp_set_threads(n);
	}
	shell_print(sh, "Active inference threads: %u / %u", tp_get_threads(), arch_num_cpus());
	return 0;
}

#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
static int cmd_device_decode(const struct shell *sh, size_t argc, char **argv)
{
	bool w4 = !strcmp(argv[1], "w4");
	bool spec = !strcmp(argv[1], "spec");
	bool exact = spec || !strcmp(argv[1], "exact");

	if (!g_llm.ready || ((w4 || exact) && !g_llm.low_weights) ||
	    (exact && !g_llm.verify_logits)) {
		shell_error(sh, "Load Qwen3 model with sufficient arena space");
		return -ENOMEM;
	}
	if (!w4 && !exact && strcmp(argv[1], "q8")) {
		shell_error(sh, "Usage: zllm device decode <q8|w4|exact|spec>");
		return -EINVAL;
	}
	int rc = zllm_disable_npu_offload();

	if (rc) {
		return rc;
	}
	llm_reset_kv();
	if (w4 || exact) {
		llm_pack_w4();
	}
	g_llm.w4_enabled = w4;
	g_llm.exact_enabled = exact;
	g_llm.spec_enabled = spec;
	shell_print(sh, "Decode mode: %s (context cleared)",
		    w4 ? "W4" : spec ? "Q8 exact speculative" : exact ? "Q8 exact" : "Q8");
	return 0;
}
#endif

ZLLM_SHELL_DEFINE_WRAPPER(device_info)
ZLLM_SHELL_DEFINE_WRAPPER(device_threads)
#ifdef CONFIG_LLM_AXNPU
static int axnpu_profile(const struct shell *sh, const char *action)
{
	static const char *const modes[] = {
		[AX_PROF_OFF] = "off", [AX_PROF_EVENTS] = "on",
		[AX_PROF_PMU] = "pmu", [AX_PROF_RESET] = "reset",
	};
	int rc = -EINVAL;

	if (!strcmp(action, "summary")) {
		rc = axnpu_vm_prof_summary();
	} else if (!strcmp(action, "layers")) {
		rc = axnpu_vm_prof_layers();
	} else if (!strcmp(action, "dump")) {
		rc = axnpu_vm_prof_dump();
	} else {
		for (uint32_t i = 0; i < ARRAY_SIZE(modes); i++) {
			if (!strcmp(action, modes[i])) {
				rc = axnpu_vm_prof_ctl(i);
				if (!rc) {
					shell_print(sh, "axnpu profile %s OK", action);
				}
				break;
			}
		}
	}
	if (rc) {
		shell_error(sh, "axnpu profile %s failed (%d)", action, rc);
	}
	return rc;
}

static int cmd_device_axnpu(const struct shell *sh, size_t argc, char **argv)
{
	const char *op = argv[1];
	int rc;

	if (!strcmp(op, "profile")) {
		return argc == 3 ? axnpu_profile(sh, argv[2]) : -EINVAL;
	}
	if (argc > 2 && strcmp(op, "load")) {
		return -EINVAL;
	}
	if (!strcmp(op, "status")) {
		struct axnpu_status state;

		axnpu_vm_status(&state);
		shell_print(sh, "vm=%u online=%u generation=%llu mode=%s backend=%s "
			    "model_bytes=%u tokens=%u error=%d",
			    state.vm_state, state.online, (unsigned long long)state.generation,
			    state.verify ? "rpc-verify" : "ax-engine",
			    state.online && zllm_engine_axnpu_active() ? "axnpu" : "cpu",
			    state.model_bytes, state.history_count, state.last_error);
		return 0;
	}
	if (!strcmp(op, "start") || !strcmp(op, "reset")) {
		rc = axnpu_vm_start(!strcmp(op, "reset"));
	} else if (!strcmp(op, "ping")) {
		rc = axnpu_vm_ping();
	} else if (!strcmp(op, "load")) {
		rc = zllm_engine_load(ZLLM_BACKEND_AXNPU, llm_ax8850_cpu_count(),
				      argc == 3 ? argv[2] : NULL);
	} else if (!strcmp(op, "cpu_fallback")) {
		rc = zllm_engine_cpu_fallback();
	} else {
		return -EINVAL;
	}
	if (rc) {
		shell_error(sh, "axnpu %s failed (%d)", op, rc);
	} else {
		shell_print(sh, "axnpu %s OK", op);
	}
	return rc;
}
ZLLM_SHELL_DEFINE_WRAPPER(device_axnpu)
#endif
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
ZLLM_SHELL_DEFINE_WRAPPER(device_decode)
#endif
#ifdef CONFIG_LLM_RKNPU
static int cmd_device_npu(const struct shell *sh, size_t argc, char **argv)
{
	return zllm_cmd_npu(sh, argc, argv);
}
ZLLM_SHELL_DEFINE_WRAPPER(device_npu)
#endif

SHELL_STATIC_SUBCMD_SET_CREATE(
	sub_device,
	SHELL_CMD_ARG(info, NULL, "Show CPU ISA, cores, threads, and engine telemetry",
		      ZLLM_SHELL_HANDLER(device_info), 1, 0),
	SHELL_CMD_ARG(threads, NULL, "Set/show active worker thread count",
		      ZLLM_SHELL_HANDLER(device_threads), 1, 1),
#ifdef CONFIG_LLM_AXNPU
	SHELL_CMD_ARG(axnpu, NULL, "status|ping|start|reset|load [axmodel_bytes]|cpu_fallback|"
		      "profile <on|pmu|off|reset|summary|layers|dump>",
		      ZLLM_SHELL_HANDLER(device_axnpu), 2, 1),
#endif
#ifdef CONFIG_LLM_DECODE_EXPERIMENTS
	SHELL_CMD_ARG(decode, NULL, "Select CPU decode path: <q8|w4|exact|spec>",
		      ZLLM_SHELL_HANDLER(device_decode), 2, 0),
#endif
#ifdef CONFIG_LLM_RKNPU
	SHELL_CMD_ARG(npu, NULL,
		      "RK3588 RKNPU2: dense|dpu|attn|clock|cores|poll|trace|test|verify|off|stats|reset",
		      ZLLM_SHELL_HANDLER(device_npu), 1, 3),
#endif
	SHELL_SUBCMD_SET_END
);

SHELL_SUBCMD_ADD((zllm), device, &sub_device, "Compute backend & hardware controls", NULL, 0, 0);
