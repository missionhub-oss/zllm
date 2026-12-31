/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zllm_surgeon.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#if defined(__ZEPHYR__) && defined(CONFIG_SHELL)
#include <zephyr/shell/shell.h>
#endif

static void demo_log(const struct shell *sh, const char *fmt, ...)
{
	char line[256];
	va_list ap;

	va_start(ap, fmt);
	(void)vsnprintf(line, sizeof(line), fmt, ap);
	va_end(ap);

#if defined(__ZEPHYR__) && defined(CONFIG_SHELL)
	if (sh != NULL) {
		shell_print(sh, "%s", line);
		return;
	}
#else
	(void)sh;
#endif
	printf("%s\n", line);
}

int zllm_surgeon_demo(const struct shell *sh, const char *scenario)
{
	struct zllm_fault_report rep;
	struct zllm_surgeon_plan plan;
	struct zllm_surgeon_verdict verdict;
	char prompt[512];

	memset(&rep, 0, sizeof(rep));
	rep.el = 1U;
	rep.elr_el1 = 0xFFFF800008012340ULL;
	rep.sp_el1 = 0xFFFF800010003F80ULL;
	rep.gprs[29] = 0xFFFF800010003FC0ULL;
	rep.gprs[30] = 0xFFFF800008012400ULL;
	rep.stack_ok = true;
	rep.obs_complete = true;

	if (scenario && strcmp(scenario, "spinlock") == 0) {
		rep.esr_el1 = (0x25ULL << 26) | (1ULL << 25) | 0x04ULL;
		zllm_surgeon_decode_esr(rep.esr_el1, &rep.esr_info);
		rep.kind = ZLLM_FAULT_DATA_ABORT;
		rep.far_el1 = 0x0000000000000010ULL;
		rep.orig_insn = 0xF9400000U; /* LDR X0, [X0] */
		rep.lock_held = true;
		(void)snprintf(rep.symbol, sizeof(rep.symbol), "spinlock_null_deref+0x14");
		(void)zllm_surgeon_parse_plan(
			"DIAGNOSIS: Null deref while holding spinlock\n"
			"ACTION: PATCH_INSN\n"
			"PATCH: 0xD503201F\n", &plan);
	} else if (scenario && strcmp(scenario, "div0") == 0) {
		rep.esr_el1 = (0x3CULL << 26) | (1ULL << 25) | 0x0001ULL;
		zllm_surgeon_decode_esr(rep.esr_el1, &rep.esr_info);
		rep.kind = ZLLM_FAULT_BRK_TRAP;
		rep.orig_insn = 0xD4200020U; /* BRK #1 */
		rep.gprs[0] = 0xDEADBEEFULL;
		(void)snprintf(rep.symbol, sizeof(rep.symbol), "div_zero_guard+0x08");
		(void)zllm_surgeon_parse_plan(
			"DIAGNOSIS: Software div by zero trap; clamp W0 to 0\n"
			"ACTION: PATCH_INSN\n"
			"PATCH: 0x52800000\n", &plan);
	} else {
		rep.esr_el1 = (0x00ULL << 26) | (1ULL << 25);
		zllm_surgeon_decode_esr(rep.esr_el1, &rep.esr_info);
		rep.kind = ZLLM_FAULT_UNDEF_INSN;
		rep.orig_insn = 0x0000DEADU; /* UDF #0xDEAD */
		(void)snprintf(rep.symbol, sizeof(rep.symbol), "udf_fault_site+0x04");
		(void)zllm_surgeon_parse_plan(
			"DIAGNOSIS: Undefined instruction trap; replace with NOP\n"
			"ACTION: PATCH_INSN\n"
			"PATCH: 0xD503201F\n", &plan);
	}

	(void)zllm_surgeon_build_prompt(&rep, prompt, sizeof(prompt));
	(void)zllm_surgeon_evaluate(&rep, &plan, &verdict);

	demo_log(sh, "[surgeon-demo] scenario=%s kind=%s proposed=%s -> final=%s",
		 scenario ? scenario : "udf",
		 zllm_surgeon_fault_kind_name(rep.kind),
		 zllm_surgeon_action_name(verdict.proposed_action),
		 zllm_surgeon_action_name(verdict.final_action));
	demo_log(sh, "[surgeon-demo] reason: %s", verdict.reason);
	return 0;
}
