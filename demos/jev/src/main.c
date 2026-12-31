/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zllm_jev.h"

#include <stdio.h>
#include <zephyr/sys/poweroff.h>

int main(void)
{
	int rc = zllm_jev_demo(NULL);
	int64_t avg_ns = zllm_jev_bench(10000U);

	if (avg_ns >= 0) {
		printf("[jev] 10000 evals: avg=%lld ns/eval\n", (long long)avg_ns);
	}
#ifdef CONFIG_POWEROFF
	sys_poweroff();
#endif
	return rc;
}
