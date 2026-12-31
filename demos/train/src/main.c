/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "llm_engine.h"
#include "zllm_train.h"

#include <stdio.h>
#include <zephyr/sys/poweroff.h>

uint32_t tp_get_threads(void)
{
	return 1U;
}

void llm_parallel_for(uint32_t count, uint32_t max_threads,
		      void (*fn)(void *arg, uint32_t start, uint32_t end), void *arg)
{
	(void)max_threads;
	if (fn && count > 0U) {
		fn(arg, 0U, count);
	}
}

int main(void)
{
	int rc = zllm_train_selftest(NULL);

#ifdef CONFIG_POWEROFF
	sys_poweroff();
#endif
	return rc;
}
