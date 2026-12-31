/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zllm_surgeon.h"

#include <stdio.h>
#include <zephyr/sys/poweroff.h>

int main(void)
{
	(void)zllm_surgeon_demo(NULL, "udf");
	(void)zllm_surgeon_demo(NULL, "div0");
	(void)zllm_surgeon_demo(NULL, "spinlock");
	int rc = zllm_surgeon_selftest(NULL);

#ifdef CONFIG_POWEROFF
	sys_poweroff();
#endif
	return rc;
}
