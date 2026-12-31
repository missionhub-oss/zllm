/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tinyc_runner.h"

static const char k_app_src[] = {
#include "app_src.inc"
	0x00
};

int main(void)
{
	int rc = zllm_run_tinyc_demo("arkanoid", k_app_src, 0x0b0618U, 16);

#ifdef CONFIG_POWEROFF
	sys_poweroff();
#endif
	return rc;
}
