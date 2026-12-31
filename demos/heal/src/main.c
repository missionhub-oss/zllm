/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zllm_appfs.h"
#include "zllm_canvas.h"
#include "zllm_theme.h"

#include <stdio.h>
#include <zephyr/sys/poweroff.h>

int main(void)
{
	static const char *const k_presets[] = {
		"fault_div0", "fault_oob", "fault_loop", "fault_syntax",
	};
	char report[256];
	int failures = 0;

	zllm_theme_init();
	zllm_canvas_init(zllm_canvas_default());
	(void)zllm_appfs_init(NULL, 0U);

	for (size_t i = 0U; i < sizeof(k_presets) / sizeof(k_presets[0]); i++) {
		int rc = zllm_appfs_heal_demo(k_presets[i], report, sizeof(report));

		if (rc == 0) {
			printf("[heal] PASS %s\n", report);
		} else {
			printf("[heal] FAIL %s rc=%d\n", k_presets[i], rc);
			failures++;
		}
	}

	printf("[heal] %s (%d failures)\n", failures == 0 ? "ALL PASS" : "FAILED", failures);
#ifdef CONFIG_POWEROFF
	sys_poweroff();
#endif
	return failures;
}
