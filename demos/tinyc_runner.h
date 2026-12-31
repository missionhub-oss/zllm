/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ZLLM_DEMOS_TINYC_RUNNER_H
#define ZLLM_DEMOS_TINYC_RUNNER_H

#include "zllm_canvas.h"
#include "zllm_theme.h"
#include "zllm_tinyc.h"

#include <stdio.h>
#include <string.h>
#include <zephyr/sys/poweroff.h>

static struct zllm_tinyc_insn g_demo_code[ZLLM_TINYC_MAX_CODE];
static uint8_t g_demo_data[ZLLM_TINYC_DATA_TOTAL];
static char g_demo_frame[8192];

static int zllm_run_tinyc_demo(const char *name, const char *src,
			       uint32_t bg_rgb, int frames)
{
	struct zllm_tinyc_meta meta;
	struct zllm_tinyc_run_result res;
	struct zllm_canvas *cv = zllm_canvas_default();
	char err[128];

	zllm_theme_init();
	zllm_canvas_init(cv);

	int rc = zllm_tinyc_compile(src, strlen(src), g_demo_code, g_demo_data,
				    &meta, err, sizeof(err));
	if (rc != 0) {
		printf("[%s] FAIL compile: %s\n", name, err);
		return rc;
	}
	if (meta.pc_init >= 0) {
		rc = zllm_tinyc_exec(g_demo_code, g_demo_data, &meta,
				     meta.pc_init, 0, false, NULL, &res);
		if (rc != 0) {
			printf("[%s] FAIL init: %s\n", name, res.fault_msg);
			return rc;
		}
	}

	uint32_t total_steps = 0U;

	for (int f = 0; f < frames; f++) {
		if (meta.pc_tick >= 0) {
			rc = zllm_tinyc_exec(g_demo_code, g_demo_data, &meta,
					     meta.pc_tick, 0, false, NULL, &res);
			total_steps += res.steps_used;
			if (rc != 0) {
				printf("[%s] FAIL tick %d: %s\n", name, f, res.fault_msg);
				return rc;
			}
		}
		if (meta.pc_draw >= 0) {
			rc = zllm_tinyc_exec(g_demo_code, g_demo_data, &meta,
					     meta.pc_draw, 0, false, NULL, &res);
			total_steps += res.steps_used;
			if (rc != 0) {
				printf("[%s] FAIL draw %d: %s\n", name, f, res.fault_msg);
				return rc;
			}
		}
	}

	uint32_t nonbg = zllm_canvas_count_nonbg(cv, bg_rgb);
	size_t ansi_len = zllm_canvas_render_ansi(cv, g_demo_frame,
						  sizeof(g_demo_frame), 2U, 2U);

	printf("[%s] PASS frames=%d steps=%u nonbg=%u ansi=%zuB\n",
	       name, frames, (unsigned)total_steps, (unsigned)nonbg, ansi_len);
	return (nonbg > 0U && ansi_len > 0U) ? 0 : -1;
}

#endif
