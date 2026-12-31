/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef LLM_AX8850_H
#define LLM_AX8850_H

#include <stddef.h>
#include <zephyr/shell/shell.h>

int llm_ax8850_init(void);
unsigned int llm_ax8850_cpu_count(void);
int llm_ax8850_cpu(unsigned int slot);
int llm_ax8850_run(shell_cmd_handler handler, const struct shell *sh,
		   size_t argc, char **argv);

#endif /* LLM_AX8850_H */
