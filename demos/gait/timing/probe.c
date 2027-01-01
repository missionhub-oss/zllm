/* SPDX-License-Identifier: Apache-2.0 */
#include <glib.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include <qemu-plugin.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

enum { CORES = 8, MARKS = 7 };
static uint64_t pc[MARKS];
static const char *output;

struct event {
    uint64_t ns;
    unsigned int mark;
};

static struct {
    GArray *events;
    uint64_t thread;
} cpu[CORES];

static void record(unsigned int index, void *data)
{
    struct timespec ts;
#ifdef __APPLE__
    clock_gettime(CLOCK_UPTIME_RAW, &ts);
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
    struct event event = {
        .ns = (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec,
        .mark = GPOINTER_TO_UINT(data),
    };
    if (!cpu[index].thread) {
#ifdef __APPLE__
        pthread_threadid_np(NULL, &cpu[index].thread);
#else
        cpu[index].thread = (uintptr_t)pthread_self();
#endif
    }
    g_array_append_val(cpu[index].events, event);
}

static void translate(struct qemu_plugin_tb *tb, void *data)
{
    size_t n = qemu_plugin_tb_n_insns(tb);
    for (size_t i = 0; i < n; ++i) {
        struct qemu_plugin_insn *insn = qemu_plugin_tb_get_insn(tb, i);
        uint64_t addr = qemu_plugin_insn_vaddr(insn);
        for (unsigned int j = 0; j < MARKS; ++j) {
            if (pc[j] == addr) {
                qemu_plugin_register_vcpu_insn_exec_cb(
                    insn, record, QEMU_PLUGIN_CB_NO_REGS, GUINT_TO_POINTER(j));
            }
        }
    }
}

static void finish(void *data)
{
    FILE *file = fopen(output, "w");
    if (!file) {
        perror(output);
        return;
    }
    fprintf(file, "host_ns,cpu,thread,mark\n");
    for (int i = 0; i < CORES; ++i) {
        GArray *events = cpu[i].events;
        for (unsigned int j = 0; j < events->len; ++j) {
            struct event e = g_array_index(events, struct event, j);
            fprintf(file, "%" PRIu64 ",%d,%" PRIu64 ",%u\n",
                    e.ns, i, cpu[i].thread, e.mark);
        }
        g_array_free(events, TRUE);
    }
    fclose(file);
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id, const qemu_info_t *info,
                                         int argc, char **argv)
{
    if (!info->system_emulation || info->system.max_vcpus != CORES || argc != MARKS + 1) {
        return -1;
    }
    if (!g_str_has_prefix(argv[0], "out=")) {
        return -1;
    }
    output = g_strdup(argv[0] + 4);
    for (int i = 0; i < MARKS; ++i) {
        if (!g_str_has_prefix(argv[i + 1], "pc=")) {
            return -1;
        }
        pc[i] = g_ascii_strtoull(argv[i + 1] + 3, NULL, 0);
    }
    for (int i = 0; i < CORES; ++i) {
        cpu[i].events = g_array_sized_new(FALSE, FALSE, sizeof(struct event), 65536);
    }
    qemu_plugin_register_vcpu_tb_trans_cb(id, translate, NULL);
    qemu_plugin_register_atexit_cb(id, finish, NULL);
    return 0;
}
