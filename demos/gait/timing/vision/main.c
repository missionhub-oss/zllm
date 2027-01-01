/* SPDX-License-Identifier: Apache-2.0 */
#include <string.h>
#include <zephyr/kernel.h>
#include "stages.h"

enum { WORKERS = 4, MAX_IMAGES = 4096 };

struct frame {
    uint32_t sequence;
    struct hw_input sample;
    uint8_t rgb[HW_RGB_BYTES];
    struct hw_view result;
};

struct batch {
    uint32_t count, repeats;
    struct frame frames[MAX_IMAGES];
};

BUILD_ASSERT(sizeof(struct frame) == 57968);
BUILD_ASSERT(sizeof(struct batch) <= DT_REG_SIZE(DT_NODELABEL(captured)));
BUILD_ASSERT(CONFIG_MP_MAX_NUM_CPUS > WORKERS);
static struct batch *const batch = (void *)DT_REG_ADDR(DT_NODELABEL(captured));
static struct hw_view reference[MAX_IMAGES];
static struct k_sem start[WORKERS];
static K_SEM_DEFINE(done, 0, WORKERS);
static K_SEM_DEFINE(ready, 0, 1);
static K_SEM_DEFINE(processed, 0, 1);
static K_THREAD_STACK_ARRAY_DEFINE(stacks, WORKERS, 8192);
static struct k_thread threads[WORKERS];
static uint32_t active;

static void split_frame(unsigned int id)
{
    for (uint32_t i = 0; i < batch->count; ++i) {
        struct frame *f = &batch->frames[i];
        if (id == 0) {
            f->result = (struct hw_view){
                .sequence = f->sequence, .captured_us = f->sample.elapsed_us,
            };
            k_sem_give(&ready);
            process_road(f->rgb, &f->sample, &f->result);
            k_sem_take(&processed, K_FOREVER);
        } else {
            k_sem_take(&ready, K_FOREVER);
            process_obstacles(f->rgb, &f->sample, &f->result);
            k_sem_give(&processed);
        }
    }
}

static void vision(void *arg, void *b, void *c)
{
    unsigned int id = POINTER_TO_UINT(arg);
    for (;;) {
        k_sem_take(&start[id], K_FOREVER);
        __ASSERT_NO_MSG(arch_curr_cpu()->id == id + 1);
        if (!active) {
            split_frame(id);
            k_sem_give(&done);
            continue;
        }
        for (unsigned int i = id; i < batch->count; i += active) {
            struct frame *f = &batch->frames[i];
            f->result.sequence = f->sequence;
            f->result.captured_us = f->sample.elapsed_us;
            hw_see(f->rgb, &f->sample, &f->result);
        }
        k_sem_give(&done);
    }
}

static void process_batch(uint32_t count)
{
    active = count;
    uint32_t workers = count ? count : 2;
    printk("BEGIN %u\n", count);
    for (uint32_t i = 0; i < workers; ++i) {
        k_sem_give(&start[i]);
    }
    for (uint32_t i = 0; i < workers; ++i) {
        k_sem_take(&done, K_FOREVER);
    }
    printk("END %u\n", count);
}

static void coordinator(void *a, void *b, void *c)
{
    if (!batch->count || batch->count > MAX_IMAGES || !batch->repeats) {
        printk("ERROR invalid recording\n");
        return;
    }
    for (unsigned int i = 0; i < WORKERS; ++i) {
        k_sem_init(&start[i], 0, 1);
        k_tid_t tid = k_thread_create(&threads[i], stacks[i], K_THREAD_STACK_SIZEOF(stacks[i]),
                                      vision, UINT_TO_POINTER(i), NULL, NULL,
                                      K_PRIO_PREEMPT(1), 0, K_FOREVER);
        if (k_thread_cpu_pin(tid, i + 1)) {
            printk("ERROR affinity\n");
            return;
        }
        k_thread_start(tid);
    }
    /* Warm the translation cache on every worker before measuring. */
    process_batch(WORKERS);
    for (uint32_t i = 0; i < batch->count; ++i) {
        reference[i] = batch->frames[i].result;
    }
    process_batch(0);
    static const uint32_t modes[] = {1, 2, 4, 0};
    for (uint32_t rep = 0; rep < batch->repeats; ++rep) {
        for (unsigned int n = 0; n < ARRAY_SIZE(modes); ++n) {
            for (uint32_t i = 0; i < batch->count; ++i) {
                batch->frames[i].result.sequence = 0;
            }
            process_batch(modes[(rep & 1) ? ARRAY_SIZE(modes) - n - 1 : n]);
            for (uint32_t i = 0; i < batch->count; ++i) {
                if (memcmp(&reference[i], &batch->frames[i].result, sizeof(reference[i]))) {
                    printk("ERROR image %u\n", i);
                    return;
                }
            }
        }
    }
    printk("COMPLETE\n");
}

static K_THREAD_STACK_DEFINE(main_stack, 4096);
static struct k_thread main_thread;

int main(void)
{
    k_tid_t tid = k_thread_create(&main_thread, main_stack, K_THREAD_STACK_SIZEOF(main_stack),
                                  coordinator, NULL, NULL, NULL, K_PRIO_PREEMPT(0),
                                  0, K_FOREVER);
    if (k_thread_cpu_pin(tid, 0)) {
        printk("ERROR coordinator\n");
        return -1;
    }
    k_thread_start(tid);
    return 0;
}
