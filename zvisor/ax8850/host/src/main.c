/* SPDX-License-Identifier: Apache-2.0 */
#include <errno.h>
#include <stdint.h>
#include <zephyr/devicetree.h>
#include <zephyr/kernel.h>
#include <zephyr/kernel/internal/mm.h>
#include <zephyr/sys/byteorder.h>
#include <zephyr/zvisor/zvisor.h>

#define VM0_RAM_GPA    DT_REG_ADDR(DT_NODELABEL(vm0_ram_host))
#define VM0_RAM_SIZE   DT_REG_SIZE(DT_NODELABEL(vm0_ram_host))
#define ZLLM_STAGE_HPA DT_REG_ADDR(DT_NODELABEL(zllm_stage))
#define ZLLM_STAGE_MAX DT_REG_SIZE(DT_NODELABEL(zllm_stage))

#define VM1_RAM_GPA     DT_REG_ADDR(DT_NODELABEL(vm1_ram_host))
#define LINUX_STAGE_HPA DT_REG_ADDR(DT_NODELABEL(linux_stage))

#define LINUX_IMAGE_MAX  MB(64)
#define LINUX_DTB_OFF    MB(64)
#define LINUX_DTB_MAX    MB(2)
#define LINUX_INITRD_OFF MB(66)
#define LINUX_INITRD_MAX MB(60)
#define PAGE             CONFIG_MMU_PAGE_SIZE

static int read_arm64_header(uint64_t hpa, uint64_t *text_offset, uint64_t *image_size)
{
	uint8_t *hdr = k_mem_map_phys_guard(hpa, PAGE,
					    K_MEM_CACHE_WB | K_MEM_PERM_RW | K_MEM_MAP_UNINIT,
					    false);

	if (!hdr) {
		return -ENOMEM;
	}
	uint32_t magic = sys_get_le32(hdr + 56);
	uint64_t size = sys_get_le64(hdr + 16);
	uint64_t off = size ? sys_get_le64(hdr + 8) : 0x80000ULL;

	k_mem_unmap_phys_guard(hdr, PAGE, false);
	if (magic != 0x644d5241U) {
		return -ENOEXEC;
	}
	*text_offset = off;
	*image_size = size;
	return 0;
}

static int boot_vm0_zllm(const struct zvisor_vm *vm0)
{
	uint64_t text_off = 0;
	uint64_t img_size = 0;
	int rc = read_arm64_header(ZLLM_STAGE_HPA, &text_off, &img_size);

	if (rc != 0) {
		return rc;
	}
	if (img_size == 0 || img_size > MIN(VM0_RAM_SIZE, ZLLM_STAGE_MAX)) {
		img_size = MB(4);
	}
	const struct zvisor_image_segment seg = {
		.gpa = VM0_RAM_GPA,
		.src_hpa = ZLLM_STAGE_HPA,
		.size = ROUND_UP(img_size, PAGE),
	};
	const struct zvisor_image image = {
		.segments = &seg,
		.segment_count = 1,
		.boot_entry = VM0_RAM_GPA,
		.arm64_linux = false,
	};

	rc = zvisor_vm_image_set(vm0, &image);
	if (rc == 0) {
		rc = zvisor_vm_create(vm0);
	}
	if (rc == 0) {
		rc = zvisor_vm_start(vm0);
	}
	return rc;
}

static int boot_vm1_linux(const struct zvisor_vm *vm1)
{
	uint64_t text_off = 0;
	uint64_t img_size = 0;
	int rc = read_arm64_header(LINUX_STAGE_HPA, &text_off, &img_size);

	if (rc != 0 || text_off >= MB(2)) {
		return rc ? rc : -ENOEXEC;
	}
	if (img_size == 0 || img_size > LINUX_IMAGE_MAX) {
		img_size = LINUX_IMAGE_MAX;
	}
	const struct zvisor_image_segment segments[] = {
		{
			.gpa = VM1_RAM_GPA + text_off,
			.src_hpa = LINUX_STAGE_HPA,
			.size = ROUND_UP(img_size, PAGE),
		},
		{
			.gpa = VM1_RAM_GPA + MB(128),
			.src_hpa = LINUX_STAGE_HPA + LINUX_DTB_OFF,
			.size = LINUX_DTB_MAX,
		},
		{
			.gpa = VM1_RAM_GPA + MB(256),
			.src_hpa = LINUX_STAGE_HPA + LINUX_INITRD_OFF,
			.size = LINUX_INITRD_MAX,
		},
	};
	const struct zvisor_image image = {
		.segments = segments,
		.segment_count = ARRAY_SIZE(segments),
		.boot_entry = segments[0].gpa,
		.boot_args = { segments[1].gpa },
		.arm64_linux = true,
	};

	rc = zvisor_vm_image_set(vm1, &image);
	if (rc == 0) {
		rc = zvisor_vm_create(vm1);
	}
	if (rc == 0) {
		rc = zvisor_vm_start(vm1);
	}
	return rc;
}

int main(void)
{
	const struct zvisor_vm *vm0 = zvisor_vm_get_by_id(0);
	const struct zvisor_vm *vm1 = zvisor_vm_get_by_id(1);
	int rc;

	if (!vm0 || !vm1) {
		return -ENODEV;
	}
	rc = boot_vm1_linux(vm1);
	if (rc != 0) {
		return rc;
	}
	rc = boot_vm0_zllm(vm0);
	if (rc != 0) {
		return rc;
	}
	/* Returning from main triggers ZVisor zero-Host-CPU handoff for all 8 cores. */
	return 0;
}
