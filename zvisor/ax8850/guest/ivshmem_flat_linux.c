// SPDX-License-Identifier: GPL-2.0
#include <linux/fs.h>
#include <linux/interrupt.h>
#include <linux/io.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/of.h>
#include <linux/platform_device.h>
#include <linux/poll.h>
#include <linux/sizes.h>
#include <linux/uaccess.h>

#define RING_HOST _IO('Z', 0x01)
#define DOORBELL 0x0c

static unsigned int target_peer;
module_param(target_peer, uint, 0444);
MODULE_PARM_DESC(target_peer, "Target ivshmem peer ID for doorbell (0=VM0 zLLM, 0xffff=Host)");

/* One static group. Open files may outlive platform unbind. */
static DEFINE_MUTEX(state_lock);
static DECLARE_WAIT_QUEUE_HEAD(waiters);
static atomic_t pending = ATOMIC_INIT(0);
static void __iomem *mmr;
static resource_size_t shmem;
static bool opened;

static irqreturn_t doorbell_irq(int irq, void *data)
{
	atomic_set(&pending, 1);
	wake_up_interruptible(&waiters);
	return IRQ_HANDLED;
}

static int flat_open(struct inode *inode, struct file *file)
{
	int ret = 0;

	mutex_lock(&state_lock);
	if (!mmr)
		ret = -ENODEV;
	else if (opened)
		ret = -EBUSY;
	else
		opened = true;
	mutex_unlock(&state_lock);
	return ret;
}

static int flat_release(struct inode *inode, struct file *file)
{
	mutex_lock(&state_lock);
	opened = false;
	mutex_unlock(&state_lock);
	return 0;
}

static ssize_t flat_read(struct file *file, char __user *buf, size_t size, loff_t *off)
{
	int ret;

	if (size < sizeof(u32))
		return -EINVAL;
	for (;;) {
		if (!READ_ONCE(mmr))
			return -ENODEV;
		if (atomic_xchg(&pending, 0))
			break;
		if (file->f_flags & O_NONBLOCK)
			return -EAGAIN;
		ret = wait_event_interruptible(waiters, atomic_read(&pending) || !READ_ONCE(mmr));
		if (ret)
			return ret;
	}
	if (put_user(1U, (u32 __user *)buf)) {
		atomic_set(&pending, 1);
		wake_up_interruptible(&waiters);
		return -EFAULT;
	}
	return sizeof(u32);
}

static __poll_t flat_poll(struct file *file, poll_table *wait)
{
	poll_wait(file, &waiters, wait);
	if (!READ_ONCE(mmr))
		return EPOLLERR | EPOLLHUP;
	return atomic_read(&pending) ? EPOLLIN | EPOLLRDNORM : 0;
}

static long flat_ioctl(struct file *file, unsigned int cmd, unsigned long arg)
{
	int ret = 0;

	if (cmd != RING_HOST)
		return -ENOTTY;
	mutex_lock(&state_lock);
	if (!mmr)
		ret = -ENODEV;
	else
		writel((target_peer & 0xffffu) << 16, mmr + DOORBELL);
	mutex_unlock(&state_lock);
	return ret;
}

static int flat_mmap(struct file *file, struct vm_area_struct *vma)
{
	unsigned long len = vma->vm_end - vma->vm_start;
	int ret = -ENODEV;

	if (vma->vm_pgoff || len != SZ_64M || !(vma->vm_flags & VM_SHARED) ||
	    (vma->vm_flags & VM_EXEC))
		return -EINVAL;
	mutex_lock(&state_lock);
	if (mmr) {
		/* Match the coherent Normal WB mapping on the Host. */
		vma->vm_flags |= VM_DONTEXPAND | VM_DONTDUMP;
		vma->vm_flags &= ~VM_MAYEXEC;
		ret = remap_pfn_range(vma, vma->vm_start, shmem >> PAGE_SHIFT,
				      len, vma->vm_page_prot);
	}
	mutex_unlock(&state_lock);
	return ret;
}

static const struct file_operations flat_ops = {
	.owner = THIS_MODULE,
	.open = flat_open,
	.release = flat_release,
	.mmap = flat_mmap,
	.read = flat_read,
	.poll = flat_poll,
	.unlocked_ioctl = flat_ioctl,
	.llseek = no_llseek,
};

static struct miscdevice flat_dev = {
	.minor = MISC_DYNAMIC_MINOR,
	.name = "zvisor_ivshmem0",
	.fops = &flat_ops,
	.mode = 0600,
};

static int flat_probe(struct platform_device *pdev)
{
	struct resource *regs = platform_get_resource_byname(pdev, IORESOURCE_MEM, "mmr");
	struct resource *mem = platform_get_resource_byname(pdev, IORESOURCE_MEM, "shmem");
	void __iomem *base;
	int ret, irq;

	if (!regs || resource_size(regs) < DOORBELL + 4 || !mem ||
	    resource_size(mem) != SZ_64M || !PAGE_ALIGNED(mem->start))
		return -EINVAL;
	irq = platform_get_irq(pdev, 0);
	if (irq < 0)
		return irq;
	base = devm_ioremap_resource(&pdev->dev, regs);
	if (IS_ERR(base))
		return PTR_ERR(base);
	if (!devm_request_mem_region(&pdev->dev, mem->start, SZ_64M, dev_name(&pdev->dev)))
		return -EBUSY;
	mutex_lock(&state_lock);
	if (opened || mmr) {
		mutex_unlock(&state_lock);
		return -EBUSY;
	}
	atomic_set(&pending, 0);
	ret = devm_request_irq(&pdev->dev, irq, doorbell_irq, IRQF_TRIGGER_RISING,
			       flat_dev.name, pdev);
	if (!ret) {
		shmem = mem->start;
		WRITE_ONCE(mmr, base);
	}
	mutex_unlock(&state_lock);
	if (ret)
		return ret;
	ret = misc_register(&flat_dev);
	if (ret)
		WRITE_ONCE(mmr, NULL);
	return ret;
}

static int flat_remove(struct platform_device *pdev)
{
	misc_deregister(&flat_dev);
	mutex_lock(&state_lock);
	WRITE_ONCE(mmr, NULL);
	mutex_unlock(&state_lock);
	wake_up_interruptible(&waiters);
	return 0;
}

static const struct of_device_id flat_match[] = {
	{ .compatible = "qemu,ivshmem-flat" },
	{}
};
MODULE_DEVICE_TABLE(of, flat_match);

static struct platform_driver flat_driver = {
	.probe = flat_probe,
	.remove = flat_remove,
	.driver = {
		.name = "zvisor-ivshmem",
		.of_match_table = flat_match,
	},
};
module_platform_driver(flat_driver);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("ZVisor flat shared memory and Host doorbell");
