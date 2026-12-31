#include <os.h>
void on_draw() {
  int safe_v = 42;
  int *p = &safe_v;
  cls(0x090d14);
  num(10, 20, *p, 0x4ade80);
  text(10, 6, "HEALED OOB", 0x4ade80);
}
