#include <os.h>
void on_draw() {
  int i, s = 0;
  for (i = 0; i < 64; i++) s += i;
  cls(0x090d14);
  rect(10, 24, 80, 10, 0x38bdf8);
  text(10, 6, "HEALED LOOP", 0x4ade80);
}
