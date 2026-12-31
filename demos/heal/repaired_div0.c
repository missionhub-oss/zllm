#include <os.h>
void on_draw() {
  int denom = 2;
  int bar = (denom != 0) ? (100 / denom) : 0;
  cls(0x090d14);
  rect(10, 20, bar, 12, 0x4ade80);
  text(10, 6, "HEALED DIV0", 0x4ade80);
}
