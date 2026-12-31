#include <os.h>
void on_draw() {
  int fixed = 64;
  cls(0x090d14);
  rect(10, 24, fixed, 10, 0x4ade80);
  text(10, 6, "HEALED SYNTAX", 0x4ade80);
}
